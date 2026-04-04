"""Export a split manifest directly for training without TFRecord shards."""

from __future__ import annotations

import argparse
import os
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession, functions as F, types as T

from spark_jobs.config_utils import (
    as_int,
    as_positive_int_or_none,
    load_config,
    parse_partition_columns,
    to_abs_local_path,
)


from spark_jobs.spark_df_utils import (
    build_spark_session,
    configure_shuffle_partitions,
    repartition_dataframe,
    verify_partition_columns,
    write_partitioned_parquet,
)


from storage.minio_utils import (
    build_s3_uri,
    delete_objects_under_prefix,
    upload_directory,
    upload_json_bytes,
)


DATASET_SUMMARY_FILENAME = "dataset_summary.json"
TRAINING_MANIFEST_DIRNAME = "training_manifest.parquet"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export split manifest to a training dataset manifest."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="conf/spark_training_dataset.yaml",
        help="YAML/JSON config path",
    )
    return parser.parse_args()


def _resolve_settings(config: dict[str, Any]) -> dict[str, Any]:
    seed = as_int(config.get("seed"), "seed", 42)

    export_id = config.get("export_id")
    if export_id is not None:
        export_id = str(export_id).strip() or None
    if export_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        export_id = f"training_dataset_seed{seed}_{timestamp}"

    output_root_path = str(
        config.get("output_root_path", "data/processed/training_dataset")
    )
    output_path = config.get("output_path")
    if output_path:
        output_path = str(output_path)
    else:
        output_path = str(Path(output_root_path) / export_id)

    return {
        "input_manifest_path": str(
            config.get(
                "input_manifest_path",
                "data/processed/splits/current/training_manifest.parquet",
            )
        ),
        "output_root_path": output_root_path,
        "output_path": output_path,
        "current_output_path": str(
            config.get("current_output_path", Path(output_root_path) / "current")
        ),
        "training_dataset_registry_path": str(
            config.get(
                "training_dataset_registry_path",
                config.get(
                    "training_tfrecord_registry_path",
                    "data/processed/training_dataset_versions.parquet",
                ),
            )
        ),
        "app_name": str(config.get("app_name", "mri-training-dataset")),
        "master": config.get("master"),
        "partitions": as_positive_int_or_none(config.get("partitions"), "partitions"),
        "shuffle_partitions": as_positive_int_or_none(
            config.get("shuffle_partitions"), "shuffle_partitions"
        ),
        "partition_by": parse_partition_columns(config.get("partition_by", ["split"])),
        "seed": seed,
        "export_id": export_id,
        "output_format": "parquet_manifest",
    }


def load_settings(
    config_path: str | None = "conf/spark_training_dataset.yaml",
) -> dict[str, Any]:
    """Load and normalize settings from config file."""
    return _resolve_settings(load_config(config_path))


def _build_training_dataset_df(
    manifest_df: DataFrame,
    settings: dict[str, Any],
) -> DataFrame:
    required_columns = {"image_id", "processed_bytes", "label_idx", "split", "split_id"}
    missing = sorted(required_columns - set(manifest_df.columns))
    if missing:
        raise ValueError(
            "Input split manifest is missing required columns: " + ", ".join(missing)
        )

    return manifest_df.withColumn("export_id", F.lit(settings["export_id"]))


def _prepare_output_dir(local_output_path: Path) -> None:
    resolved = local_output_path.resolve()
    if resolved == resolved.parent:
        raise ValueError("Refusing to clear filesystem root as output directory.")
    if local_output_path.is_symlink() or local_output_path.is_file():
        local_output_path.unlink()
    elif local_output_path.exists():
        shutil.rmtree(local_output_path)
    local_output_path.mkdir(parents=True, exist_ok=True)


def _refresh_current_alias(local_output_path: Path, local_current_path: Path) -> None:
    local_current_path.parent.mkdir(parents=True, exist_ok=True)
    if local_current_path.is_symlink() or local_current_path.is_file():
        local_current_path.unlink()
    elif local_current_path.exists():
        shutil.rmtree(local_current_path)
    relative_target = local_output_path.relative_to(local_current_path.parent)
    local_current_path.symlink_to(relative_target, target_is_directory=True)



def _registry_schema() -> T.StructType:
    return T.StructType(
        [
            T.StructField("export_id", T.StringType(), nullable=False),
            T.StructField("generated_at_utc", T.StringType(), nullable=False),
            T.StructField("seed", T.IntegerType(), nullable=False),
            T.StructField("rows_total", T.LongType(), nullable=False),
            T.StructField("rows_train", T.LongType(), nullable=False),
            T.StructField("rows_val", T.LongType(), nullable=False),
            T.StructField("rows_test", T.LongType(), nullable=False),
            T.StructField("distinct_labels", T.IntegerType(), nullable=False),
            T.StructField("input_manifest_path", T.StringType(), nullable=False),
            T.StructField("output_path", T.StringType(), nullable=False),
            T.StructField("current_output_path", T.StringType(), nullable=False),
            T.StructField("output_format", T.StringType(), nullable=False),
            T.StructField("partition_by", T.StringType(), nullable=False),
            T.StructField("partitions", T.IntegerType(), nullable=True),
            T.StructField("shuffle_partitions", T.IntegerType(), nullable=True),
        ]
    )


def _upsert_training_dataset_registry(
    spark: SparkSession,
    settings: dict[str, Any],
    rows_by_split: dict[str, int],
    distinct_labels: int,
) -> str:
    registry_path = settings["training_dataset_registry_path"]
    rows_total = int(
        rows_by_split.get("train", 0)
        + rows_by_split.get("val", 0)
        + rows_by_split.get("test", 0)
    )

    new_row = (
        settings["export_id"],
        datetime.now(timezone.utc).isoformat(),
        settings["seed"],
        rows_total,
        int(rows_by_split.get("train", 0)),
        int(rows_by_split.get("val", 0)),
        int(rows_by_split.get("test", 0)),
        int(distinct_labels),
        settings["input_manifest_path"],
        settings["output_path"],
        settings["current_output_path"],
        settings["output_format"],
        ",".join(settings["partition_by"]),
        settings["partitions"],
        settings["shuffle_partitions"],
    )

    (
        spark.createDataFrame([new_row], schema=_registry_schema())
        .write.mode("append")
        .parquet(registry_path)
    )
    return registry_path


def _collect_label_rows(manifest_df: DataFrame) -> list[dict[str, Any]]:
    rows = (
        manifest_df.select("label_idx", "pathology")
        .where(F.col("label_idx").isNotNull())
        .distinct()
        .orderBy("label_idx")
        .collect()
    )
    return [
        {
            "label_idx": int(row["label_idx"]),
            "pathology": None if row["pathology"] is None else str(row["pathology"]),
        }
        for row in rows
    ]


def _collect_label_counts_by_split(manifest_df: DataFrame) -> dict[str, dict[str, int]]:
    rows = (
        manifest_df.groupBy("split", "label_idx")
        .count()
        .where(F.col("label_idx").isNotNull())
        .collect()
    )
    result: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    for row in rows:
        split = str(row["split"])
        if split not in result:
            result[split] = {}
        result[split][str(int(row["label_idx"]))] = int(row["count"])
    return result


def _collect_image_spec(manifest_df: DataFrame) -> dict[str, int] | None:
    required_columns = {"new_height", "new_width", "channels"}
    if not required_columns.issubset(manifest_df.columns):
        return None

    specs = (
        manifest_df.select("new_height", "new_width", "channels")
        .distinct()
        .collect()
    )
    if len(specs) != 1:
        return None

    row = specs[0]
    return {
        "image_height": int(row["new_height"]),
        "image_width": int(row["new_width"]),
        "channels": int(row["channels"]),
    }


def _write_dataset_summary(
    *,
    local_output_path: Path,
    settings: dict[str, Any],
    rows_by_split: dict[str, int],
    distinct_labels: int,
    label_rows: list[dict[str, Any]],
    label_counts_by_split: dict[str, dict[str, int]],
    image_spec: dict[str, int] | None,
) -> str:
    summary_payload: dict[str, Any] = {
        "export_id": settings["export_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": settings["seed"],
        "rows_total": int(
            rows_by_split.get("train", 0)
            + rows_by_split.get("val", 0)
            + rows_by_split.get("test", 0)
        ),
        "rows_by_split": {
            "train": int(rows_by_split.get("train", 0)),
            "val": int(rows_by_split.get("val", 0)),
            "test": int(rows_by_split.get("test", 0)),
        },
        "distinct_labels": int(distinct_labels),
        "labels": label_rows,
        "label_counts_by_split": label_counts_by_split,
        "input_manifest_path": settings["input_manifest_path"],
        "output_path": settings["output_path"],
        "current_output_path": settings["current_output_path"],
        "training_manifest_path": str(local_output_path / TRAINING_MANIFEST_DIRNAME),
        "dataset_summary_path": str(local_output_path / DATASET_SUMMARY_FILENAME),
        "output_format": settings["output_format"],
    }
    if image_spec is not None:
        summary_payload.update(image_spec)

    summary_path = local_output_path / DATASET_SUMMARY_FILENAME
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return str(summary_path)


def _publish_training_dataset_to_minio(
    *,
    local_output_path: Path,
    settings: dict[str, Any],
    dataset_summary_path: str,
) -> dict[str, Any]:
    bucket_name = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
    export_prefix = f"training-datasets/exports/{settings['export_id']}"
    current_prefix = "training-datasets/current"

    uploaded_export_objects = upload_directory(
        local_output_path,
        bucket_name=bucket_name,
        object_prefix=export_prefix,
    )

    delete_objects_under_prefix(bucket_name, current_prefix)
    uploaded_current_objects = upload_directory(
        local_output_path,
        bucket_name=bucket_name,
        object_prefix=current_prefix,
    )

    current_pointer_object = upload_json_bytes(
        {
            "export_id": settings["export_id"],
            "bucket": bucket_name,
            "export_prefix": export_prefix,
            "current_prefix": current_prefix,
            "dataset_summary_object": f"{export_prefix}/{DATASET_SUMMARY_FILENAME}",
            "published_at_utc": datetime.now(timezone.utc).isoformat(),
            "local_output_path": str(local_output_path),
            "local_dataset_summary_path": dataset_summary_path,
        },
        bucket_name=bucket_name,
        object_name="training-datasets/current.json",
    )

    return {
        "bucket_name": bucket_name,
        "export_prefix": export_prefix,
        "current_prefix": current_prefix,
        "export_uri": build_s3_uri(bucket_name, export_prefix),
        "current_uri": build_s3_uri(bucket_name, current_prefix),
        "current_pointer_uri": build_s3_uri(bucket_name, current_pointer_object),
        "uploaded_export_objects": len(uploaded_export_objects),
        "uploaded_current_objects": len(uploaded_current_objects),
    }


def run_training_dataset_export(
    spark: SparkSession,
    settings: dict[str, Any],
) -> dict[str, Any]:
    
    resolved_settings = _resolve_settings(settings)

    configure_shuffle_partitions(
        spark,
        resolved_settings["shuffle_partitions"],
    )

    manifest_df = spark.read.parquet(resolved_settings["input_manifest_path"])
    export_df = _build_training_dataset_df(manifest_df, resolved_settings)

    rows_by_split = {
        row["split"]: int(row["count"]) for row in manifest_df.groupBy("split").count().collect()
    }
    rows_total = int(sum(rows_by_split.values()))
    distinct_labels = int(manifest_df.select("label_idx").distinct().count())
    label_rows = _collect_label_rows(manifest_df)
    label_counts_by_split = _collect_label_counts_by_split(manifest_df)
    image_spec = _collect_image_spec(manifest_df)

    partition_by = resolved_settings["partition_by"]
    verify_partition_columns(export_df, partition_by)
    export_df = repartition_dataframe(
        export_df,
        resolved_settings["partitions"],
        partition_by,
    )

    local_output_path = to_abs_local_path(resolved_settings["output_path"])
    _prepare_output_dir(local_output_path)

    training_manifest_output_path = local_output_path / TRAINING_MANIFEST_DIRNAME
    write_partitioned_parquet(
        export_df,
        str(training_manifest_output_path),
        partition_by,
    )

    local_current_path = to_abs_local_path(resolved_settings["current_output_path"])
    if local_current_path.resolve() == local_output_path.resolve():
        raise ValueError("`current_output_path` must be different from `output_path`.")

    dataset_summary_path = _write_dataset_summary(
        local_output_path=local_output_path,
        settings=resolved_settings,
        rows_by_split=rows_by_split,
        distinct_labels=distinct_labels,
        label_rows=label_rows,
        label_counts_by_split=label_counts_by_split,
        image_spec=image_spec,
    )
    _refresh_current_alias(local_output_path, local_current_path)

    registry_path = _upsert_training_dataset_registry(
        spark=spark,
        settings=resolved_settings,
        rows_by_split=rows_by_split,
        distinct_labels=distinct_labels,
    )

    minio_result: dict[str, Any] | None = None
    try:
        minio_result = _publish_training_dataset_to_minio(
            local_output_path=local_output_path,
            settings=resolved_settings,
            dataset_summary_path=dataset_summary_path,
        )
    except Exception as exc:
        print(f"[training_dataset_job] MinIO publish skipped: {exc}")

    return {
        "settings": resolved_settings,
        "rows_total": int(rows_total),
        "rows_train": int(rows_by_split.get("train", 0)),
        "rows_val": int(rows_by_split.get("val", 0)),
        "rows_test": int(rows_by_split.get("test", 0)),
        "distinct_labels": int(distinct_labels),
        "output_path": resolved_settings["output_path"],
        "output_current_path": resolved_settings["current_output_path"],
        "training_manifest_path": str(training_manifest_output_path),
        "dataset_summary_path": dataset_summary_path,
        "output_registry_path": registry_path,
        "minio": minio_result,
    }


def main() -> None:
    args = _parse_args()
    settings = load_settings(args.config)

    spark = build_spark_session(settings["app_name"], settings["master"])

    result = run_training_dataset_export(spark, settings)

    print("[training_dataset_job] settings:")
    print(json.dumps(result["settings"], indent=2))
    print(f"[training_dataset_job] rows total: {result['rows_total']}")
    print(f"[training_dataset_job] rows train: {result['rows_train']}")
    print(f"[training_dataset_job] rows val: {result['rows_val']}")
    print(f"[training_dataset_job] rows test: {result['rows_test']}")
    print(f"[training_dataset_job] distinct labels: {result['distinct_labels']}")
    print(f"[training_dataset_job] output path: {result['output_path']}")
    print(f"[training_dataset_job] output current path: {result['output_current_path']}")
    print(
        "[training_dataset_job] training manifest: "
        f"{result['training_manifest_path']}"
    )
    print(
        f"[training_dataset_job] dataset summary: {result['dataset_summary_path']}"
    )
    print(f"[training_dataset_job] output registry: {result['output_registry_path']}")

    spark.stop()


if __name__ == "__main__":
    main()
