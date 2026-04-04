
import argparse
import os
import json
from datetime import datetime, timezone
from typing import Any

from pyspark.sql import DataFrame, SparkSession, functions as F

from spark_jobs.config_utils import (
    as_int,
    as_positive_int_or_none,
    load_config,
    parse_partition_columns,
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

    bucket_name = str(
        config.get("bucket_name", os.getenv("MINIO_BUCKET_DATASETS", "datasets"))
    )
    export_prefix = config.get("export_prefix")
    if export_prefix:
        export_prefix = str(export_prefix).rstrip("/")
    else:
        export_prefix = f"training-datasets/exports/{export_id}"

    current_prefix = str(
        config.get("current_prefix", "training-datasets/current")
    ).rstrip("/")

    return {
        "input_manifest_path": str(
            config.get(
                "input_manifest_path",
                "s3a://datasets/splits/current/training_manifest.parquet",
            )
        ),
        "bucket_name": bucket_name,
        "export_prefix": export_prefix,
        "current_prefix": current_prefix,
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


def _build_dataset_summary_payload(
    *,
    settings: dict[str, Any],
    rows_by_split: dict[str, int],
    distinct_labels: int,
    label_rows: list[dict[str, Any]],
    label_counts_by_split: dict[str, dict[str, int]],
    image_spec: dict[str, int] | None,
) -> dict[str, Any]:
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
        "output_format": settings["output_format"],
        "bucket_name": settings["bucket_name"],
        "export_prefix": settings["export_prefix"],
        "current_prefix": settings["current_prefix"],
        "training_manifest_uri": build_s3_uri(
            settings["bucket_name"],
            f"{settings['export_prefix']}/{TRAINING_MANIFEST_DIRNAME}",
        ),
        "dataset_summary_uri": build_s3_uri(
            settings["bucket_name"],
            f"{settings['export_prefix']}/{DATASET_SUMMARY_FILENAME}",
        ),
    }
    if image_spec is not None:
        summary_payload.update(image_spec)

    return summary_payload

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

    export_manifest_path = (
        f"s3a://{resolved_settings['bucket_name']}/"
        f"{resolved_settings['export_prefix']}/{TRAINING_MANIFEST_DIRNAME}"
    )
    current_manifest_path = (
        f"s3a://{resolved_settings['bucket_name']}/"
        f"{resolved_settings['current_prefix']}/{TRAINING_MANIFEST_DIRNAME}"
    )

    write_partitioned_parquet(
        export_df,
        export_manifest_path,
        partition_by,
    )
    write_partitioned_parquet(
        export_df,
        current_manifest_path,
        partition_by,
    )

    summary_payload = _build_dataset_summary_payload(
        settings=resolved_settings,
        rows_by_split=rows_by_split,
        distinct_labels=distinct_labels,
        label_rows=label_rows,
        label_counts_by_split=label_counts_by_split,
        image_spec=image_spec,
    )

    dataset_summary_export_object = (
        f"{resolved_settings['export_prefix']}/{DATASET_SUMMARY_FILENAME}"
    )
    dataset_summary_current_object = (
        f"{resolved_settings['current_prefix']}/{DATASET_SUMMARY_FILENAME}"
    )

    upload_json_bytes(
        summary_payload,
        bucket_name=resolved_settings["bucket_name"],
        object_name=dataset_summary_export_object,
    )
    upload_json_bytes(
        summary_payload,
        bucket_name=resolved_settings["bucket_name"],
        object_name=dataset_summary_current_object,
    )

    current_pointer_object = upload_json_bytes(
        {
            "export_id": resolved_settings["export_id"],
            "bucket": resolved_settings["bucket_name"],
            "export_prefix": resolved_settings["export_prefix"],
            "current_prefix": resolved_settings["current_prefix"],
            "dataset_summary_object": dataset_summary_export_object,
            "training_manifest_object": (
                f"{resolved_settings['export_prefix']}/{TRAINING_MANIFEST_DIRNAME}"
            ),
            "published_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        bucket_name=resolved_settings["bucket_name"],
        object_name="training-datasets/current.json",
    )

    minio_result = {
        "bucket_name": resolved_settings["bucket_name"],
        "export_prefix": resolved_settings["export_prefix"],
        "current_prefix": resolved_settings["current_prefix"],
        "export_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            resolved_settings["export_prefix"],
        ),
        "current_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            resolved_settings["current_prefix"],
        ),
        "current_pointer_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            current_pointer_object,
        ),
    }

    return {
        "settings": resolved_settings,
        "rows_total": int(rows_total),
        "rows_train": int(rows_by_split.get("train", 0)),
        "rows_val": int(rows_by_split.get("val", 0)),
        "rows_test": int(rows_by_split.get("test", 0)),
        "distinct_labels": int(distinct_labels),
        "training_manifest_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            f"{resolved_settings['export_prefix']}/{TRAINING_MANIFEST_DIRNAME}",
        ),
        "current_training_manifest_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            f"{resolved_settings['current_prefix']}/{TRAINING_MANIFEST_DIRNAME}",
        ),
        "dataset_summary_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            dataset_summary_export_object,
        ),
        "current_dataset_summary_uri": build_s3_uri(
            resolved_settings["bucket_name"],
            dataset_summary_current_object,
        ),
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
    print(
        "[training_dataset_job] export training manifest: "
        f"{result['training_manifest_uri']}"
    )
    print(
        "[training_dataset_job] current training manifest: "
        f"{result['current_training_manifest_uri']}"
    )
    print(
        f"[training_dataset_job] export dataset summary: {result['dataset_summary_uri']}"
    )
    print(
        "[training_dataset_job] current dataset summary: "
        f"{result['current_dataset_summary_uri']}"
    )

    spark.stop()


if __name__ == "__main__":
    main()
