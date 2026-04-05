#!/usr/bin/env python3
"""Spark transform job: Pillow grayscale + resize image pipeline."""

from __future__ import annotations

import argparse
import io
import os 
import json
from datetime import datetime, timezone
from typing import Any, Iterable

from PIL import Image
from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from imaging.transforms import prepare_grayscale_image, resample_filter, resize_image
from spark_jobs.config_utils import (
    as_bool,
    as_int,
    as_positive_int,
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform MRI images from bronze manifest into silver dataset."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="conf/spark_transform.yaml",
        help="YAML/JSON config path",
    )
    return parser.parse_args()


def _parse_target_size(raw_size: Any) -> tuple[int, int]:
    if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
        width = as_positive_int(raw_size[0], "target_size[0]")
        height = as_positive_int(raw_size[1], "target_size[1]")
        return width, height

    raise ValueError("Invalid `target_size`. Expected [width, height].")


def _parse_resize_strategy(value: Any) -> str:
    strategy = str(value or "keep_aspect_pad").strip().lower()
    allowed = {"stretch", "keep_aspect_pad", "center_crop"}
    if strategy not in allowed:
        raise ValueError(
            f"Invalid `resize_strategy`: {strategy}. Allowed: {sorted(allowed)}"
        )
    return strategy


def _parse_foreground_threshold(value: Any) -> int:
    threshold = as_int(value, "foreground_threshold", 12)
    if not 0 <= threshold <= 255:
        raise ValueError(
            f"Invalid `foreground_threshold`: {threshold}. Expected an integer in [0, 255]."
        )
    return threshold


def _resolve_settings(config: dict[str, Any]) -> dict[str, Any]:
    target_width, target_height = _parse_target_size(config.get("target_size", [224, 224]))
    transform_version = str(config.get("transform_version", "v1"))

    output_manifest_path = config.get("output_manifest_path")
    if output_manifest_path:
        output_manifest_path = str(output_manifest_path)
    else:
        output_manifest_path = None

    bucket_name = config.get("bucket_name")
    if bucket_name is not None:
        bucket_name = str(bucket_name).strip() or None

    export_prefix = config.get("export_prefix")
    if export_prefix:
        export_prefix = str(export_prefix).rstrip("/")
    elif bucket_name:
        export_prefix = f"silver-manifests/exports/{transform_version}"
    else:
        export_prefix = None

    current_prefix = config.get("current_prefix")
    if current_prefix:
        current_prefix = str(current_prefix).rstrip("/")
    elif bucket_name:
        current_prefix = "silver-manifests/current"
    else:
        current_prefix = None

    return {
        "input_manifest_path": config.get(
            "input_manifest_path",
            "s3a://datasets/bronze-manifests/current/manifest_bronze.parquet",
        ),
        "raw_root_path": str(config.get(
            "raw_root_path", "s3a://datasets/raw")
        ),
        "output_manifest_path": output_manifest_path,
        "bucket_name": bucket_name,
        "export_prefix": export_prefix,
        "current_prefix": current_prefix,
        "app_name": config.get("app_name", "mri-transform"),
        "master": config.get("master"),
        "partitions": as_positive_int_or_none(config.get("partitions"), "partitions"),
        "shuffle_partitions": as_positive_int_or_none(
            config.get("shuffle_partitions"), "shuffle_partitions"
        ),
        "partition_by": parse_partition_columns(
            config.get("partition_by", ["pathology", "modality"])
        ),
        "transform_version": transform_version,
        "resize_strategy": _parse_resize_strategy(config.get("resize_strategy")),
        "target_width": target_width,
        "target_height": target_height,
        "foreground_crop_enabled": as_bool(
            config.get("foreground_crop_enabled"),
            "foreground_crop_enabled",
            False,
        ),
        "foreground_mask_enabled": as_bool(
            config.get("foreground_mask_enabled"),
            "foreground_mask_enabled",
            False,
        ),
        "intensity_normalization_enabled": as_bool(
            config.get("intensity_normalization_enabled"),
            "intensity_normalization_enabled",
            False,
        ),
        "foreground_threshold": _parse_foreground_threshold(
            config.get("foreground_threshold")
        ),
    }


def load_settings(config_path: str | None = "conf/spark_transform.yaml") -> dict[str, Any]:
    """Load and normalize settings from config file."""
    return _resolve_settings(load_config(config_path))


def _build_transform_metadata_payload(
    settings: dict[str, Any],
    output_manifest_uri: str,
) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "transform_version": settings["transform_version"],
        "target_size": [settings["target_width"], settings["target_height"]],
        "resize_strategy": settings["resize_strategy"],
        "foreground_crop_enabled": settings["foreground_crop_enabled"],
        "foreground_mask_enabled": settings["foreground_mask_enabled"],
        "intensity_normalization_enabled": settings["intensity_normalization_enabled"],
        "foreground_threshold": settings["foreground_threshold"],
        "image_mode": "L",
        "image_format": "PNG",
        "transform_backend": "pillow_map_partitions",
        "input_manifest_path": settings["input_manifest_path"],
        "output_manifest_uri": output_manifest_uri,
        "partition_by": settings["partition_by"],
        "partitions": settings["partitions"],
        "shuffle_partitions": settings["shuffle_partitions"],
    }


def _transform_partition(
    rows: Iterable[Row],
    settings: dict[str, Any],
) -> Iterable[tuple[Any, ...]]:
    transform_version = settings["transform_version"]
    target_width = int(settings["target_width"])
    target_height = int(settings["target_height"])
    resize_strategy = str(settings["resize_strategy"])
    selected_resample_filter = resample_filter()

    for row in rows:
        image_id = row["image_id"]
        raw_path = str(row["raw_path"])
        pathology = row["pathology"]
        label_idx = row["label_idx"]
        modality = row["modality"]
        file_size = row["file_size"]
        raw_bytes = row["raw_bytes"]

        if raw_bytes is None:
            raise ValueError(f"Missing raw bytes for image: {image_id}")

        with Image.open(io.BytesIO(raw_bytes)) as image:
            gray = image.convert("L")
            orig_w, orig_h = gray.size
            prepared = prepare_grayscale_image(gray, settings)
            transformed = resize_image(
                image=prepared,
                target_width=target_width,
                target_height=target_height,
                strategy=resize_strategy,
                resample_filter=selected_resample_filter,
            )
            buffer = io.BytesIO()
            transformed.save(buffer, format="PNG")
            png_bytes = buffer.getvalue()

        yield (
            image_id,
            raw_path,
            pathology,
            label_idx,
            modality,
            file_size,
            png_bytes,
            len(png_bytes),
            int(orig_w),
            int(orig_h),
            target_width,
            target_height,
            1,
            transform_version,
        )


def _output_schema() -> T.StructType:
    return T.StructType(
        [
            T.StructField("image_id", T.StringType(), nullable=False),
            T.StructField("raw_path", T.StringType(), nullable=False),
            T.StructField("pathology", T.StringType(), nullable=True),
            T.StructField("label_idx", T.IntegerType(), nullable=True),
            T.StructField("modality", T.StringType(), nullable=True),
            T.StructField("file_size", T.LongType(), nullable=True),
            T.StructField("processed_bytes", T.BinaryType(), nullable=False),
            T.StructField("processed_file_size", T.LongType(), nullable=False),
            T.StructField("orig_width", T.IntegerType(), nullable=False),
            T.StructField("orig_height", T.IntegerType(), nullable=False),
            T.StructField("new_width", T.IntegerType(), nullable=False),
            T.StructField("new_height", T.IntegerType(), nullable=False),
            T.StructField("channels", T.IntegerType(), nullable=False),
            T.StructField("transform_version", T.StringType(), nullable=False),
        ]
    )


def _build_raw_bytes_df(
    spark: SparkSession,
    raw_root_path: str,
) -> DataFrame:
    return (
        spark.read.format("binaryFile")
        .option("recursiveFileLookup", "true")
        .load(raw_root_path)
        .select(
            F.col("path").alias("raw_path"),
            F.col("content").alias("raw_bytes"),
        )
    )



def _build_transform_df(
    spark: SparkSession,
    manifest_df: DataFrame,
    settings: dict[str, Any],
) -> DataFrame:
    required_columns = {
        "image_id",
        "raw_path",
        "pathology",
        "label_idx",
        "modality",
        "file_size",
    }
    missing = sorted(required_columns - set(manifest_df.columns))
    if missing:
        raise ValueError(
            "Input manifest is missing required columns: " + ", ".join(missing)
        )

    base_manifest_df = manifest_df.select(
        "image_id",
        "raw_path",
        "pathology",
        "label_idx",
        "modality",
        "file_size",
    )

    raw_bytes_df = _build_raw_bytes_df(spark, settings["raw_root_path"])

    base_df = base_manifest_df.join(raw_bytes_df, on="raw_path", how="inner")

    if base_df.count() != base_manifest_df.count():
        raise ValueError("Some raw images could not be reloaded from storage.")

    return build_transformed_df_from_raw_bytes_df(spark, base_df, settings)


def build_transformed_df_from_raw_bytes_df(
    spark: SparkSession,
    source_df: DataFrame,
    settings: dict[str, Any],
) -> DataFrame:
    required_columns = {
        "image_id",
        "raw_path",
        "pathology",
        "label_idx",
        "modality",
        "file_size",
        "raw_bytes",
    }
    missing = sorted(required_columns - set(source_df.columns))
    if missing:
        raise ValueError(
            "Transform source is missing required columns: " + ", ".join(missing)
        )

    base_df = source_df.select(
        "image_id",
        "raw_path",
        "pathology",
        "label_idx",
        "modality",
        "file_size",
        "raw_bytes",
    )
    transformed_rdd = base_df.rdd.mapPartitions(
        lambda rows: _transform_partition(rows, settings)
    )
    return spark.createDataFrame(transformed_rdd, schema=_output_schema())

def _uses_minio_outputs(settings: dict[str, Any]) -> bool:
    return bool(
        settings.get("bucket_name")
        and settings.get("export_prefix")
        and settings.get("current_prefix")
    )


def run_transform(spark: SparkSession, settings: dict[str, Any]) -> dict[str, Any]:
    """Run transform pipeline from normalized or partial settings."""
    resolved_settings = _resolve_settings(settings)

    configure_shuffle_partitions(
        spark,
        resolved_settings["shuffle_partitions"],
    )

    manifest_df = spark.read.parquet(resolved_settings["input_manifest_path"])
    input_rows = manifest_df.count()
    transformed_df = _build_transform_df(spark, manifest_df, resolved_settings)

    partition_by = resolved_settings["partition_by"]
    verify_partition_columns(transformed_df, partition_by)
    transformed_df = repartition_dataframe(
        transformed_df,
        resolved_settings["partitions"],
        partition_by,
    )

    if _uses_minio_outputs(resolved_settings):
        bucket_name = str(resolved_settings["bucket_name"])
        export_prefix = str(resolved_settings["export_prefix"])
        current_prefix = str(resolved_settings["current_prefix"])
        export_manifest_path = (
            f"s3a://{bucket_name}/{export_prefix}/manifest_silver.parquet"
        )
        current_manifest_path = (
            f"s3a://{bucket_name}/{current_prefix}/manifest_silver.parquet"
        )

        write_partitioned_parquet(
            transformed_df,
            export_manifest_path,
            partition_by,
        )
        write_partitioned_parquet(
            transformed_df,
            current_manifest_path,
            partition_by,
        )

        metadata_export_object = f"{export_prefix}/metadata.json"
        metadata_current_object = f"{current_prefix}/metadata.json"
        metadata_payload = _build_transform_metadata_payload(
            resolved_settings,
            build_s3_uri(bucket_name, f"{export_prefix}/manifest_silver.parquet"),
        )
        upload_json_bytes(
            metadata_payload,
            bucket_name=bucket_name,
            object_name=metadata_export_object,
        )
        upload_json_bytes(
            metadata_payload,
            bucket_name=bucket_name,
            object_name=metadata_current_object,
        )

        current_pointer_object = upload_json_bytes(
            {
                "transform_version": resolved_settings["transform_version"],
                "bucket": bucket_name,
                "export_prefix": export_prefix,
                "current_prefix": current_prefix,
                "manifest_export_uri": build_s3_uri(
                    bucket_name, f"{export_prefix}/manifest_silver.parquet"
                ),
                "manifest_current_uri": build_s3_uri(
                    bucket_name, f"{current_prefix}/manifest_silver.parquet"
                ),
                "metadata_export_uri": build_s3_uri(
                    bucket_name, metadata_export_object
                ),
                "metadata_current_uri": build_s3_uri(
                    bucket_name, metadata_current_object
                ),
            },
            bucket_name=bucket_name,
            object_name="silver-manifests/current.json",
        )

        minio_result = {
            "bucket_name": bucket_name,
            "export_prefix": export_prefix,
            "current_prefix": current_prefix,
            "manifest_export_uri": build_s3_uri(
                bucket_name, f"{export_prefix}/manifest_silver.parquet"
            ),
            "manifest_current_uri": build_s3_uri(
                bucket_name, f"{current_prefix}/manifest_silver.parquet"
            ),
            "metadata_export_uri": build_s3_uri(
                bucket_name, metadata_export_object
            ),
            "metadata_current_uri": build_s3_uri(
                bucket_name, metadata_current_object
            ),
            "current_pointer_uri": build_s3_uri(
                bucket_name, current_pointer_object
            ),
        }

        return {
            "settings": resolved_settings,
            "rows_written": input_rows,
            "minio": minio_result,
        }

    if not resolved_settings["output_manifest_path"]:
        raise ValueError(
            "Either MinIO output settings or `output_manifest_path` must be provided."
        )

    write_partitioned_parquet(
        transformed_df,
        resolved_settings["output_manifest_path"],
        partition_by,
    )

    return {
        "settings": resolved_settings,
        "rows_written": input_rows,
        "output_manifest_path": resolved_settings["output_manifest_path"],
        "minio": None,
    }


def main() -> None:
    args = _parse_args()
    settings = load_settings(args.config)

    spark = build_spark_session(settings["app_name"], settings["master"])

    result = run_transform(spark, settings)

    print("[transform_job] settings:")
    print(json.dumps(result["settings"], indent=2))
    print(f"[transform_job] rows written: {result['rows_written']}")
    if result.get("minio"):
        print(
            "[transform_job] current manifest: "
            f"{result['minio']['manifest_current_uri']}"
        )
        print(
            "[transform_job] current metadata: "
            f"{result['minio']['metadata_current_uri']}"
        )
    else:
        print(f"[transform_job] output manifest: {result['output_manifest_path']}")

    spark.stop()


if __name__ == "__main__":
    main()
