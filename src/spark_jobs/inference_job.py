from __future__ import annotations

import argparse
import json
from typing import Any, Iterable

from pyspark.sql import Row, SparkSession

from spark_jobs.config_utils import (
    as_positive_int_or_none,
    load_config,
    parse_partition_columns,
)
from inference.schemas import prediction_schema
from inference.model_registry import load_classifier_model
from inference.classification import decode_processed_bytes, predict_classifier

_CLASSIFIER_CACHE: dict[str, Any] = {}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spark inference job.")
    parser.add_argument("--config", type=str, default="conf/spark_inference.yaml")
    return parser.parse_args()


def _resolve_settings(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_manifest_path": config["input_manifest_path"],
        "output_predictions_path": config["output_predictions_path"],
        "app_name": config.get("app_name", "mri-inference"),
        "master": config.get("master"),
        "top_k": int(config.get("top_k", 5)),
        "enabled_outputs": list(config.get("enabled_outputs", ["classification"])),
        "models": dict(config.get("models", {})),
        "partitions": as_positive_int_or_none(config.get("partitions"), "partitions"),
        "partition_by": parse_partition_columns(config.get("partition_by", [])),
    }


def _validate_input_manifest_columns(columns: list[str]) -> None:
    required_columns = {"image_id", "raw_path", "processed_bytes"}
    missing = sorted(required_columns - set(columns))
    if missing:
        raise ValueError(
            "Input manifest is missing required columns: " + ", ".join(missing)
        )


def _get_classifier_model_cached(model_path: str) -> Any:
    model = _CLASSIFIER_CACHE.get(model_path)
    if model is None:
        model = load_classifier_model(model_path)
        _CLASSIFIER_CACHE[model_path] = model
    return model


def _resolve_image_size(
    row: Row,
    *,
    input_columns: set[str],
    classifier: Any,
) -> tuple[int, int]:
    if "new_height" in input_columns and "new_width" in input_columns:
        row_height = row["new_height"]
        row_width = row["new_width"]
        if row_height is not None and row_width is not None:
            return int(row_height), int(row_width)

    input_shape = getattr(classifier, "input_shape", None)
    if (
        isinstance(input_shape, (list, tuple))
        and len(input_shape) >= 3
        and input_shape[1] is not None
        and input_shape[2] is not None
    ):
        return int(input_shape[1]), int(input_shape[2])

    return 96, 96


def _predict_partition(
    rows: Iterable[Row],
    settings: dict[str, Any],
) -> Iterable[tuple[Any, ...]]:
    classifier = None

    if "classification" in settings["enabled_outputs"]:
        classifier = _get_classifier_model_cached(
            settings["models"]["classifier_model_path"]
        )

    for row in rows:
        image_height, image_width = _resolve_image_size(
            row,
            input_columns=settings["input_columns"],
            classifier=classifier,
        )
        image_array = decode_processed_bytes(
            image_bytes=bytes(row["processed_bytes"]),
            image_height=image_height,
            image_width=image_width,
        )

        result = {
            "request_id": row["request_id"] if "request_id" in settings["input_columns"] else None,
            "image_id": row["image_id"],
            "raw_path": row["raw_path"],
            "pathology": row["pathology"] if "pathology" in settings["input_columns"] else None,
            "label_idx": row["label_idx"] if "label_idx" in settings["input_columns"] else None,
            "transform_version": row["transform_version"] if "transform_version" in settings["input_columns"] else None,
            "classifier_pred_idx": None,
            "classifier_pred_label": None,
            "classifier_confidence": None,
            "classifier_topk_json": None,
        }

        if classifier is not None:
            result.update(
                predict_classifier(classifier, image_array, top_k=settings["top_k"])
            )

        yield tuple(result[field.name] for field in prediction_schema().fields)


def run_inference(spark: SparkSession, settings: dict[str, Any]) -> dict[str, Any]:
    manifest_df = spark.read.parquet(settings["input_manifest_path"])
    _validate_input_manifest_columns(manifest_df.columns)

    runtime_settings = dict(settings)
    runtime_settings["input_columns"] = set(manifest_df.columns)

    predictions_rdd = manifest_df.rdd.mapPartitions(
        lambda rows: _predict_partition(rows, runtime_settings)
    )
    predictions_df = spark.createDataFrame(predictions_rdd, schema=prediction_schema())

    partition_by = settings["partition_by"]
    if partition_by:
        unknown = [col for col in partition_by if col not in predictions_df.columns]
        if unknown:
            raise ValueError(
                "Unknown partition columns: "
                + ", ".join(unknown)
                + ". Available columns: "
                + ", ".join(predictions_df.columns)
            )

    if settings["partitions"] is not None:
        if partition_by:
            predictions_df = predictions_df.repartition(
                settings["partitions"],
                *partition_by,
            )
        else:
            predictions_df = predictions_df.repartition(settings["partitions"])
    elif partition_by:
        predictions_df = predictions_df.repartition(*partition_by)

    writer = predictions_df.write.mode("overwrite")
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    writer.parquet(settings["output_predictions_path"])

    rows_written = spark.read.parquet(settings["output_predictions_path"]).count()

    return {
        "rows_written": rows_written,
        "output_predictions_path": settings["output_predictions_path"],
    }


def main() -> None:
    args = _parse_args()
    settings = _resolve_settings(load_config(args.config))

    builder = SparkSession.builder.appName(settings["app_name"])
    if settings["master"]:
        builder = builder.master(settings["master"])
    spark = builder.getOrCreate()

    result = run_inference(spark, settings)
    print(json.dumps(result, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
