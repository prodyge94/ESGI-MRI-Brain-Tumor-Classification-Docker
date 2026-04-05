from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any, TypedDict

import psycopg
from psycopg.types.json import Json
from pyspark.sql import functions as F
from pyspark.sql import types as T

from app.config import (
    DEFAULT_OUTPUT_BUCKET_NAME,
    POLL_INTERVAL_SECONDS,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)
from orchestration.job_state import mark_job_finished, recover_orphaned_jobs, utc_now_iso
from spark_jobs.config_utils import load_config
from spark_jobs.inference_job import _resolve_settings, run_inference
from spark_jobs.spark_df_utils import build_spark_session
from spark_jobs.transform_job import (
    build_transformed_df_from_raw_bytes_df,
    load_settings as load_transform_settings,
)
from storage.minio_utils import build_s3_uri, upload_json_bytes


class ClaimedBatchInferenceJob(TypedDict):
    job_id: str
    status: str
    payload_json: dict[str, Any]


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def claim_next_predict_batch_job() -> ClaimedBatchInferenceJob | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH next_job AS (
                    SELECT id
                    FROM jobs
                    WHERE job_type = %s AND status = %s
                    ORDER BY id ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE jobs
                SET status = %s,
                    payload_json = COALESCE(jobs.payload_json, '{}'::jsonb) || %s::jsonb
                FROM next_job
                WHERE jobs.id = next_job.id
                RETURNING jobs.id, jobs.status, jobs.payload_json
                """,
                ("predict_batch", "pending", "running", Json({"started_at": utc_now_iso()})),
            )
            row = cur.fetchone()

        conn.commit()

    if row is None:
        return None

    job_id, status, payload_json = row
    return {
        "job_id": str(job_id),
        "status": str(status),
        "payload_json": payload_json if isinstance(payload_json, dict) else {},
    }
def mark_job_done(job_id: str) -> None:
    with get_connection() as conn:
        mark_job_finished(conn=conn, job_id=job_id, status="done")
        conn.commit()


def mark_job_failed(job_id: str) -> None:
    with get_connection() as conn:
        mark_job_finished(conn=conn, job_id=job_id, status="failed")
        conn.commit()


def create_batch_result(
    *,
    job_id: str,
    request_id: str,
    input_mode: str,
    input_reference: str,
    predictions_uri: str,
    summary_uri: str,
    rows_total: int,
    summary_json: dict[str, Any],
) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO inference_batch_results (
                    job_id,
                    request_id,
                    input_mode,
                    input_reference,
                    predictions_uri,
                    summary_uri,
                    rows_total,
                    summary_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (request_id) DO UPDATE
                SET
                    job_id = EXCLUDED.job_id,
                    input_mode = EXCLUDED.input_mode,
                    input_reference = EXCLUDED.input_reference,
                    predictions_uri = EXCLUDED.predictions_uri,
                    summary_uri = EXCLUDED.summary_uri,
                    rows_total = EXCLUDED.rows_total,
                    summary_json = EXCLUDED.summary_json
                """,
                (
                    int(job_id),
                    request_id,
                    input_mode,
                    input_reference,
                    predictions_uri,
                    summary_uri,
                    rows_total,
                    Json(summary_json),
                ),
            )
        conn.commit()


def _s3_to_s3a(uri: str) -> str:
    if uri.startswith("s3a://"):
        return uri
    if uri.startswith("s3://"):
        return "s3a://" + uri.removeprefix("s3://")
    return uri


def _build_batch_summary(
    *,
    spark,
    predictions_path: str,
    request_id: str,
    input_mode: str,
    input_reference: str,
    predictions_uri: str,
) -> dict[str, Any]:
    predictions_df = spark.read.parquet(predictions_path)
    rows_total = int(predictions_df.count())

    label_rows = (
        predictions_df.groupBy("classifier_pred_label")
        .count()
        .orderBy(F.col("count").desc(), F.col("classifier_pred_label").asc())
        .collect()
    )

    predicted_label_counts = {
        str(row["classifier_pred_label"] or "unknown"): int(row["count"])
        for row in label_rows
    }

    return {
        "request_id": request_id,
        "input_mode": input_mode,
        "input_reference": input_reference,
        "predictions_uri": predictions_uri,
        "rows_total": rows_total,
        "predicted_label_counts": predicted_label_counts,
        "created_at": datetime.now(UTC).isoformat(),
    }


def _build_raw_prefix_source_df(spark, raw_root_path: str):
    image_pattern = r"(?i)\.(jpg|jpeg|png)$"
    input_df = (
        spark.read.format("binaryFile")
        .option("recursiveFileLookup", "true")
        .load(raw_root_path)
    )

    return (
        input_df.filter(F.col("path").rlike(image_pattern))
        .withColumn("__filename", F.regexp_extract(F.col("path"), r"([^/\\]+)$", 1))
        .filter(~F.col("__filename").rlike(r"^\."))
        .drop("__filename")
        .select(
            F.sha2(F.col("path"), 256).alias("image_id"),
            F.col("path").alias("raw_path"),
            F.lit(None).cast(T.StringType()).alias("pathology"),
            F.lit(None).cast(T.IntegerType()).alias("label_idx"),
            F.lit(None).cast(T.StringType()).alias("modality"),
            F.col("length").cast("long").alias("file_size"),
            F.col("content").alias("raw_bytes"),
        )
    )


def _run_manifest_batch_job(
    *,
    request_id: str,
    input_reference: str,
    output_bucket_name: str,
    output_prefix: str,
) -> dict[str, Any]:
    raw_config = load_config("conf/spark_inference.yaml")
    settings = _resolve_settings(raw_config)
    settings["input_manifest_path"] = _s3_to_s3a(input_reference)
    settings["output_predictions_path"] = _s3_to_s3a(
        build_s3_uri(output_bucket_name, f"{output_prefix}/predictions.parquet")
    )
    settings["output_artifacts_path"] = None
    settings["write_visual_artifacts"] = False
    settings["app_name"] = f"mri-batch-inference-{request_id}"

    spark = build_spark_session(settings["app_name"], settings["master"])
    try:
        inference_result = run_inference(spark, settings)
        predictions_uri = build_s3_uri(
            output_bucket_name,
            f"{output_prefix}/predictions.parquet",
        )
        summary_payload = _build_batch_summary(
            spark=spark,
            predictions_path=inference_result["output_predictions_path"],
            request_id=request_id,
            input_mode="manifest",
            input_reference=input_reference,
            predictions_uri=predictions_uri,
        )
        summary_object_name = upload_json_bytes(
            summary_payload,
            bucket_name=output_bucket_name,
            object_name=f"{output_prefix}/summary.json",
        )
        return {
            "predictions_uri": predictions_uri,
            "summary_uri": build_s3_uri(output_bucket_name, summary_object_name),
            "rows_total": int(summary_payload["rows_total"]),
            "summary": summary_payload,
        }
    finally:
        spark.stop()


def _run_raw_prefix_batch_job(
    *,
    request_id: str,
    input_bucket_name: str,
    input_prefix: str,
    input_reference: str,
    output_bucket_name: str,
    output_prefix: str,
) -> dict[str, Any]:
    raw_root_path = _s3_to_s3a(build_s3_uri(input_bucket_name, input_prefix))
    intermediate_manifest_uri = build_s3_uri(
        output_bucket_name,
        f"{output_prefix}/prepared_manifest.parquet",
    )
    intermediate_manifest_path = _s3_to_s3a(intermediate_manifest_uri)

    inference_raw_config = load_config("conf/spark_inference.yaml")
    inference_settings = _resolve_settings(inference_raw_config)
    inference_settings["input_manifest_path"] = intermediate_manifest_path
    inference_settings["output_predictions_path"] = _s3_to_s3a(
        build_s3_uri(output_bucket_name, f"{output_prefix}/predictions.parquet")
    )
    inference_settings["output_artifacts_path"] = None
    inference_settings["write_visual_artifacts"] = False
    inference_settings["app_name"] = f"mri-batch-inference-{request_id}"

    transform_settings = load_transform_settings("conf/spark_transform.yaml")
    transform_settings["raw_root_path"] = raw_root_path
    transform_settings["partition_by"] = []
    transform_settings["app_name"] = f"mri-batch-prepare-{request_id}"

    spark = build_spark_session(inference_settings["app_name"], inference_settings["master"])
    try:
        source_df = _build_raw_prefix_source_df(spark, raw_root_path)
        if source_df.count() == 0:
            raise ValueError(f"No image files found under raw prefix: {input_reference}")

        transformed_df = build_transformed_df_from_raw_bytes_df(
            spark,
            source_df,
            transform_settings,
        )
        transformed_df.write.mode("overwrite").parquet(intermediate_manifest_path)

        inference_result = run_inference(spark, inference_settings)
        predictions_uri = build_s3_uri(
            output_bucket_name,
            f"{output_prefix}/predictions.parquet",
        )
        summary_payload = _build_batch_summary(
            spark=spark,
            predictions_path=inference_result["output_predictions_path"],
            request_id=request_id,
            input_mode="raw_prefix",
            input_reference=input_reference,
            predictions_uri=predictions_uri,
        )
        summary_payload["prepared_manifest_uri"] = intermediate_manifest_uri

        summary_object_name = upload_json_bytes(
            summary_payload,
            bucket_name=output_bucket_name,
            object_name=f"{output_prefix}/summary.json",
        )
        return {
            "predictions_uri": predictions_uri,
            "summary_uri": build_s3_uri(output_bucket_name, summary_object_name),
            "rows_total": int(summary_payload["rows_total"]),
            "summary": summary_payload,
        }
    finally:
        spark.stop()


def run_worker() -> None:
    print("inference-batch-worker ready", flush=True)
    with get_connection() as conn:
        recovered_count, _ = recover_orphaned_jobs(
            conn=conn,
            job_types=["predict_batch"],
        )
        conn.commit()
    if recovered_count:
        print(
            (
                "inference-batch-worker recovered "
                f"{recovered_count} orphaned predict_batch job(s)"
            ),
            flush=True,
        )

    while True:
        job = claim_next_predict_batch_job()

        if job is None:
            print("inference-batch-worker idle: no predict_batch job found", flush=True)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        job_id = job["job_id"]
        payload = job["payload_json"]
        print(f"inference-batch-worker claimed job {job_id}", flush=True)

        try:
            request_id = str(payload["request_id"])
            input_mode = str(payload["input_mode"])
            input_reference = str(payload["input_reference"])
            input_payload = payload.get("input") if isinstance(payload.get("input"), dict) else {}
            output = payload.get("output") if isinstance(payload.get("output"), dict) else {}
            output_bucket_name = str(output.get("bucket_name", DEFAULT_OUTPUT_BUCKET_NAME))
            output_prefix = str(output.get("prefix", f"inference-batches/{request_id}")).strip("/")

            if input_mode == "manifest":
                result = _run_manifest_batch_job(
                    request_id=request_id,
                    input_reference=input_reference,
                    output_bucket_name=output_bucket_name,
                    output_prefix=output_prefix,
                )
            elif input_mode == "raw_prefix":
                input_bucket_name = str(input_payload.get("bucket_name", "")).strip()
                input_prefix = str(input_payload.get("prefix", "")).strip().strip("/")
                if not input_bucket_name or not input_prefix:
                    raise ValueError(
                        "`input.bucket_name` and `input.prefix` are required for raw_prefix mode."
                    )
                result = _run_raw_prefix_batch_job(
                    request_id=request_id,
                    input_bucket_name=input_bucket_name,
                    input_prefix=input_prefix,
                    input_reference=input_reference,
                    output_bucket_name=output_bucket_name,
                    output_prefix=output_prefix,
                )
            else:
                raise NotImplementedError(
                    f"Unsupported input_mode for execution: {input_mode}"
                )

            create_batch_result(
                job_id=job_id,
                request_id=request_id,
                input_mode=input_mode,
                input_reference=input_reference,
                predictions_uri=result["predictions_uri"],
                summary_uri=result["summary_uri"],
                rows_total=result["rows_total"],
                summary_json=result["summary"],
            )
            mark_job_done(job_id)
            print(
                (
                    "inference-batch-worker completed job "
                    f"{job_id} with {result['rows_total']} predictions"
                ),
                flush=True,
            )
        except Exception as exc:
            mark_job_failed(job_id)
            print(f"inference-batch-worker failed job {job_id}: {exc}", flush=True)
