import time
from typing import TypedDict

import psycopg
from psycopg.types.json import Json

from app.config import (
    POLL_INTERVAL_SECONDS,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
    SIMULATED_JOB_DURATION_SECONDS,
)

from spark_jobs.preprocess_job import load_settings, run_preprocess
from spark_jobs.split_job import load_settings as load_split_settings
from spark_jobs.split_job import run_split
from spark_jobs.training_dataset_job import (
    load_settings as load_training_dataset_settings,
)
from spark_jobs.training_dataset_job import run_training_dataset_export
from spark_jobs.transform_job import load_settings as load_transform_settings
from spark_jobs.transform_job import run_transform
from spark_jobs.spark_df_utils import build_spark_session

from orchestration.artifact_repository import create_artifact
from orchestration.job_state import mark_job_finished, mark_job_started, recover_orphaned_jobs, utc_now_iso


PIPELINE_JOB_TYPES = (
    "preprocess",
    "transform",
    "split",
    "export_training_dataset",
)


class ClaimedPipelineJob(TypedDict):
    job_id: str
    job_type: str
    status: str
    pipeline_job_id: str | None


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def claim_next_pipeline_job() -> ClaimedPipelineJob | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH next_job AS (
                    SELECT id
                    FROM jobs
                    WHERE job_type IN (%s, %s, %s, %s) AND status = %s
                    ORDER BY id ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                UPDATE jobs
                SET status = %s,
                    payload_json = COALESCE(jobs.payload_json, '{}'::jsonb) || %s::jsonb
                FROM next_job
                WHERE jobs.id = next_job.id
                RETURNING jobs.id, jobs.job_type, jobs.status, jobs.payload_json
                """,
                PIPELINE_JOB_TYPES + ("pending", "running", Json({"started_at": utc_now_iso()})),
            )
            row = cur.fetchone()

        conn.commit()

    if row is None:
        return None

    job_id, job_type, status, payload_json = row
    pipeline_job_id = None
    if isinstance(payload_json, dict):
        raw_pipeline_job_id = payload_json.get("pipeline_job_id")
        if raw_pipeline_job_id is not None:
            pipeline_job_id = str(raw_pipeline_job_id)

    return {
        "job_id": str(job_id),
        "job_type": str(job_type),
        "status": str(status),
        "pipeline_job_id": pipeline_job_id,
    }
def mark_job_done(job_id: str) -> None:
    with get_connection() as conn:
        mark_job_finished(conn=conn, job_id=job_id, status="done")
        conn.commit()


def mark_job_failed(job_id: str) -> None:
    with get_connection() as conn:
        mark_job_finished(conn=conn, job_id=job_id, status="failed")
        conn.commit()


def mark_pipeline_job_running(pipeline_job_id: str) -> None:
    with get_connection() as conn:
        mark_job_started(
            conn=conn,
            job_id=pipeline_job_id,
            status="running",
            where_status="pending",
        )
        conn.commit()


def register_preprocess_artifacts(job_id: str, result: dict) -> None:
    with get_connection() as conn:
        create_artifact(
            conn=conn,
            job_id=job_id,
            artifact_type="bronze_manifest_current",
            uri=result["output_path"],
            metadata_json={
                "rows_written": result["rows_written"],
                "input_path": result["settings"]["input_path"],
                "partition_by": result["settings"]["partition_by"],
                "sample_per_group": result["settings"]["sample_per_group"],
                "sample_seed": result["settings"]["sample_seed"],
            },
        )
        conn.commit()


def register_training_dataset_artifacts(job_id: str, result: dict) -> None:
    minio_result = result.get("minio")
    if not minio_result:
        return

    with get_connection() as conn:
        create_artifact(
            conn=conn,
            job_id=job_id,
            artifact_type="training_dataset_current",
            uri=minio_result["current_uri"],
            metadata_json={
                "export_id": result["settings"]["export_id"],
                "bucket_name": minio_result["bucket_name"],
                "current_prefix": minio_result["current_prefix"],
                "export_uri": minio_result["export_uri"],
                "current_pointer_uri": minio_result["current_pointer_uri"],
                "rows_total": result["rows_total"],
                "rows_train": result["rows_train"],
                "rows_val": result["rows_val"],
                "rows_test": result["rows_test"],
            },
        )
        conn.commit()



def sync_pipeline_job_status(pipeline_job_id: str) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status, COUNT(*)
                FROM jobs
                WHERE payload_json->>'pipeline_job_id' = %s
                GROUP BY status
                """,
                (pipeline_job_id,),
            )
            status_rows = cur.fetchall()

            status_counts = {str(status): int(count) for status, count in status_rows}

            if status_counts.get("failed", 0) > 0:
                new_status = "failed"
            elif status_counts and sum(status_counts.values()) == status_counts.get("done", 0):
                new_status = "done"
            elif status_counts.get("running", 0) > 0 or status_counts.get("done", 0) > 0:
                new_status = "running"
            else:
                new_status = "pending"

            cur.execute(
                """
                UPDATE jobs
                SET status = %s,
                    payload_json = CASE
                        WHEN %s = 'running' THEN
                            COALESCE(payload_json, '{}'::jsonb)
                            || CASE
                                WHEN payload_json ? 'started_at' THEN '{}'::jsonb
                                ELSE %s::jsonb
                            END
                        WHEN %s IN ('done', 'failed') THEN
                            COALESCE(payload_json, '{}'::jsonb) || %s::jsonb
                        ELSE COALESCE(payload_json, '{}'::jsonb)
                    END
                WHERE id = %s
                """,
                (
                    new_status,
                    new_status,
                    Json({"started_at": utc_now_iso()}),
                    new_status,
                    Json({"finished_at": utc_now_iso()}),
                    int(pipeline_job_id),
                ),
            )

        conn.commit()



def run_preprocess_job() -> dict:
    settings = load_settings("conf/spark_preprocess.yaml")
    spark = build_spark_session(settings["app_name"], settings["master"])

    try:
        result = run_preprocess(spark, settings)
        print(
            f"ml-preprocessing preprocess completed with {result['rows_written']} rows",
            flush=True,
        )
        return result 
    finally:
        spark.stop()


def run_transform_job() -> dict:
    settings = load_transform_settings("conf/spark_transform.yaml")
    spark = build_spark_session(settings["app_name"], settings["master"])

    try:
        result = run_transform(spark, settings)
        print(
            f"ml-preprocessing transform completed with {result['rows_written']} rows",
            flush=True,
        )
        return result 
    finally:
        spark.stop()


def run_split_job() -> dict:
    settings = load_split_settings("conf/spark_split.yaml")
    spark = build_spark_session(settings["app_name"], settings["master"])

    try:
        result = run_split(spark, settings)
        print(
            (
                "ml-preprocessing split completed with "
                f"{result['rows_total']} rows "
                f"(train={result['rows_train']}, "
                f"val={result['rows_val']}, "
                f"test={result['rows_test']})"
            ),
            flush=True,
        )
        return result 
    finally:
        spark.stop()


def register_transform_artifacts(job_id: str, result: dict) -> None:
    minio_result = result.get("minio")
    if not minio_result:
        return

    with get_connection() as conn:
        create_artifact(
            conn=conn,
            job_id=job_id,
            artifact_type="silver_manifest_current",
            uri=minio_result["manifest_current_uri"],
            metadata_json={
                "transform_version": result["settings"]["transform_version"],
                "manifest_export_uri": minio_result["manifest_export_uri"],
                "metadata_current_uri": minio_result["metadata_current_uri"],
                "metadata_export_uri": minio_result["metadata_export_uri"],
                "current_pointer_uri": minio_result["current_pointer_uri"],
                "rows_written": result["rows_written"],
            },
        )
        conn.commit()


def register_split_artifacts(job_id: str, result: dict) -> None:
    current_uri = result["output_current_manifest_path"]
    export_uri = result["output_manifest_path"]

    with get_connection() as conn:
        create_artifact(
            conn=conn,
            job_id=job_id,
            artifact_type="split_manifest_current",
            uri=current_uri,
            metadata_json={
                "export_uri": export_uri,
                "input_manifest_path": result["settings"]["input_manifest_path"],
                "output_splits_path": result["settings"]["output_splits_path"],
                "rows_total": result["rows_total"],
                "rows_train": result["rows_train"],
                "rows_val": result["rows_val"],
                "rows_test": result["rows_test"],
                "split_id": result["settings"]["split_id"],
                "seed": result["settings"]["seed"],
                "train_ratio": result["settings"]["train_ratio"],
                "val_ratio": result["settings"]["val_ratio"],
                "test_ratio": result["settings"]["test_ratio"],
                "partition_by": result["settings"]["partition_by"],
                "partitions": result["settings"]["partitions"],
                "shuffle_partitions": result["settings"]["shuffle_partitions"],
            },
        )
        conn.commit()


def run_export_training_dataset_job() -> dict:
    settings = load_training_dataset_settings("conf/spark_training_dataset.yaml")
    spark = build_spark_session(settings["app_name"], settings["master"])

    try:
        result = run_training_dataset_export(spark, settings)
        print(
            (
                "ml-preprocessing training dataset export completed with "
                f"{result['rows_total']} rows "
                f"(train={result['rows_train']}, "
                f"val={result['rows_val']}, "
                f"test={result['rows_test']})"
            ),
            flush=True,
        )
        if result.get("minio"):
            print(
                (
                    "ml-preprocessing training dataset published to "
                    f"{result['minio']['export_uri']} "
                    f"(current={result['minio']['current_uri']})"
                ),
                flush=True,
            )
        return result 
    finally:
        spark.stop()


def run_worker() -> None:
    print("ml-preprocessing worker ready", flush=True)
    with get_connection() as conn:
        recovered_count, recovered_pipeline_ids = recover_orphaned_jobs(
            conn=conn,
            job_types=list(PIPELINE_JOB_TYPES),
        )
        conn.commit()
    if recovered_count:
        for pipeline_job_id in sorted(set(recovered_pipeline_ids), key=int):
            sync_pipeline_job_status(pipeline_job_id)
        print(
            (
                "ml-preprocessing recovered "
                f"{recovered_count} orphaned pipeline unit job(s)"
            ),
            flush=True,
        )

    while True:
        job = claim_next_pipeline_job()

        if job is None:
            print("ml-preprocessing idle: no pipeline unit job found", flush=True)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        job_id = job["job_id"]
        job_type = job["job_type"]
        pipeline_job_id = job["pipeline_job_id"]

        print(f"ml-preprocessing claimed {job_type} job {job_id}", flush=True)
        if pipeline_job_id is not None:
            mark_pipeline_job_running(pipeline_job_id)

        try:
            print(f"ml-preprocessing processing {job_type} job {job_id}", flush=True)

            if job_type == "preprocess":
                result = run_preprocess_job()
                register_preprocess_artifacts(job_id=job_id, result=result)
            elif job_type == "transform":
                result = run_transform_job()
                register_transform_artifacts(job_id=job_id, result=result)
            elif job_type == "split":
                result = run_split_job()
                register_split_artifacts(job_id=job_id, result=result)
            elif job_type == "export_training_dataset":
                result = run_export_training_dataset_job()
                register_training_dataset_artifacts(job_id=job_id, result=result)
            else:
                time.sleep(SIMULATED_JOB_DURATION_SECONDS)

            mark_job_done(job_id)
            if pipeline_job_id is not None:
                sync_pipeline_job_status(pipeline_job_id)
            print(f"ml-preprocessing completed {job_type} job {job_id}", flush=True)

        except Exception as exc:
            mark_job_failed(job_id)
            if pipeline_job_id is not None:
                sync_pipeline_job_status(pipeline_job_id)
            print(f"ml-preprocessing failed {job_type} job {job_id}: {exc}", flush=True)
