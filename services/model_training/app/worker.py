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
)
from app.training_runner import run_train_classifier_job

from orchestration.artifact_repository import create_artifact
from orchestration.job_state import mark_job_finished, mark_job_started, recover_orphaned_jobs, utc_now_iso


class ClaimedTrainingJob(TypedDict):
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


def claim_next_train_classifier_job() -> ClaimedTrainingJob | None:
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
                RETURNING jobs.id, jobs.job_type, jobs.status, jobs.payload_json
                """,
                ("train_classifier", "pending", "running", Json({"started_at": utc_now_iso()})),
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


def register_model_artifacts(job_id: str, result: dict) -> None:
    minio_result = result.get("minio")
    if not minio_result:
        return

    with get_connection() as conn:
        create_artifact(
            conn=conn,
            job_id=job_id,
            artifact_type="model_artifacts_current",
            uri=minio_result["current_uri"],
            metadata_json={
                "bucket_name": minio_result["bucket_name"],
                "current_prefix": minio_result["current_prefix"],
                "export_uri": minio_result["export_uri"],
                "rows_total": result["rows_total"],
                "num_classes_used": result["num_classes_used"],
                "dataset_current_uri": (
                    result["dataset_minio"]["current_uri"]
                    if result.get("dataset_minio")
                    else None
                ),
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


def run_worker() -> None:
    print("model-training worker ready", flush=True)
    with get_connection() as conn:
        recovered_count, recovered_pipeline_ids = recover_orphaned_jobs(
            conn=conn,
            job_types=["train_classifier"],
        )
        conn.commit()
    if recovered_count:
        for pipeline_job_id in sorted(set(recovered_pipeline_ids), key=int):
            sync_pipeline_job_status(pipeline_job_id)
        print(
            (
                "model-training recovered "
                f"{recovered_count} orphaned train_classifier job(s)"
            ),
            flush=True,
        )

    while True:
        job = claim_next_train_classifier_job()

        if job is None:
            print("model-training idle: no train_classifier job found", flush=True)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        job_id = job["job_id"]
        pipeline_job_id = job["pipeline_job_id"]
        print(f"model-training claimed job {job_id}", flush=True)
        if pipeline_job_id is not None:
            mark_pipeline_job_running(pipeline_job_id)

        try:
            print(f"model-training processing job {job_id}", flush=True)
            result = run_train_classifier_job()
            register_model_artifacts(job_id, result)

            if result.get("dataset_minio"):
                print(
                    (
                        "model-training loaded training dataset from "
                        f"{result['dataset_minio']['current_uri']} "
                        f"into {result['dataset_minio']['local_cache_dir']}"
                    ),
                    flush=True,
                )

            print(
                (
                    "model-training completed training run with "
                    f"{result['rows_total']} rows "
                    f"and {result['num_classes_used']} classes"
                ),
                flush=True,
            )

            if result.get("minio"):
                print(
                    (
                        "model-training model artifacts published to "
                        f"{result['minio']['export_uri']} "
                        f"(current={result['minio']['current_uri']})"
                    ),
                    flush=True,
                )

            mark_job_done(job_id)
            if pipeline_job_id is not None:
                sync_pipeline_job_status(pipeline_job_id)
            print(f"model-training completed job {job_id}", flush=True)
        except Exception as exc:
            mark_job_failed(job_id)
            if pipeline_job_id is not None:
                sync_pipeline_job_status(pipeline_job_id)
            print(f"model-training failed job {job_id}: {exc}", flush=True)
