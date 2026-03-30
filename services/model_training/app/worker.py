import time

import psycopg

from app.config import (
    POLL_INTERVAL_SECONDS,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)
from app.training_runner import run_train_classifier_job


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def claim_next_train_classifier_job() -> dict[str, str] | None:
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
                SET status = %s
                FROM next_job
                WHERE jobs.id = next_job.id
                RETURNING jobs.id, jobs.job_type, jobs.status
                """,
                ("train_classifier", "pending", "running"),
            )
            row = cur.fetchone()

        conn.commit()

    if row is None:
        return None

    job_id, job_type, status = row

    return {
        "job_id": str(job_id),
        "job_type": str(job_type),
        "status": str(status),
    }


def mark_job_done(job_id: str) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET status = %s
                WHERE id = %s
                """,
                ("done", int(job_id)),
            )

        conn.commit()


def mark_job_failed(job_id: str) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET status = %s
                WHERE id = %s
                """,
                ("failed", int(job_id)),
            )

        conn.commit()


def run_worker() -> None:
    print("model-training worker ready", flush=True)

    while True:
        job = claim_next_train_classifier_job()

        if job is None:
            print("model-training idle: no train_classifier job found", flush=True)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        job_id = job["job_id"]
        print(f"model-training claimed job {job_id}", flush=True)

        try:
            print(f"model-training processing job {job_id}", flush=True)
            result = run_train_classifier_job()
            print(
                (
                    "model-training completed training run with "
                    f"{result['rows_total']} rows "
                    f"and {result['num_classes_used']} classes"
                ),
                flush=True,
            )
            mark_job_done(job_id)
            print(f"model-training completed job {job_id}", flush=True)
        except Exception:
            mark_job_failed(job_id)
            print(f"model-training failed job {job_id}", flush=True)
