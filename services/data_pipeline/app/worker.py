import time

import psycopg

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
from spark_jobs.spark_df_utils import build_spark_session


PIPELINE_JOB_TYPES = (
    "preprocess",
    "transform",
    "split",
    "export_tfrecord_dataset",
)


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def claim_next_pipeline_job() -> dict[str, str] | None:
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
                SET status = %s
                FROM next_job
                WHERE jobs.id = next_job.id
                RETURNING jobs.id, jobs.job_type, jobs.status
                """,
                PIPELINE_JOB_TYPES + ("pending", "running"),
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



def run_real_preprocess_job() -> None:
    settings = load_settings("conf/spark_preprocess.yaml")
    spark = build_spark_session(settings["app_name"], settings["master"])

    try:
        result = run_preprocess(spark, settings)
        print(
            f"data-pipeline preprocess completed with {result['rows_written']} rows",
            flush=True,
        )
    finally:
        spark.stop()



def run_worker() -> None:
    print("data-pipeline worker ready", flush=True)

    while True:
        job = claim_next_pipeline_job()

        if job is None:
            print("data-pipeline idle: no pipeline unit job found", flush=True)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        job_id = job["job_id"]
        job_type = job["job_type"]

        print(f"data-pipeline claimed {job_type} job {job_id}", flush=True)

        try:
            print(f"data-pipeline processing {job_type} job {job_id}", flush=True)

            if job_type == "preprocess":
                run_real_preprocess_job()
            else:
                time.sleep(SIMULATED_JOB_DURATION_SECONDS)

            mark_job_done(job_id)
            print(f"data-pipeline completed {job_type} job {job_id}", flush=True)

        except Exception:
            mark_job_failed(job_id)
            print(f"data-pipeline failed {job_type} job {job_id}", flush=True)
