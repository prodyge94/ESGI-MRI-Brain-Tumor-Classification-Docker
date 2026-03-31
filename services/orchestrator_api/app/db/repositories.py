from app.db.connection import get_connection

from app.schemas.jobs import Job, JobCreate
from psycopg.types.json import Json


def create_job(job: JobCreate) -> Job:
    payload = {"message": job.message}
    if job.pipeline_job_id is not None:
        payload["pipeline_job_id"] = job.pipeline_job_id

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO jobs (job_type, status, payload_json)
                VALUES (%s, %s, %s)
                RETURNING id, job_type, status
                """,
                (job.job_type, job.status, Json(payload)),
            )
            row = cur.fetchone()

        conn.commit()

    if row is None:
        raise RuntimeError("Job insert returned no row")

    job_id, job_type, status = row

    return Job(
        job_id=str(job_id),
        job_type=job_type,
        status=status,
        message=job.message,
        pipeline_job_id=job.pipeline_job_id,
    )


def list_jobs() -> list[Job]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, job_type, status, payload_json
                FROM jobs
                ORDER BY id ASC
                """
            )
            rows = cur.fetchall()

    jobs: list[Job] = []

    for row in rows:
        job_id, job_type, status, payload_json = row
        message = ""
        pipeline_job_id = None

        if isinstance(payload_json, dict):
            message = str(payload_json.get("message", ""))
            raw_pipeline_job_id = payload_json.get("pipeline_job_id")
            if raw_pipeline_job_id is not None:
                pipeline_job_id = str(raw_pipeline_job_id)

        jobs.append(
            Job(
                job_id=str(job_id),
                job_type=job_type,
                status=status,
                message=message,
                pipeline_job_id=pipeline_job_id,
            )
        )

    return jobs
