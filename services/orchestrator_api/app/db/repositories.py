from typing import Any

from app.db.connection import get_connection

from app.schemas.jobs import Job, JobCreate
from psycopg.types.json import Json


def create_job(job: JobCreate) -> Job:
    payload = {"message": job.message}
    if job.pipeline_job_id is not None:
        payload["pipeline_job_id"] = job.pipeline_job_id
    if job.payload_json:
        payload.update(job.payload_json)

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
                SELECT id, job_type, status, payload_json, created_at
                FROM jobs
                ORDER BY id ASC
                """
            )
            rows = cur.fetchall()

    jobs: list[Job] = []

    for row in rows:
        job_id, job_type, status, payload_json, created_at = row
        message = ""
        pipeline_job_id = None
        started_at = None
        finished_at = None

        if isinstance(payload_json, dict):
            message = str(payload_json.get("message", ""))
            raw_pipeline_job_id = payload_json.get("pipeline_job_id")
            if raw_pipeline_job_id is not None:
                pipeline_job_id = str(raw_pipeline_job_id)
            raw_started_at = payload_json.get("started_at")
            if raw_started_at is not None:
                started_at = str(raw_started_at)
            raw_finished_at = payload_json.get("finished_at")
            if raw_finished_at is not None:
                finished_at = str(raw_finished_at)

        jobs.append(
            Job(
                job_id=str(job_id),
                job_type=job_type,
                status=status,
                message=message,
                pipeline_job_id=pipeline_job_id,
                created_at=created_at.isoformat() if created_at is not None else None,
                started_at=started_at,
                finished_at=finished_at,
            )
        )

    return jobs


def get_predict_image_job(request_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, status, payload_json
                FROM jobs
                WHERE job_type = %s
                  AND payload_json->>'request_id' = %s
                ORDER BY id DESC
                LIMIT 1
                """,
                ("predict_image", request_id),
            )
            row = cur.fetchone()

    if row is None:
        return None

    job_id, status, payload_json = row
    payload = payload_json if isinstance(payload_json, dict) else {}
    return {
        "job_id": str(job_id),
        "status": str(status),
        "payload_json": payload,
    }


def get_predict_batch_job(request_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, status, payload_json
                FROM jobs
                WHERE job_type = %s
                  AND payload_json->>'request_id' = %s
                ORDER BY id DESC
                LIMIT 1
                """,
                ("predict_batch", request_id),
            )
            row = cur.fetchone()

    if row is None:
        return None

    job_id, status, payload_json = row
    payload = payload_json if isinstance(payload_json, dict) else {}
    return {
        "job_id": str(job_id),
        "status": str(status),
        "payload_json": payload,
    }


def create_inference_result(
    *,
    job_id: str | int,
    request_id: str,
    image_uri: str,
    predicted_label_idx: int | None,
    predicted_label: str | None,
    confidence: float | None,
    topk_json: list[dict[str, Any]] | None,
) -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO inference_results (
                    job_id,
                    request_id,
                    image_uri,
                    predicted_label_idx,
                    predicted_label,
                    confidence,
                    topk_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (request_id) DO UPDATE
                SET
                    job_id = EXCLUDED.job_id,
                    image_uri = EXCLUDED.image_uri,
                    predicted_label_idx = EXCLUDED.predicted_label_idx,
                    predicted_label = EXCLUDED.predicted_label,
                    confidence = EXCLUDED.confidence,
                    topk_json = EXCLUDED.topk_json
                """,
                (
                    int(job_id),
                    request_id,
                    image_uri,
                    predicted_label_idx,
                    predicted_label,
                    confidence,
                    Json(topk_json or []),
                ),
            )
        conn.commit()


def get_inference_result(request_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    request_id,
                    image_uri,
                    predicted_label_idx,
                    predicted_label,
                    confidence,
                    topk_json,
                    created_at
                FROM inference_results
                WHERE request_id = %s
                """,
                (request_id,),
            )
            row = cur.fetchone()

    if row is None:
        return None

    (
        request_id_value,
        image_uri,
        predicted_label_idx,
        predicted_label,
        confidence,
        topk_json,
        created_at,
    ) = row
    return {
        "request_id": str(request_id_value),
        "image_uri": str(image_uri),
        "predicted_label_idx": (
            None if predicted_label_idx is None else int(predicted_label_idx)
        ),
        "predicted_label": (
            None if predicted_label is None else str(predicted_label)
        ),
        "confidence": None if confidence is None else float(confidence),
        "topk": topk_json if isinstance(topk_json, list) else [],
        "created_at": created_at.isoformat() if created_at is not None else None,
    }


def create_inference_batch_result(
    *,
    job_id: str | int,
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


def get_inference_batch_result(request_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    request_id,
                    input_mode,
                    input_reference,
                    predictions_uri,
                    summary_uri,
                    rows_total,
                    summary_json,
                    created_at
                FROM inference_batch_results
                WHERE request_id = %s
                """,
                (request_id,),
            )
            row = cur.fetchone()

    if row is None:
        return None

    (
        request_id_value,
        input_mode,
        input_reference,
        predictions_uri,
        summary_uri,
        rows_total,
        summary_json,
        created_at,
    ) = row
    return {
        "request_id": str(request_id_value),
        "input_mode": str(input_mode),
        "input_reference": str(input_reference),
        "predictions_uri": str(predictions_uri),
        "summary_uri": str(summary_uri),
        "rows_total": int(rows_total),
        "summary": summary_json if isinstance(summary_json, dict) else {},
        "created_at": created_at.isoformat() if created_at is not None else None,
    }
