from __future__ import annotations

from datetime import UTC, datetime
from typing import Sequence

import psycopg
from psycopg.types.json import Json


DEFAULT_RECOVERY_NOTE = "Recovered as failed after worker restart."


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def mark_job_started(
    *,
    conn: psycopg.Connection,
    job_id: str | int,
    status: str = "running",
    where_status: str | None = None,
) -> int:
    updates = {"started_at": utc_now_iso()}

    query = """
        UPDATE jobs
        SET status = %s,
            payload_json = COALESCE(payload_json, '{}'::jsonb) || %s::jsonb
        WHERE id = %s
    """
    params: list[object] = [status, Json(updates), int(job_id)]

    if where_status is not None:
        query += " AND status = %s"
        params.append(where_status)

    with conn.cursor() as cur:
        cur.execute(query, params)
        return int(cur.rowcount or 0)


def mark_job_finished(
    *,
    conn: psycopg.Connection,
    job_id: str | int,
    status: str,
    note: str | None = None,
) -> int:
    updates = {"finished_at": utc_now_iso()}
    if note:
        updates["recovery_note"] = note

    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE jobs
            SET status = %s,
                payload_json = COALESCE(payload_json, '{}'::jsonb) || %s::jsonb
            WHERE id = %s
            """,
            (status, Json(updates), int(job_id)),
        )
        return int(cur.rowcount or 0)


def recover_orphaned_jobs(
    *,
    conn: psycopg.Connection,
    job_types: Sequence[str],
    recovery_note: str = DEFAULT_RECOVERY_NOTE,
) -> tuple[int, list[str]]:
    updates = {
        "finished_at": utc_now_iso(),
        "recovery_note": recovery_note,
    }

    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE jobs
            SET status = %s,
                payload_json = COALESCE(payload_json, '{}'::jsonb) || %s::jsonb
            WHERE status = %s
              AND job_type = ANY(%s)
            RETURNING payload_json
            """,
            ("failed", Json(updates), "running", list(job_types)),
        )
        rows = cur.fetchall()

    pipeline_job_ids: list[str] = []
    for (payload_json,) in rows:
        if isinstance(payload_json, dict):
            pipeline_job_id = payload_json.get("pipeline_job_id")
            if pipeline_job_id is not None:
                pipeline_job_ids.append(str(pipeline_job_id))

    return len(rows), pipeline_job_ids
