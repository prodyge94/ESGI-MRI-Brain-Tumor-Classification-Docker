

from typing import Any 

import psycopg 
from psycopg.types.json import Json 


def _normalize_artifact_uri(uri: str) -> str:
    if uri.startswith("s3a://"):
        return "s3://" + uri.removeprefix("s3a://")
    return uri


def create_artifact(
    *,
    conn: psycopg.Connection,
    job_id: str | int | None,
    artifact_type: str,
    uri: str,
    metadata_json: dict[str, Any] | None = None,
) -> None:
    normalized_uri = _normalize_artifact_uri(uri)

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO artifacts (job_id, artifact_type, uri, metadata_json)
            VALUES (%s, %s, %s, %s)
            """,
            (
                None if job_id is None else int(job_id),
                artifact_type,
                normalized_uri,
                Json(metadata_json or {}),
            )
        )