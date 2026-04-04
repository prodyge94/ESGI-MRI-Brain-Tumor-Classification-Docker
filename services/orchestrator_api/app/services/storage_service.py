from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from minio import Minio

from app.config import (
    MINIO_ACCESS_KEY,
    MINIO_BUCKET_DATASETS,
    MINIO_ENDPOINT,
    MINIO_SECURE,
    MINIO_SECRET_KEY,
)


def get_minio_client() -> Minio:
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )


def upload_inference_image(
    *,
    request_id: str,
    filename: str,
    content: bytes,
    content_type: str | None,
) -> dict[str, str]:
    object_name = (
        f"inference-requests/{request_id}/raw/{Path(filename).name}"
    )
    client = get_minio_client()
    client.put_object(
        bucket_name=MINIO_BUCKET_DATASETS,
        object_name=object_name,
        data=BytesIO(content),
        length=len(content),
        content_type=content_type or "application/octet-stream",
    )
    return {
        "bucket_name": MINIO_BUCKET_DATASETS,
        "object_name": object_name,
        "image_uri": f"s3://{MINIO_BUCKET_DATASETS}/{object_name}",
    }
