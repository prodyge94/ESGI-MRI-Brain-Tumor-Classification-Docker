from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import psycopg
from PIL import Image
from psycopg.types.json import Json

from app.config import (
    CLASSIFIER_MODEL_URI,
    POLL_INTERVAL_SECONDS,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
)
from inference.classification import predict_classifier
from inference.model_registry import load_classifier_model
from imaging.transforms import prepare_grayscale_image, resample_filter, resize_image
from orchestration.job_state import mark_job_finished, recover_orphaned_jobs, utc_now_iso
from spark_jobs.config_utils import load_config
from storage.minio_utils import get_minio_client


class ClaimedInferenceJob(TypedDict):
    job_id: str
    status: str
    payload_json: dict[str, Any]


_CLASSIFIER_MODEL: Any | None = None
_TRANSFORM_SETTINGS: dict[str, Any] | None = None


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def claim_next_predict_image_job() -> ClaimedInferenceJob | None:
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
                ("predict_image", "pending", "running", Json({"started_at": utc_now_iso()})),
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


def save_inference_result(
    *,
    job_id: str,
    request_id: str,
    image_uri: str,
    prediction: dict[str, Any],
) -> None:
    topk_json = prediction.get("classifier_topk_json")
    topk = json.loads(topk_json) if isinstance(topk_json, str) and topk_json else []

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
                    prediction.get("classifier_pred_idx"),
                    prediction.get("classifier_pred_label"),
                    prediction.get("classifier_confidence"),
                    Json(topk),
                ),
            )
        conn.commit()


def _get_classifier_model() -> Any:
    global _CLASSIFIER_MODEL
    if _CLASSIFIER_MODEL is None:
        _CLASSIFIER_MODEL = load_classifier_model(CLASSIFIER_MODEL_URI)
    return _CLASSIFIER_MODEL


def _get_transform_settings() -> dict[str, Any]:
    global _TRANSFORM_SETTINGS
    if _TRANSFORM_SETTINGS is None:
        raw_config = load_config("conf/spark_transform.yaml")
        target_size = raw_config.get("target_size", [128, 128])
        _TRANSFORM_SETTINGS = {
            "target_width": int(target_size[0]),
            "target_height": int(target_size[1]),
            "resize_strategy": str(
                raw_config.get("resize_strategy", "keep_aspect_pad")
            ),
            "foreground_crop_enabled": bool(
                raw_config.get("foreground_crop_enabled", False)
            ),
            "foreground_mask_enabled": bool(
                raw_config.get("foreground_mask_enabled", False)
            ),
            "intensity_normalization_enabled": bool(
                raw_config.get("intensity_normalization_enabled", False)
            ),
            "foreground_threshold": int(raw_config.get("foreground_threshold", 12)),
        }
    return _TRANSFORM_SETTINGS


def download_request_image(
    *,
    request_id: str,
    bucket_name: str,
    object_name: str,
    original_filename: str,
) -> Path:
    target_dir = Path("/tmp/inference_requests") / request_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / Path(original_filename).name

    client = get_minio_client()
    client.fget_object(
        bucket_name=bucket_name,
        object_name=object_name,
        file_path=str(target_path),
    )
    return target_path


def preprocess_image_for_classifier(image_path: Path) -> np.ndarray:
    settings = _get_transform_settings()
    target_width = int(settings["target_width"])
    target_height = int(settings["target_height"])

    with Image.open(image_path) as image:
        gray = image.convert("L")
        prepared = prepare_grayscale_image(gray, settings)
        transformed = resize_image(
            image=prepared,
            target_width=target_width,
            target_height=target_height,
            strategy=str(settings["resize_strategy"]),
            resample_filter=resample_filter(),
        )
        image_array = np.asarray(transformed, dtype=np.float32) / 255.0

    return image_array.reshape(1, target_height, target_width, 1)


def run_worker() -> None:
    print("inference-worker ready", flush=True)
    with get_connection() as conn:
        recovered_count, _ = recover_orphaned_jobs(
            conn=conn,
            job_types=["predict_image"],
        )
        conn.commit()
    if recovered_count:
        print(
            (
                "inference-worker recovered "
                f"{recovered_count} orphaned predict_image job(s)"
            ),
            flush=True,
        )

    while True:
        job = claim_next_predict_image_job()

        if job is None:
            print("inference-worker idle: no predict_image job found", flush=True)
            time.sleep(POLL_INTERVAL_SECONDS)
            continue

        job_id = job["job_id"]
        payload = job["payload_json"]
        print(f"inference-worker claimed job {job_id}", flush=True)

        try:
            request_id = str(payload["request_id"])
            bucket_name = str(payload["bucket_name"])
            raw_object_path = str(payload["raw_object_path"])
            original_filename = str(payload.get("original_filename", "upload.png"))
            image_uri = str(payload["image_uri"])

            local_image_path = download_request_image(
                request_id=request_id,
                bucket_name=bucket_name,
                object_name=raw_object_path,
                original_filename=original_filename,
            )

            image_array = preprocess_image_for_classifier(local_image_path)
            prediction = predict_classifier(
                _get_classifier_model(),
                image_array,
                top_k=5,
            )

            save_inference_result(
                job_id=job_id,
                request_id=request_id,
                image_uri=image_uri,
                prediction=prediction,
            )
            mark_job_done(job_id)
            print(
                (
                    "inference-worker completed job "
                    f"{job_id} with label {prediction.get('classifier_pred_label')}"
                ),
                flush=True,
            )
        except Exception as exc:
            mark_job_failed(job_id)
            print(f"inference-worker failed job {job_id}: {exc}", flush=True)
