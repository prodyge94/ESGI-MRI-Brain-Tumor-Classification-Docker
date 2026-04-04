from __future__ import annotations

from datetime import datetime, UTC
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status

from app.db.repositories import (
    create_job,
    get_inference_result,
    get_predict_image_job,
)
from app.schemas.inference import PredictImageSubmission, PredictionResult, PredictionStatus
from app.schemas.jobs import JobCreate, JobStatus, JobType
from app.services.storage_service import upload_inference_image


def _build_request_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"predict_{timestamp}_{uuid4().hex[:8]}"


async def submit_predict_image(file: UploadFile) -> PredictImageSubmission:
    filename = file.filename or "upload.png"
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    request_id = _build_request_id()
    upload_result = upload_inference_image(
        request_id=request_id,
        filename=filename,
        content=content,
        content_type=file.content_type,
    )

    job = create_job(
        JobCreate(
            job_type=JobType.PREDICT_IMAGE,
            status=JobStatus.PENDING,
            message="Predict image job created successfully",
            payload_json={
                "request_id": request_id,
                "bucket_name": upload_result["bucket_name"],
                "raw_object_path": upload_result["object_name"],
                "original_filename": filename,
                "image_uri": upload_result["image_uri"],
            },
        )
    )

    return PredictImageSubmission(
        request_id=request_id,
        job_id=job.job_id,
        status=job.status,
        image_uri=upload_result["image_uri"],
    )


def get_prediction_status(request_id: str) -> PredictionStatus:
    job = get_predict_image_job(request_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction request not found.",
        )

    result_row = get_inference_result(request_id)
    result = PredictionResult(**result_row) if result_row is not None else None
    return PredictionStatus(
        request_id=request_id,
        job_id=job["job_id"],
        status=job["status"],
        image_uri=job["payload_json"].get("image_uri"),
        result=result,
    )
