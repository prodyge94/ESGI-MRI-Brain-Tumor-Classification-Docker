from __future__ import annotations

from datetime import datetime, UTC
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status

from app.db.repositories import (
    create_job,
    get_inference_batch_result,
    get_inference_result,
    get_predict_batch_job,
    get_predict_image_job,
)
from app.schemas.inference import (
    BatchInputMode,
    BatchPredictionResult,
    BatchPredictionStatus,
    PredictBatchRequest,
    PredictBatchSubmission,
    PredictImageSubmission,
    PredictionResult,
    PredictionStatus,
)
from app.schemas.jobs import JobCreate, JobStatus, JobType
from app.services.storage_service import upload_inference_image


def _build_request_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"predict_{timestamp}_{uuid4().hex[:8]}"


def _build_batch_request_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"batch_{timestamp}_{uuid4().hex[:8]}"


def _build_s3_uri(bucket_name: str, object_name: str) -> str:
    return f"s3://{bucket_name}/{object_name.strip('/')}"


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


def submit_predict_batch(request: PredictBatchRequest) -> PredictBatchSubmission:
    request_id = _build_batch_request_id()
    output_bucket_name = str((request.output or {}).get("bucket_name", "datasets"))
    output_prefix = str(
        (request.output or {}).get(
            "prefix",
            f"inference-batches/{request_id}",
        )
    ).strip("/")

    if request.input_mode == BatchInputMode.MANIFEST:
        manifest_uri = str(request.input.get("manifest_uri", "")).strip()
        if not manifest_uri:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="`input.manifest_uri` is required for input_mode `manifest`.",
            )
        input_reference = manifest_uri
    elif request.input_mode == BatchInputMode.RAW_PREFIX:
        bucket_name = str(request.input.get("bucket_name", "")).strip()
        prefix = str(request.input.get("prefix", "")).strip().strip("/")
        if not bucket_name or not prefix:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="`input.bucket_name` and `input.prefix` are required for input_mode `raw_prefix`.",
            )
        input_reference = _build_s3_uri(bucket_name, prefix)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported input mode.",
        )

    job = create_job(
        JobCreate(
            job_type=JobType.PREDICT_BATCH,
            status=JobStatus.PENDING,
            message="Predict batch job created successfully",
            payload_json={
                "request_id": request_id,
                "input_mode": request.input_mode.value,
                "input": request.input,
                "output": {
                    "bucket_name": output_bucket_name,
                    "prefix": output_prefix,
                },
                "input_reference": input_reference,
                "output_prefix_uri": _build_s3_uri(output_bucket_name, output_prefix),
            },
        )
    )

    return PredictBatchSubmission(
        request_id=request_id,
        job_id=job.job_id,
        status=job.status,
        input_mode=request.input_mode,
        input_reference=input_reference,
        output_prefix_uri=_build_s3_uri(output_bucket_name, output_prefix),
    )


def get_batch_prediction_status(request_id: str) -> BatchPredictionStatus:
    job = get_predict_batch_job(request_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch prediction request not found.",
        )

    payload = job["payload_json"]
    result_row = get_inference_batch_result(request_id)
    result = BatchPredictionResult(**result_row) if result_row is not None else None

    return BatchPredictionStatus(
        request_id=request_id,
        job_id=job["job_id"],
        status=job["status"],
        input_mode=BatchInputMode(str(payload.get("input_mode", "manifest"))),
        input_reference=str(payload.get("input_reference", "")),
        output_prefix_uri=str(payload.get("output_prefix_uri", "")),
        result=result,
    )
