from fastapi import APIRouter, File, UploadFile

from app.schemas.inference import (
    BatchPredictionStatus,
    PredictBatchRequest,
    PredictBatchSubmission,
    PredictImageSubmission,
    PredictionStatus,
)
from app.services.inference_service import (
    get_batch_prediction_status,
    get_prediction_status,
    submit_predict_batch,
    submit_predict_image,
)


router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/predict-image", response_model=PredictImageSubmission)
async def submit_predict_image_route(
    file: UploadFile = File(...),
) -> PredictImageSubmission:
    return await submit_predict_image(file)


@router.post("/predict-batch", response_model=PredictBatchSubmission)
def submit_predict_batch_route(
    request: PredictBatchRequest,
) -> PredictBatchSubmission:
    return submit_predict_batch(request)


@router.get("/batch/{request_id}", response_model=BatchPredictionStatus)
def get_batch_prediction_status_route(request_id: str) -> BatchPredictionStatus:
    return get_batch_prediction_status(request_id)


@router.get("/{request_id}", response_model=PredictionStatus)
def get_prediction_status_route(request_id: str) -> PredictionStatus:
    return get_prediction_status(request_id)
