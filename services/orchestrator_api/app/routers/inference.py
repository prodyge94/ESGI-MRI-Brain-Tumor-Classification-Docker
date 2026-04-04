from fastapi import APIRouter, File, UploadFile

from app.schemas.inference import PredictImageSubmission, PredictionStatus
from app.services.inference_service import get_prediction_status, submit_predict_image


router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/predict-image", response_model=PredictImageSubmission)
async def submit_predict_image_route(
    file: UploadFile = File(...),
) -> PredictImageSubmission:
    return await submit_predict_image(file)


@router.get("/{request_id}", response_model=PredictionStatus)
def get_prediction_status_route(request_id: str) -> PredictionStatus:
    return get_prediction_status(request_id)
