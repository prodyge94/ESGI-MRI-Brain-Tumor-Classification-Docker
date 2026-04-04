from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class PredictImageSubmission(BaseModel):
    request_id: str
    job_id: str
    status: str
    image_uri: str


class PredictionResult(BaseModel):
    request_id: str
    image_uri: str
    predicted_label_idx: int | None = None
    predicted_label: str | None = None
    confidence: float | None = None
    topk: list[dict[str, Any]]
    created_at: str | None = None


class PredictionStatus(BaseModel):
    request_id: str
    job_id: str | None = None
    status: str
    image_uri: str | None = None
    result: PredictionResult | None = None
