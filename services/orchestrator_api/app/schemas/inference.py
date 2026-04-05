from __future__ import annotations

from enum import Enum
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


class BatchInputMode(str, Enum):
    MANIFEST = "manifest"
    RAW_PREFIX = "raw_prefix"


class PredictBatchRequest(BaseModel):
    input_mode: BatchInputMode
    input: dict[str, Any]
    output: dict[str, Any] | None = None


class PredictBatchSubmission(BaseModel):
    request_id: str
    job_id: str
    status: str
    input_mode: BatchInputMode
    input_reference: str
    output_prefix_uri: str


class BatchPredictionResult(BaseModel):
    request_id: str
    input_mode: BatchInputMode
    input_reference: str
    predictions_uri: str
    summary_uri: str
    rows_total: int
    summary: dict[str, Any]
    created_at: str | None = None


class BatchPredictionStatus(BaseModel):
    request_id: str
    job_id: str | None = None
    status: str
    input_mode: BatchInputMode
    input_reference: str
    output_prefix_uri: str
    result: BatchPredictionResult | None = None
