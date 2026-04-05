from enum import Enum

from pydantic import BaseModel


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class JobType(str, Enum):
    TEST = "test"
    ML_PREPROCESSING = "ml_preprocessing"
    MODEL_TRAINING = "model_training"
    PREPROCESS = "preprocess"
    TRANSFORM = "transform"
    SPLIT = "split"
    EXPORT_TRAINING_DATASET = "export_training_dataset"
    TRAIN_CLASSIFIER = "train_classifier"
    PREDICT_IMAGE = "predict_image"
    PREDICT_BATCH = "predict_batch"



class JobCreate(BaseModel):
    job_type: str
    status: JobStatus
    message: str
    pipeline_job_id: str | None = None
    payload_json: dict | None = None


class Job(BaseModel):
    job_id: str
    job_type: str
    status: JobStatus
    message: str
    pipeline_job_id: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class PipelineJobSubmission(BaseModel):
    pipeline_job: Job
    queued_jobs: list[Job]
