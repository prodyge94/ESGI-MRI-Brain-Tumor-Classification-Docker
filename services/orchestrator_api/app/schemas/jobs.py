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



class JobCreate(BaseModel):
    job_type: str
    status: JobStatus
    message: str


class Job(BaseModel):
    job_id: str
    job_type: str
    status: JobStatus
    message: str
