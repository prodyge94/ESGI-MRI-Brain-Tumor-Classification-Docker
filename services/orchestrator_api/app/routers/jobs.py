from fastapi import APIRouter

from app.db.connection import get_connection
from app.schemas.jobs import Job, PipelineJobSubmission
from app.services.job_service import (
    create_export_training_dataset_job,
    create_preprocess_job,
    create_split_job,
    create_test_job,
    create_train_classifier_job,
    create_transform_job,
    list_all_jobs,
    submit_ml_preprocessing_pipeline,
    submit_model_training_pipeline,
)


router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("/test", response_model=Job)
def create_test_job_route() -> Job:
    return create_test_job()


@router.post("/ml-preprocessing", response_model=PipelineJobSubmission)
def create_ml_preprocessing_job_route() -> PipelineJobSubmission:
    return submit_ml_preprocessing_pipeline()


@router.post("/model-training", response_model=PipelineJobSubmission)
def create_model_training_job_route() -> PipelineJobSubmission:
    return submit_model_training_pipeline()


@router.post("/preprocess", response_model=Job)
def create_preprocess_job_route() -> Job:
    return create_preprocess_job()


@router.post("/transform", response_model=Job)
def create_transform_job_route() -> Job:
    return create_transform_job()


@router.post("/split", response_model=Job)
def create_split_job_route() -> Job:
    return create_split_job()


@router.post("/export-training-dataset", response_model=Job)
def create_export_training_dataset_job_route() -> Job:
    return create_export_training_dataset_job()


@router.post("/train-classifier", response_model=Job)
def create_train_classifier_job_route() -> Job:
    return create_train_classifier_job()


@router.get("", response_model=list[Job])
def list_jobs_route() -> list[Job]:
    return list_all_jobs()


@router.get("/db-check")
def db_check() -> dict[str, str]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 'ok'")
            result = cur.fetchone()

    if result is None:
        raise RuntimeError("Database check query returned no result")

    return {"database": str(result[0])}
