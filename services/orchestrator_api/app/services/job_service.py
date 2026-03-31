from app.db.repositories import create_job, list_jobs
from app.schemas.jobs import (
    Job,
    JobCreate,
    JobStatus,
    JobType,
    PipelineJobSubmission,
)


def _create_pending_job(job_type: JobType, message: str) -> Job:
    job = JobCreate(
        job_type=job_type,
        status=JobStatus.PENDING,
        message=message,
    )
    return create_job(job)


def _create_pipeline_child_job(
    job_type: JobType,
    message: str,
    pipeline_job_id: str,
) -> Job:
    job = JobCreate(
        job_type=job_type,
        status=JobStatus.PENDING,
        message=message,
        pipeline_job_id=pipeline_job_id,
    )
    return create_job(job)


def create_test_job() -> Job:
    return _create_pending_job(JobType.TEST, "Test job created successfully")


def create_ml_preprocessing_job() -> Job:
    return _create_pending_job(
        JobType.ML_PREPROCESSING,
        "ML preprocessing job created successfully",
    )


def create_model_training_job() -> Job:
    return _create_pending_job(
        JobType.MODEL_TRAINING,
        "Model training job created successfully",
    )


def create_preprocess_job() -> Job:
    return _create_pending_job(JobType.PREPROCESS, "Preprocess job created successfully")


def create_transform_job() -> Job:
    return _create_pending_job(JobType.TRANSFORM, "Transform job created successfully")


def create_split_job() -> Job:
    return _create_pending_job(JobType.SPLIT, "Split job created successfully")


def create_export_training_dataset_job() -> Job:
    return _create_pending_job(
        JobType.EXPORT_TRAINING_DATASET,
        "Training dataset export job created successfully",
    )


def create_train_classifier_job() -> Job:
    return _create_pending_job(
        JobType.TRAIN_CLASSIFIER,
        "Train classifier job created successfully",
    )


def submit_ml_preprocessing_pipeline() -> PipelineJobSubmission:
    pipeline_job = _create_pending_job(
        JobType.ML_PREPROCESSING,
        "ML preprocessing pipeline job created successfully",
    )
    queued_jobs = [
        _create_pipeline_child_job(
            JobType.PREPROCESS,
            "Preprocess job created successfully",
            pipeline_job.job_id,
        ),
        _create_pipeline_child_job(
            JobType.TRANSFORM,
            "Transform job created successfully",
            pipeline_job.job_id,
        ),
        _create_pipeline_child_job(
            JobType.SPLIT,
            "Split job created successfully",
            pipeline_job.job_id,
        ),
        _create_pipeline_child_job(
            JobType.EXPORT_TRAINING_DATASET,
            "Training dataset export job created successfully",
            pipeline_job.job_id,
        ),
    ]
    return PipelineJobSubmission(pipeline_job=pipeline_job, queued_jobs=queued_jobs)


def submit_model_training_pipeline() -> PipelineJobSubmission:
    pipeline_job = _create_pending_job(
        JobType.MODEL_TRAINING,
        "Model training pipeline job created successfully",
    )
    queued_jobs = [
        _create_pipeline_child_job(
            JobType.TRAIN_CLASSIFIER,
            "Train classifier job created successfully",
            pipeline_job.job_id,
        )
    ]
    return PipelineJobSubmission(pipeline_job=pipeline_job, queued_jobs=queued_jobs)


def list_all_jobs() -> list[Job]:
    return list_jobs()
