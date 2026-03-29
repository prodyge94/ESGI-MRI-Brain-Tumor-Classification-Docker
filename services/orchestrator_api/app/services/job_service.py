from app.db.repositories import create_job, list_jobs
from app.schemas.jobs import Job, JobCreate, JobStatus, JobType


def create_test_job() -> Job:
    job = JobCreate(
        job_type=JobType.TEST,
        status=JobStatus.PENDING,
        message="Test job created successfully",
    )

    return create_job(job)


def create_ml_preprocessing_job() -> Job:
    job = JobCreate(
        job_type=JobType.ML_PREPROCESSING,
        status=JobStatus.PENDING,
        message="ML preprocessing job created successfully",
    )

    return create_job(job)


def create_model_training_job() -> Job:
    job = JobCreate(
        job_type=JobType.MODEL_TRAINING,
        status=JobStatus.PENDING,
        message="Model training job created successfully",
    )

    return create_job(job)


def create_preprocess_job() -> Job:
    job = JobCreate(
        job_type=JobType.PREPROCESS,
        status=JobStatus.PENDING,
        message="Preprocess job created successfully",
    )

    return create_job(job)


def create_transform_job() -> Job:
    job = JobCreate(
        job_type=JobType.TRANSFORM,
        status=JobStatus.PENDING,
        message="Transform job created successfully",
    )

    return create_job(job)


def create_split_job() -> Job:
    job = JobCreate(
        job_type=JobType.SPLIT,
        status=JobStatus.PENDING,
        message="Split job created successfully",
    )

    return create_job(job)


def create_export_tfrecord_dataset_job() -> Job:
    job = JobCreate(
        job_type=JobType.EXPORT_TFRECORD_DATASET,
        status=JobStatus.PENDING,
        message="TFRecord dataset export job created successfully",
    )

    return create_job(job)


def create_train_classifier_job() -> Job:
    job = JobCreate(
        job_type=JobType.TRAIN_CLASSIFIER,
        status=JobStatus.PENDING,
        message="Train classifier job created successfully",
    )

    return create_job(job)


def list_all_jobs() -> list[Job]:
    return list_jobs()
