import os


POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "mri_orchestration_db")
POSTGRES_USER = os.getenv("POSTGRES_USER", "mri_app")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "mri_app_password")

POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "5"))
CLASSIFIER_MODEL_URI = os.getenv(
    "CLASSIFIER_MODEL_URI",
    "s3://models/classifier-models/current/best.keras",
)
