import os


POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "mri_orchestration_db")
POSTGRES_USER = os.getenv("POSTGRES_USER", "mri_app")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "mri_app_password")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").strip().lower() == "true"
MINIO_BUCKET_DATASETS = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
