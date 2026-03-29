import os

import psycopg


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "mri_orchestration_db"),
        user=os.getenv("POSTGRES_USER", "mri_app"),
        password=os.getenv("POSTGRES_PASSWORD", "mri_app_password"),
    )
