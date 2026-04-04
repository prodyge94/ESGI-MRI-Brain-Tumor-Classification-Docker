from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tensorflow as tf

from storage.minio_utils import get_minio_client


_MODEL_CACHE_ROOT = Path("/tmp/inference_model_cache")


def _is_s3_uri(path: str) -> bool:
    return str(path).startswith("s3://")


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    normalized = str(uri).strip()
    if not normalized.startswith("s3://"):
        raise ValueError(f"Unsupported S3 URI: {uri}")

    remainder = normalized.removeprefix("s3://")
    bucket_name, _, object_name = remainder.partition("/")
    if not bucket_name or not object_name:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return bucket_name, object_name


def _download_s3_file_to_cache(uri: str) -> Path:
    bucket_name, object_name = _parse_s3_uri(uri)
    target_path = _MODEL_CACHE_ROOT / bucket_name / object_name
    target_path.parent.mkdir(parents=True, exist_ok=True)

    client = get_minio_client()
    client.fget_object(
        bucket_name=bucket_name,
        object_name=object_name,
        file_path=str(target_path),
    )
    return target_path


def _resolve_runtime_path(path: str) -> str:
    if _is_s3_uri(path):
        return str(_download_s3_file_to_cache(path))

    local_path = Path(path)
    if local_path.exists():
        return str(local_path)

    raise FileNotFoundError(f"Model artifact path not found: {path}")


def resolve_model_paths(settings: dict[str, Any]) -> dict[str, str | None]:
    models = settings.get("models", {})
    return {
        "classifier_model_path": models.get("classifier_model_path"),
        "autoencoder_model_path": models.get("autoencoder_model_path"),
        "autoencoder_threshold_path": models.get("autoencoder_threshold_path"),
    }


def load_classifier_model(model_path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(_resolve_runtime_path(model_path))


def load_autoencoder_model(model_path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(_resolve_runtime_path(model_path))


def load_autoencoder_threshold(threshold_path: str) -> dict[str, Any]:
    resolved_path = _resolve_runtime_path(threshold_path)
    return json.loads(Path(resolved_path).read_text(encoding="utf-8"))
