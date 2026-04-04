from pathlib import Path
import os

from train import load_settings, run_training
from storage.minio_utils import (
    build_s3_uri,
    delete_objects_under_prefix,
    download_directory,
    upload_directory,
)


def _publish_model_artifacts_to_minio(model_output_dir: str) -> dict:
    bucket_name = os.getenv("MINIO_BUCKET_MODELS", "models")

    model_dir_path = Path(model_output_dir)
    model_dir_name = model_dir_path.name 
    export_prefix = f"classifier-models/exports/{model_dir_name}"
    current_prefix = "classifier-models/current"

    uploaded_export_objects = upload_directory(
        local_dir=model_dir_path,
        bucket_name=bucket_name,
        object_prefix=export_prefix,
    )

    delete_objects_under_prefix(bucket_name=bucket_name, prefix=current_prefix)
    uploaded_current_objects = upload_directory(
        local_dir=model_dir_path,
        bucket_name=bucket_name,
        object_prefix=current_prefix
    )

    return {
        "bucket_name": bucket_name,
        "export_prefix": export_prefix,
        "current_prefix": current_prefix,
        "export_uri": build_s3_uri(bucket_name=bucket_name, object_name=export_prefix),
        "current_uri": build_s3_uri(bucket_name=bucket_name, object_name=current_prefix),
        "uploaded_export_objects": len(uploaded_export_objects),
        "uploaded_current_objects": len(uploaded_current_objects),
    }


def _load_training_dataset_from_minio() -> dict:
    bucket_name = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
    current_prefix = "training-datasets/current"
    local_cache_dir = Path("/tmp/training_dataset_current")

    downloaded_files = download_directory(
        bucket_name=bucket_name,
        object_prefix=current_prefix,
        local_dir=local_cache_dir,
    )

    return {
        "bucket_name": bucket_name,
        "current_prefix": current_prefix,
        "current_uri": build_s3_uri(bucket_name, current_prefix),
        "local_cache_dir": str(local_cache_dir),
        "downloaded_files": len(downloaded_files),
    }



def run_train_classifier_job() -> dict:
    settings = load_settings("conf/train.demo.yaml")

    dataset_minio = _load_training_dataset_from_minio()
    settings["input_dataset_path"] = dataset_minio["local_cache_dir"]
    logical_model_name = Path(settings["model_output_dir"]).name
    settings["model_output_dir"] = str(Path("/tmp/model_training") / logical_model_name)

    result = run_training(settings)
    result["dataset_minio"] = dataset_minio
    
    minio_result = None
    try:
        minio_result = _publish_model_artifacts_to_minio(settings["model_output_dir"])
    except Exception as exc:
        print(f"[training_runner] MinIO publish skipped: {exc}")

    result["minio"] = minio_result
    return result
