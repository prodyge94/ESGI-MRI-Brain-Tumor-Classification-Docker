import json 
import os 
import shutil
from pathlib import Path 
from typing import Any 

from minio import Minio 
from minio.deleteobjects import DeleteObject


def _resolve_endpoint_and_secure() -> tuple[str, bool]:
    endpoint = os.getenv("MINIO_ENDPOINT", "").strip()

    if not endpoint:
        raise ValueError("MINIO_ENDPOINT is not configured")
    
    if endpoint.startswith("http://"):
        return endpoint.removeprefix("http://"), False 
    if endpoint.startswith("https://"):
        return endpoint.removeprefix("https://"), True 
    
    secure = str(os.getenv("MINIO_SECURE", "false")).strip().lower() == "true"
    return endpoint, secure


def get_minio_client() -> Minio:
    endpoint, secure = _resolve_endpoint_and_secure()
    access_key = os.getenv("MINIO_ACCESS_KEY", "").strip()
    secret_key = os.getenv("MINIO_SECRET_KEY", "").strip()

    if not access_key or not secret_key:
        raise ValueError("MINIO_ACCESS_KEY or MINIO_SECRET_KEY is not configured")

    return Minio(
        endpoint,
        access_key=access_key,
        secret_key=secret_key,
        secure=secure,
    )


def ensure_bucket(bucket_name: str) -> None:
    client = get_minio_client()
    if not client.bucket_exists(bucket_name):
        client.make_bucket(bucket_name)


def _normalize_prefix(prefix: str) -> str:
    return prefix.strip("/")


def delete_objects_under_prefix(bucket_name: str, prefix: str) -> int:
    client = get_minio_client()
    normalized_prefix = _normalize_prefix(prefix)

    objects = list(
        client.list_objects(
            bucket_name=bucket_name,
            prefix=f"{normalized_prefix}/",
            recursive=True
        )
    )

    if not objects:
        return 0 
    
    errors = list(
        client.remove_objects(
            bucket_name=bucket_name,
            delete_object_list=[DeleteObject(str(obj.object_name)) for obj in objects]
        )
    )

    if errors:
        first_error = errors[0]
        raise RuntimeError(
            f"Failed to delete objects under MinIO prefix '{normalized_prefix}' : {first_error}"
        )
    
    return len(objects)


def upload_file(
    local_path: str | Path,
    bucket_name: str,
    object_name: str,
) -> str:
    client = get_minio_client()
    ensure_bucket(bucket_name)

    path = Path(local_path)
    if not path.exists():
        raise FileNotFoundError(f"Local path not found: {path}")

    if path.is_dir():
        raise ValueError(f"Expected a file but got a directory: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    
    normalized_object_name = object_name.strip("/")
    client.fput_object(
        bucket_name=bucket_name,
        object_name=normalized_object_name,
        file_path=str(path)
    )
    return normalized_object_name


def upload_directory(
    local_dir: str | Path,
    bucket_name: str,
    object_prefix: str,
) -> list[str]:
    client = get_minio_client()
    ensure_bucket(bucket_name)

    root = Path(local_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {root}")
    
    normalized_prefix = _normalize_prefix(object_prefix)
    uploaded: list[str] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue 

        relative_path = path.relative_to(root).as_posix()
        object_name = f"{normalized_prefix}/{relative_path}"
        client.fput_object(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=str(path)
        )
        uploaded.append(object_name)

    return uploaded
    

def upload_json_bytes(
    payload: dict[str, Any],
    bucket_name: str,
    object_name: str,
) -> str:
    client = get_minio_client()
    ensure_bucket(bucket_name)

    body = json.dumps(payload, indent=2).encode("utf-8")
    normalized_object_name = object_name.strip("/")

    from io import BytesIO

    client.put_object(
        bucket_name,
        normalized_object_name,
        data=BytesIO(body),
        length=len(body),
        content_type="application/json",
    )
    return normalized_object_name


def _reset_local_directory(local_dir: Path) -> None:
    if local_dir.is_symlink() or local_dir.is_file():
        local_dir.unlink()
    elif local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)


def download_directory(
    bucket_name: str,
    object_prefix: str,
    local_dir: str | Path,
) -> list[str]:
    client = get_minio_client()
    normalized_prefix = _normalize_prefix(object_prefix)

    objects = list(
        client.list_objects(
            bucket_name=bucket_name,
            prefix=f"{normalized_prefix}/",
            recursive=True,
        )
    )
    if not objects:
        raise FileNotFoundError(
            f"No MinIO objects found under prefix '{normalized_prefix}' in bucket '{bucket_name}'"
        )

    root = Path(local_dir)
    _reset_local_directory(root)

    downloaded_files: list[str] = []

    for obj in objects:
        object_name = str(obj.object_name)
        relative_path = object_name.removeprefix(f"{normalized_prefix}/")
        target_path = root / relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        client.fget_object(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=str(target_path),
        )
        downloaded_files.append(str(target_path))

    return downloaded_files


def build_s3_uri(bucket_name: str, object_name: str) -> str:
    return f"s3://{bucket_name}/{object_name.strip('/')}"