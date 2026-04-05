#!/bin/sh

set -e

until mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"
do
  echo "Waiting for MinIO to be ready..."
  sleep 2
done

RAW_OBJECTS="$(mc ls --recursive local/datasets/raw 2>/dev/null || true)"
if [ -n "$RAW_OBJECTS" ]; then
  echo "MinIO raw dataset already present, skipping seed."
  exit 0
fi

echo "Uploading demo raw dataset to MinIO..."
# mc cp --recursive /seed-data/raw/ local/datasets/raw
mc mirror /seed-data/raw local/datasets/raw

echo "Raw dataset successfully seeded into MinIO."
