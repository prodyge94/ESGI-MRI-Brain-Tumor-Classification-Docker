#!/bin/sh 

set -e 

until mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"
do
  echo "Waiting for MinIO to be ready..."
  sleep 2
done

mc mb local/datasets || true 
mc mb local/models   || true

mc anonymous set private local/datasets
mc anonymous set private local/models