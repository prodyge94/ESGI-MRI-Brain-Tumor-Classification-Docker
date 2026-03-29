#!/bin/sh 

set -e 

mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"

mc mb local/datasets || true 
mc mb local/models   || true

mc anonymous set private local/datasets
mc anonymous set private local/models