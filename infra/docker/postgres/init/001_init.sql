CREATE TABLE IF NOT EXISTS jobs (
    id SERIAL PRIMARY KEY,
    job_type VARCHAR(100) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    payload_json JSONB,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS artifacts (
    id SERIAL PRIMARY KEY,
    job_id INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
    artifact_type VARCHAR(100) NOT NULL,
    uri VARCHAR(2048) NOT NULL,
    metadata_json JSONB,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS inference_results (
    id SERIAL PRIMARY KEY,
    job_id INTEGER REFERENCES jobs(id) ON DELETE CASCADE,
    request_id VARCHAR(255) NOT NULL UNIQUE,
    image_uri VARCHAR(2048) NOT NULL,
    predicted_label_idx INTEGER,
    predicted_label VARCHAR(255),
    confidence DOUBLE PRECISION,
    topk_json JSONB,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);


CREATE TABLE IF NOT EXISTS inference_batch_results (
    id SERIAL PRIMARY KEY,
    job_id INTEGER REFERENCES jobs(id) ON DELETE CASCADE,
    request_id VARCHAR(255) NOT NULL UNIQUE,
    input_mode VARCHAR(64) NOT NULL,
    input_reference VARCHAR(2048) NOT NULL,
    predictions_uri VARCHAR(2048) NOT NULL,
    summary_uri VARCHAR(2048) NOT NULL,
    rows_total INTEGER NOT NULL,
    summary_json JSONB,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
