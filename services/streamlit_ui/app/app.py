import os

import requests
import streamlit as st


API_URL = os.getenv("ORCHESTRATOR_API_URL", "http://orchestrator-api:8000")


def post_job(path: str, success_message: str, error_message: str) -> None:
    try:
        response = requests.post(f"{API_URL}{path}", timeout=5)
        response.raise_for_status()

        st.success(success_message)
        st.json(response.json())
    except requests.RequestException as exc:
        st.error(error_message)
        st.code(str(exc))


def refresh_jobs() -> None:
    try:
        response = requests.get(f"{API_URL}/jobs", timeout=5)
        response.raise_for_status()

        jobs = response.json()

        st.success(f"{len(jobs)} job(s) loaded")
        st.json(jobs)
    except requests.RequestException as exc:
        st.error("Jobs refresh failed")
        st.code(str(exc))


st.set_page_config(page_title="MRI Docker Platform", layout="wide")

st.title("MRI Docker Platform")
st.caption("Minimal Streamlit UI for the Docker project")

st.subheader("System")

st.write(f"Configured API URL: `{API_URL}`")

if st.button("Check API health"):
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()

        st.success("API is reachable")
        st.json(response.json())
    except requests.RequestException as exc:
        st.error("API request failed")
        st.code(str(exc))

st.divider()

st.subheader("Pipeline Jobs")

pipeline_col1, pipeline_col2 = st.columns(2)

with pipeline_col1:
    if st.button("Create ML preprocessing job"):
        post_job(
            "/jobs/ml-preprocessing",
            "ML preprocessing job created",
            "ML preprocessing job creation failed",
        )

with pipeline_col2:
    if st.button("Create model training job"):
        post_job(
            "/jobs/model-training",
            "Model training job created",
            "Model training job creation failed",
        )

st.divider()

st.subheader("Unit Jobs")

unit_col1, unit_col2, unit_col3 = st.columns(3)

with unit_col1:
    if st.button("Create preprocess job"):
        post_job(
            "/jobs/preprocess",
            "Preprocess job created",
            "Preprocess job creation failed",
        )

    if st.button("Create split job"):
        post_job(
            "/jobs/split",
            "Split job created",
            "Split job creation failed",
        )

with unit_col2:
    if st.button("Create transform job"):
        post_job(
            "/jobs/transform",
            "Transform job created",
            "Transform job creation failed",
        )

    if st.button("Create TFRecord export job"):
        post_job(
            "/jobs/export-tfrecord-dataset",
            "TFRecord export job created",
            "TFRecord export job creation failed",
        )

with unit_col3:
    if st.button("Create train classifier job"):
        post_job(
            "/jobs/train-classifier",
            "Train classifier job created",
            "Train classifier job creation failed",
        )

    if st.button("Create test job"):
        post_job(
            "/jobs/test",
            "Test job created",
            "Test job creation failed",
        )

st.divider()

st.subheader("Job List")

if st.button("Refresh jobs"):
    refresh_jobs()

st.divider()

st.subheader("POC Status")
st.write("Streamlit is running.")
st.write("Workers consume preprocess and train_classifier jobs from PostgreSQL.")
