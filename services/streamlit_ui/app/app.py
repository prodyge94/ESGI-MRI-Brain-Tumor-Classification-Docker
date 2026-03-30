import os
from collections import Counter

import requests
import streamlit as st


API_URL = os.getenv("ORCHESTRATOR_API_URL", "http://orchestrator-api:8000")

PIPELINE_JOB_TYPES = ["ml_preprocessing", "model_training"]
UNIT_JOB_TYPES = [
    "preprocess",
    "transform",
    "split",
    "export_training_dataset",
    "train_classifier",
    "test",
]


def post_job(path: str, success_message: str, error_message: str) -> None:
    try:
        response = requests.post(f"{API_URL}{path}", timeout=5)
        response.raise_for_status()

        st.success(success_message)
        st.json(response.json())
        load_jobs_into_state(show_feedback=False)
    except requests.RequestException as exc:
        st.error(error_message)
        st.code(str(exc))


def fetch_jobs() -> list[dict]:
    response = requests.get(f"{API_URL}/jobs", timeout=5)
    response.raise_for_status()
    return response.json()


def load_jobs_into_state(*, show_feedback: bool = True) -> None:
    try:
        jobs = fetch_jobs()
        st.session_state["jobs"] = jobs
        if show_feedback:
            st.success(f"{len(jobs)} job(s) loaded")
    except requests.RequestException as exc:
        st.error("Jobs refresh failed")
        st.code(str(exc))


def jobs_by_types(jobs: list[dict], allowed_types: list[str]) -> list[dict]:
    return [job for job in jobs if job["job_type"] in allowed_types]


def format_jobs_for_table(jobs: list[dict]) -> list[dict]:
    return [
        {
            "Job ID": job["job_id"],
            "Type": job["job_type"],
            "Status": job["status"],
            "Message": job["message"],
        }
        for job in jobs
    ]


def render_job_table(title: str, jobs: list[dict], empty_message: str) -> None:
    st.markdown(f"**{title}**")
    if not jobs:
        st.info(empty_message)
        return

    st.dataframe(
        format_jobs_for_table(jobs),
        use_container_width=True,
        hide_index=True,
    )


st.set_page_config(page_title="MRI Docker Platform", layout="wide")

if "jobs" not in st.session_state:
    st.session_state["jobs"] = []
    load_jobs_into_state(show_feedback=False)

st.title("MRI Docker Platform")
st.caption("Streamlit control panel for the Docker orchestration POC")

st.subheader("System")
st.write(f"Configured API URL: `{API_URL}`")

system_col1, system_col2 = st.columns([1, 1])

with system_col1:
    if st.button("Check API health", use_container_width=True):
        try:
            response = requests.get(f"{API_URL}/health", timeout=5)
            response.raise_for_status()

            st.success("API is reachable")
            st.json(response.json())
        except requests.RequestException as exc:
            st.error("API request failed")
            st.code(str(exc))

with system_col2:
    if st.button("Refresh job monitor", use_container_width=True):
        load_jobs_into_state()

st.divider()

st.subheader("Pipeline Jobs")
st.caption("Higher-level entrypoints for orchestration scenarios.")

pipeline_col1, pipeline_col2 = st.columns(2)

with pipeline_col1:
    if st.button("Run ML preprocessing pipeline", use_container_width=True):
        post_job(
            "/jobs/ml-preprocessing",
            "ML preprocessing pipeline job created",
            "ML preprocessing pipeline job creation failed",
        )

with pipeline_col2:
    if st.button("Run model training pipeline", use_container_width=True):
        post_job(
            "/jobs/model-training",
            "Model training pipeline job created",
            "Model training pipeline job creation failed",
        )

st.divider()

st.subheader("Unit Jobs")
st.caption("Low-level jobs for debugging, isolated runs, and technical demonstrations.")

unit_col1, unit_col2, unit_col3 = st.columns(3)

with unit_col1:
    if st.button("Run preprocess", use_container_width=True):
        post_job(
            "/jobs/preprocess",
            "Preprocess job created",
            "Preprocess job creation failed",
        )

    if st.button("Run split", use_container_width=True):
        post_job(
            "/jobs/split",
            "Split job created",
            "Split job creation failed",
        )

with unit_col2:
    if st.button("Run transform", use_container_width=True):
        post_job(
            "/jobs/transform",
            "Transform job created",
            "Transform job creation failed",
        )

    if st.button("Run training dataset export", use_container_width=True):
        post_job(
            "/jobs/export-training-dataset",
            "Training dataset export job created",
            "Training dataset export job creation failed",
        )

with unit_col3:
    if st.button("Run train classifier", use_container_width=True):
        post_job(
            "/jobs/train-classifier",
            "Train classifier job created",
            "Train classifier job creation failed",
        )

    if st.button("Run test job", use_container_width=True):
        post_job(
            "/jobs/test",
            "Test job created",
            "Test job creation failed",
        )

st.divider()

st.subheader("Job Monitor")

jobs = st.session_state.get("jobs", [])
status_counts = Counter(job["status"] for job in jobs)

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
metric_col1.metric("Total jobs", len(jobs))
metric_col2.metric("Pending", status_counts.get("pending", 0))
metric_col3.metric("Running", status_counts.get("running", 0))
metric_col4.metric("Done", status_counts.get("done", 0))

monitor_col1, monitor_col2 = st.columns(2)

with monitor_col1:
    render_job_table(
        "Pipeline Job History",
        jobs_by_types(jobs, PIPELINE_JOB_TYPES),
        "No pipeline jobs have been created yet.",
    )

with monitor_col2:
    render_job_table(
        "Unit Job History",
        jobs_by_types(jobs, UNIT_JOB_TYPES),
        "No unit jobs have been created yet.",
    )

st.markdown("**Latest activity**")
if jobs:
    latest_jobs = sorted(jobs, key=lambda job: int(job["job_id"]), reverse=True)[:10]
    st.dataframe(
        format_jobs_for_table(latest_jobs),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No jobs available yet.")

st.divider()

st.subheader("POC Status")
st.write("Real preprocessing and training jobs can be launched from this interface.")
st.write("The current demo flow uses PostgreSQL-backed jobs and Docker workers.")
