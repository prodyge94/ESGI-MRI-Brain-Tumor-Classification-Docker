import os
import time
from collections import Counter

import pandas as pd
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

STATUS_ORDER = {
    "running": 0,
    "pending": 1,
    "failed": 2,
    "done": 3,
}

STATUS_LABELS = {
    "running": "Running",
    "pending": "Pending",
    "failed": "Failed",
    "done": "Done",
}

STATUS_COLORS = {
    "running": "#bbdefb",
    "pending": "#ffe082",
    "failed": "#ef9a9a",
    "done": "#a5d6a7",
}


def post_job(path: str, success_message: str, error_message: str) -> None:
    try:
        response = requests.post(f"{API_URL}{path}", timeout=5)
        response.raise_for_status()

        st.session_state["job_history_page"] = 1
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


def build_pipeline_children_count(jobs: list[dict]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for job in jobs:
        pipeline_job_id = job.get("pipeline_job_id")
        if pipeline_job_id:
            counts[str(pipeline_job_id)] += 1
    return dict(counts)


def sort_jobs(jobs: list[dict]) -> list[dict]:
    return sorted(
        jobs,
        key=lambda job: (
            STATUS_ORDER.get(job["status"], 99),
            -int(job["job_id"]),
        ),
    )


def format_jobs_for_dataframe(
    jobs: list[dict],
    *,
    pipeline_children_count: dict[str, int],
    include_pipeline_context: bool,
) -> pd.DataFrame:
    rows: list[dict] = []

    for job in sort_jobs(jobs):
        row = {
            "Job ID": job["job_id"],
            "Type": job["job_type"],
            "Status": STATUS_LABELS.get(job["status"], str(job["status"]).title()),
            "Message": job["message"],
            "_status_key": job["status"],
        }

        if job["job_type"] in PIPELINE_JOB_TYPES:
            row["Queued Unit Jobs"] = pipeline_children_count.get(job["job_id"], 0)

        if include_pipeline_context:
            row["Pipeline Job ID"] = job.get("pipeline_job_id") or "-"

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def style_jobs_dataframe(dataframe: pd.DataFrame):
    def style_status_column(column: pd.Series) -> list[str]:
        if column.name != "Status":
            return [""] * len(column)

        status_key_series = dataframe["_status_key"]
        return [
            (
                f"background-color: {STATUS_COLORS.get(status_key, '#ffffff')}; "
                "font-weight: 600;"
            )
            for status_key in status_key_series
        ]

    visible_dataframe = dataframe.drop(columns=["_status_key"], errors="ignore")
    return visible_dataframe.style.apply(style_status_column, axis=0)


def render_job_table(
    title: str,
    jobs: list[dict],
    empty_message: str,
    *,
    pipeline_children_count: dict[str, int],
    include_pipeline_context: bool = False,
) -> None:
    st.markdown(f"**{title}**")
    if not jobs:
        st.info(empty_message)
        return

    dataframe = format_jobs_for_dataframe(
        jobs,
        pipeline_children_count=pipeline_children_count,
        include_pipeline_context=include_pipeline_context,
    )
    st.dataframe(
        style_jobs_dataframe(dataframe),
        width="stretch",
        hide_index=True,
    )


def paginate_jobs(
    jobs: list[dict],
    page: int,
    page_size: int,
) -> tuple[list[dict], int, int]:
    if page_size <= 0:
        return jobs, 1, 1

    total_pages = max(1, (len(jobs) + page_size - 1) // page_size)
    safe_page = min(max(1, page), total_pages)
    start_index = (safe_page - 1) * page_size
    end_index = start_index + page_size
    return jobs[start_index:end_index], safe_page, total_pages


st.set_page_config(page_title="MRI Docker Platform", layout="wide")

if "jobs" not in st.session_state:
    st.session_state["jobs"] = []
    load_jobs_into_state(show_feedback=False)

if "job_history_page" not in st.session_state:
    st.session_state["job_history_page"] = 1

st.title("MRI Docker Platform")
st.caption("Streamlit control panel for the Docker orchestration POC")

st.subheader("System")
st.write(f"Configured API URL: `{API_URL}`")

system_col1, system_col2 = st.columns([1, 1])

with system_col1:
    if st.button("Check API health", width="stretch"):
        try:
            response = requests.get(f"{API_URL}/health", timeout=5)
            response.raise_for_status()

            st.success("API is reachable")
            st.json(response.json())
        except requests.RequestException as exc:
            st.error("API request failed")
            st.code(str(exc))

with system_col2:
    if st.button("Refresh job monitor", width="stretch"):
        load_jobs_into_state()

st.divider()

st.subheader("Pipeline Jobs")
st.caption("Higher-level entrypoints for orchestration scenarios.")

pipeline_col1, pipeline_col2 = st.columns(2)

with pipeline_col1:
    if st.button("Run ML preprocessing pipeline", width="stretch"):
        post_job(
            "/jobs/ml-preprocessing",
            "ML preprocessing pipeline job created",
            "ML preprocessing pipeline job creation failed",
        )

with pipeline_col2:
    if st.button("Run model training pipeline", width="stretch"):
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
    if st.button("Run preprocess", width="stretch"):
        post_job(
            "/jobs/preprocess",
            "Preprocess job created",
            "Preprocess job creation failed",
        )

    if st.button("Run split", width="stretch"):
        post_job(
            "/jobs/split",
            "Split job created",
            "Split job creation failed",
        )

with unit_col2:
    if st.button("Run transform", width="stretch"):
        post_job(
            "/jobs/transform",
            "Transform job created",
            "Transform job creation failed",
        )

    if st.button("Run training dataset export", width="stretch"):
        post_job(
            "/jobs/export-training-dataset",
            "Training dataset export job created",
            "Training dataset export job creation failed",
        )

with unit_col3:
    if st.button("Run train classifier", width="stretch"):
        post_job(
            "/jobs/train-classifier",
            "Train classifier job created",
            "Train classifier job creation failed",
        )

    if st.button("Run test job", width="stretch"):
        post_job(
            "/jobs/test",
            "Test job created",
            "Test job creation failed",
        )

st.divider()

st.subheader("Job Monitor")

monitor_controls_col1, monitor_controls_col2 = st.columns([1, 1])

with monitor_controls_col1:
    auto_refresh_enabled = st.checkbox(
        "Auto-refresh job monitor",
        value=True,
    )

with monitor_controls_col2:
    st.caption("Refresh interval: 3 seconds")

if auto_refresh_enabled:
    load_jobs_into_state(show_feedback=False)

jobs = st.session_state.get("jobs", [])
pipeline_children_count = build_pipeline_children_count(jobs)
status_counts = Counter(job["status"] for job in jobs)

metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
metric_col1.metric("Total jobs", len(jobs))
metric_col2.metric("Running", status_counts.get("running", 0))
metric_col3.metric("Pending", status_counts.get("pending", 0))
metric_col4.metric("Failed", status_counts.get("failed", 0))
metric_col5.metric("Done", status_counts.get("done", 0))

monitor_col1, monitor_col2 = st.columns(2)

with monitor_col1:
    render_job_table(
        "Pipeline Job History",
        jobs_by_types(jobs, PIPELINE_JOB_TYPES),
        "No pipeline jobs have been created yet.",
        pipeline_children_count=pipeline_children_count,
    )

with monitor_col2:
    render_job_table(
        "Unit Job History",
        jobs_by_types(jobs, UNIT_JOB_TYPES),
        "No unit jobs have been created yet.",
        pipeline_children_count=pipeline_children_count,
        include_pipeline_context=True,
    )

st.markdown("**Latest activity**")
if jobs:
    all_jobs_sorted = sorted(jobs, key=lambda job: int(job["job_id"]), reverse=True)

    history_controls_col1, history_controls_col2, history_controls_col3 = st.columns([1, 1, 2])

    with history_controls_col1:
        page_size = st.selectbox(
            "Jobs per page",
            options=[10, 15, 20, 30],
            index=0,
        )

    paginated_jobs, safe_page, total_pages = paginate_jobs(
        all_jobs_sorted,
        st.session_state["job_history_page"],
        page_size,
    )
    st.session_state["job_history_page"] = safe_page

    with history_controls_col2:
        st.markdown(
            f"<div style='padding-top: 2rem;'>Page {safe_page} / {total_pages}</div>",
            unsafe_allow_html=True,
        )

    with history_controls_col3:
        nav_col1, nav_col2 = st.columns(2)
        with nav_col1:
            if st.button(
                "Previous page",
                width="stretch",
                disabled=st.session_state["job_history_page"] <= 1,
            ):
                st.session_state["job_history_page"] -= 1
                st.rerun()
        with nav_col2:
            if st.button(
                "Next page",
                width="stretch",
                disabled=st.session_state["job_history_page"] >= total_pages,
            ):
                st.session_state["job_history_page"] += 1
                st.rerun()

    latest_dataframe = format_jobs_for_dataframe(
        paginated_jobs,
        pipeline_children_count=pipeline_children_count,
        include_pipeline_context=True,
    )
    st.dataframe(
        style_jobs_dataframe(latest_dataframe),
        width="stretch",
        hide_index=True,
    )
else:
    st.info("No jobs available yet.")

st.divider()

st.subheader("POC Status")
st.write("The current demo flow uses PostgreSQL-backed jobs and Docker workers.")

if auto_refresh_enabled:
    time.sleep(3)
    st.rerun()
