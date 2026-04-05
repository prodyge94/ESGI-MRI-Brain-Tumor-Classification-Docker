import os
import time
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO

import pandas as pd
import requests
import streamlit as st
from PIL import Image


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


def submit_predict_image_bytes(
    *,
    file_name: str,
    file_bytes: bytes,
    content_type: str | None = None,
) -> dict:
    files = {
        "file": (
            file_name,
            file_bytes,
            content_type or "application/octet-stream",
        )
    }
    response = requests.post(
        f"{API_URL}/inference/predict-image",
        files=files,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def submit_predict_image(uploaded_file) -> dict:
    return submit_predict_image_bytes(
        file_name=uploaded_file.name,
        file_bytes=uploaded_file.getvalue(),
        content_type=uploaded_file.type,
    )


def fetch_prediction_status(request_id: str) -> dict:
    response = requests.get(f"{API_URL}/inference/{request_id}", timeout=10)
    response.raise_for_status()
    return response.json()


def submit_predict_batch(
    *,
    input_mode: str,
    manifest_uri: str | None = None,
    bucket_name: str | None = None,
    prefix: str | None = None,
) -> dict:
    payload: dict[str, object] = {"input_mode": input_mode}
    if input_mode == "manifest":
        payload["input"] = {
            "manifest_uri": (manifest_uri or "").strip(),
        }
    elif input_mode == "raw_prefix":
        payload["input"] = {
            "bucket_name": (bucket_name or "").strip(),
            "prefix": (prefix or "").strip().strip("/"),
        }
    else:
        raise ValueError(f"Unsupported batch input mode: {input_mode}")

    response = requests.post(
        f"{API_URL}/inference/predict-batch",
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def fetch_batch_prediction_status(request_id: str) -> dict:
    response = requests.get(f"{API_URL}/inference/batch/{request_id}", timeout=10)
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


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def format_job_duration(job: dict) -> str:
    created_at = _parse_iso_datetime(job.get("created_at"))
    started_at = _parse_iso_datetime(job.get("started_at"))
    finished_at = _parse_iso_datetime(job.get("finished_at"))
    status = str(job.get("status", "")).lower()

    if status == "pending":
        return "Queued"

    if started_at is None:
        started_at = created_at
    if started_at is None:
        return "-"

    if status in {"done", "failed"}:
        end_at = finished_at or started_at or created_at
    else:
        end_at = datetime.now(timezone.utc)

    if end_at is None:
        return "-"

    duration_seconds = max(0, int((end_at - started_at).total_seconds()))

    hours, remainder = divmod(duration_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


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
            "Duration": format_job_duration(job),
            "Message": job["message"],
            "_status_key": job["status"],
        }

        if job["job_type"] in PIPELINE_JOB_TYPES:
            row["Queued Unit Jobs"] = str(
                int(pipeline_children_count.get(job["job_id"], 0))
            )
        elif include_pipeline_context:
            row["Queued Unit Jobs"] = "-"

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


def render_prediction_status_badge(status: str | None) -> None:
    normalized_status = (status or "unknown").lower()
    if normalized_status == "done":
        st.success("Prediction completed")
    elif normalized_status == "failed":
        st.error("Prediction failed")
    elif normalized_status in {"pending", "running"}:
        st.info("Prediction in progress")
    else:
        st.warning(f"Prediction status: {normalized_status}")


def render_prediction_result(prediction_status: dict | None) -> None:
    if not prediction_status:
        st.info("No prediction request submitted yet.")
        return

    request_id = prediction_status.get("request_id") or "-"
    status = prediction_status.get("status")
    result = prediction_status.get("result") or {}

    st.markdown("**Prediction result**")
    st.caption(f"Request ID: `{request_id}`")
    render_prediction_status_badge(status)

    if status == "failed":
        st.warning(
            "The prediction request failed. Open the technical details below if you need to inspect the payload."
        )
        with st.expander("Technical details"):
            st.json(prediction_status)
        return

    if not result:
        st.caption("The worker has not produced a final result yet.")
        with st.expander("Technical details"):
            st.json(prediction_status)
        return

    predicted_label = result.get("predicted_label") or "Unknown"
    confidence = result.get("confidence")
    topk = result.get("topk") or []

    hero_col1, hero_col2 = st.columns([2, 1])
    with hero_col1:
        st.metric("Predicted tumor type", predicted_label)
    with hero_col2:
        st.metric(
            "Confidence",
            "-" if confidence is None else f"{confidence:.2%}",
        )

    if topk:
        topk_df = pd.DataFrame(topk).rename(
            columns={
                "label_name": "Tumor type",
                "probability": "Probability",
                "label_idx": "Label ID",
            }
        )
        if "Probability" in topk_df.columns:
            topk_df["Probability"] = topk_df["Probability"].map(lambda value: f"{value:.2%}")

        st.markdown("**Top predictions**")
        st.dataframe(topk_df, width="stretch", hide_index=True)

    with st.expander("Technical details"):
        st.json(prediction_status)


def render_batch_prediction_result(batch_status: dict | None) -> None:
    if not batch_status:
        st.info("No batch inference request submitted yet.")
        return

    request_id = batch_status.get("request_id") or "-"
    status = batch_status.get("status") or "unknown"
    input_mode = batch_status.get("input_mode") or "unknown"
    input_reference = batch_status.get("input_reference") or "-"
    result = batch_status.get("result") or {}

    st.markdown("**Latest batch inference**")
    st.caption(f"Request ID: `{request_id}`")
    st.caption(f"Input mode: `{input_mode}`")
    st.caption(f"Input reference: `{input_reference}`")

    normalized_status = str(status).lower()
    if normalized_status == "done":
        st.success("Batch inference completed")
    elif normalized_status == "failed":
        st.error("Batch inference failed")
    elif normalized_status in {"pending", "running"}:
        st.info("Batch inference in progress")
    else:
        st.warning(f"Batch inference status: {normalized_status}")

    if result:
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.metric("Rows processed", result.get("rows_total", 0))
        with metric_col2:
            label_counts = (result.get("summary") or {}).get("predicted_label_counts", {})
            st.metric("Predicted labels", len(label_counts))

        summary = result.get("summary") or {}
        label_counts = summary.get("predicted_label_counts") or {}
        if label_counts:
            label_rows = [
                {"Label": label, "Count": count}
                for label, count in label_counts.items()
            ]
            st.markdown("**Predicted label counts**")
            st.dataframe(pd.DataFrame(label_rows), width="stretch", hide_index=True)

    with st.expander("Technical details"):
        st.json(batch_status)


def render_system_section(*, include_job_refresh: bool) -> None:
    st.subheader("System")
    st.write(f"Configured API URL: `{API_URL}`")

    column_widths = [1, 1] if include_job_refresh else [1]
    controls = st.columns(column_widths)

    with controls[0]:
        if st.button("Check API health", width="stretch"):
            try:
                response = requests.get(f"{API_URL}/health", timeout=5)
                response.raise_for_status()

                st.success("API is reachable")
                st.json(response.json())
            except requests.RequestException as exc:
                st.error("API request failed")
                st.code(str(exc))

    if include_job_refresh:
        with controls[1]:
            if st.button("Refresh job monitor", width="stretch"):
                load_jobs_into_state()

    st.divider()


def render_job_monitor(*, auto_refresh_enabled: bool) -> None:
    st.subheader("Job Monitor")

    if auto_refresh_enabled:
        load_jobs_into_state(show_feedback=False)

    jobs = st.session_state.get("jobs", [])
    pipeline_children_count = build_pipeline_children_count(jobs)
    status_counts = Counter(job["status"] for job in jobs)

    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    metric_col1.metric("Recorded jobs", len(jobs))
    metric_col2.metric("Running", status_counts.get("running", 0))
    metric_col3.metric("Pending", status_counts.get("pending", 0))
    metric_col4.metric("Failed", status_counts.get("failed", 0))
    metric_col5.metric("Done", status_counts.get("done", 0))

    st.markdown("**Latest activity**")
    if jobs:
        all_jobs_sorted = sorted(jobs, key=lambda job: int(job["job_id"]), reverse=True)

        history_controls_col1, history_controls_col2, history_controls_col3 = st.columns(
            [1, 1, 2]
        )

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

def render_jobs_screen() -> None:
    st.title("MRI Jobs Orchestration")
    render_system_section(include_job_refresh=True)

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

    st.subheader("Batch Inference")
    st.caption("Technical batch inference from a manifest or a raw image prefix stored in MinIO.")

    selected_batch_mode = st.selectbox(
        "Input mode",
        options=["manifest", "raw_prefix"],
        index=0
        if st.session_state.get("latest_batch_input_mode", "manifest") == "manifest"
        else 1,
        key="batch_input_mode",
    )

    manifest_uri = ""
    raw_prefix_bucket = ""
    raw_prefix_path = ""

    if selected_batch_mode == "manifest":
        manifest_uri = st.text_input(
            "Input manifest URI",
            value=st.session_state.get(
                "latest_batch_manifest_uri",
                "s3://datasets/silver-manifests/current/manifest_silver.parquet",
            ),
            key="batch_manifest_uri",
        )
    else:
        raw_prefix_col1, raw_prefix_col2 = st.columns(2)
        with raw_prefix_col1:
            raw_prefix_bucket = st.text_input(
                "Bucket name",
                value=st.session_state.get("latest_batch_raw_bucket_name", "datasets"),
                key="batch_raw_bucket_name",
            )
        with raw_prefix_col2:
            raw_prefix_path = st.text_input(
                "Raw prefix",
                value=st.session_state.get("latest_batch_raw_prefix", "raw"),
                key="batch_raw_prefix",
            )

    if st.button("Run batch inference", width="stretch"):
        if selected_batch_mode == "manifest" and not manifest_uri.strip():
            st.warning("Enter a manifest URI before starting batch inference.")
        elif selected_batch_mode == "raw_prefix" and (
            not raw_prefix_bucket.strip() or not raw_prefix_path.strip()
        ):
            st.warning("Enter a bucket and a raw prefix before starting batch inference.")
        else:
            try:
                if selected_batch_mode == "manifest":
                    submission = submit_predict_batch(
                        input_mode="manifest",
                        manifest_uri=manifest_uri.strip(),
                    )
                    st.session_state["latest_batch_manifest_uri"] = manifest_uri.strip()
                else:
                    submission = submit_predict_batch(
                        input_mode="raw_prefix",
                        bucket_name=raw_prefix_bucket.strip(),
                        prefix=raw_prefix_path.strip(),
                    )
                    st.session_state["latest_batch_raw_bucket_name"] = raw_prefix_bucket.strip()
                    st.session_state["latest_batch_raw_prefix"] = raw_prefix_path.strip().strip("/")

                st.session_state["latest_batch_input_mode"] = selected_batch_mode
                st.session_state["latest_batch_request_id"] = submission["request_id"]
                st.session_state["latest_batch_status"] = submission
                st.success("Batch inference job created")
            except requests.RequestException as exc:
                st.error("Batch inference job creation failed")
                st.code(str(exc))

    latest_batch_request_id = st.session_state.get("latest_batch_request_id")
    if latest_batch_request_id:
        try:
            batch_status = fetch_batch_prediction_status(latest_batch_request_id)
            st.session_state["latest_batch_status"] = batch_status
        except requests.RequestException as exc:
            st.error("Batch inference status refresh failed")
            st.code(str(exc))
            batch_status = st.session_state.get("latest_batch_status")

        render_batch_prediction_result(batch_status)
    else:
        st.info("No batch inference request submitted yet.")

    st.divider()

    monitor_controls_col1, monitor_controls_col2 = st.columns([1, 1])

    with monitor_controls_col1:
        auto_refresh_enabled = st.checkbox(
            "Auto-refresh job monitor",
            value=True,
        )

    with monitor_controls_col2:
        st.caption("Refresh interval: 3 seconds")

    fragment_api = getattr(st, "fragment", None)
    if auto_refresh_enabled and fragment_api is not None:
        @fragment_api(run_every=3)
        def _jobs_monitor_fragment() -> None:
            render_job_monitor(auto_refresh_enabled=True)

        _jobs_monitor_fragment()
    else:
        render_job_monitor(auto_refresh_enabled=auto_refresh_enabled)
        if auto_refresh_enabled:
            time.sleep(3)
            st.rerun()


def render_prediction_screen() -> None:
    st.title("MRI Image Prediction")

    st.subheader("Image Prediction")
    st.caption(
        "Upload a single MRI image to get a user-friendly classification result. "
    )

    prediction_col1, prediction_col2 = st.columns([1, 1])

    with prediction_col1:
        uploaded_prediction_file = st.file_uploader(
            "MRI image file",
            type=["png", "jpg", "jpeg"],
            key="prediction_upload",
        )

        if uploaded_prediction_file is not None:
            try:
                preview_image = Image.open(uploaded_prediction_file)
                st.image(preview_image, caption=uploaded_prediction_file.name, width=320)
                uploaded_prediction_file.seek(0)
            except Exception:
                st.info(f"Selected file: `{uploaded_prediction_file.name}`")
        else:
            latest_image_bytes = st.session_state.get("latest_prediction_image_bytes")
            latest_image_name = st.session_state.get("latest_prediction_image_name")
            if latest_image_bytes:
                try:
                    latest_image = Image.open(BytesIO(latest_image_bytes))
                    st.image(
                        latest_image,
                        caption=latest_image_name or "Last prediction image",
                        width=320,
                    )
                except Exception:
                    if latest_image_name:
                        st.info(f"Last prediction image: `{latest_image_name}`")

        if st.button("Run image prediction", width="stretch"):
            if uploaded_prediction_file is not None:
                try:
                    st.session_state["latest_prediction_image_bytes"] = uploaded_prediction_file.getvalue()
                    st.session_state["latest_prediction_image_name"] = uploaded_prediction_file.name
                    st.session_state["latest_prediction_image_type"] = (
                        uploaded_prediction_file.type or "application/octet-stream"
                    )
                    submission = submit_predict_image(uploaded_prediction_file)
                    st.session_state["latest_prediction_request_id"] = submission["request_id"]
                    st.session_state["latest_prediction_status"] = submission
                    st.success("Prediction job created")
                except requests.RequestException as exc:
                    st.error("Prediction job creation failed")
                    st.code(str(exc))
            else:
                latest_image_bytes = st.session_state.get("latest_prediction_image_bytes")
                latest_image_name = st.session_state.get("latest_prediction_image_name")
                latest_image_type = st.session_state.get("latest_prediction_image_type")
                if not latest_image_bytes or not latest_image_name:
                    st.warning("Select an image before starting a prediction.")
                else:
                    try:
                        submission = submit_predict_image_bytes(
                            file_name=str(latest_image_name),
                            file_bytes=bytes(latest_image_bytes),
                            content_type=(
                                str(latest_image_type)
                                if latest_image_type is not None
                                else None
                            ),
                        )
                        st.session_state["latest_prediction_request_id"] = submission["request_id"]
                        st.session_state["latest_prediction_status"] = submission
                        st.success("Prediction job created")
                    except requests.RequestException as exc:
                        st.error("Prediction job creation failed")
                        st.code(str(exc))

    with prediction_col2:
        request_id = st.session_state.get("latest_prediction_request_id")
        if request_id:
            try:
                prediction_status = fetch_prediction_status(request_id)
                st.session_state["latest_prediction_status"] = prediction_status
            except requests.RequestException as exc:
                st.error("Prediction status refresh failed")
                st.code(str(exc))
                prediction_status = st.session_state.get("latest_prediction_status")

            render_prediction_result(prediction_status)
            if prediction_status and prediction_status.get("status") in {"pending", "running"}:
                time.sleep(2)
                st.rerun()
        else:
            st.info("No prediction request submitted yet.")


st.set_page_config(page_title="Brain Tumor MRI Classification", layout="wide")

if "jobs" not in st.session_state:
    st.session_state["jobs"] = []
    load_jobs_into_state(show_feedback=False)

if "job_history_page" not in st.session_state:
    st.session_state["job_history_page"] = 1

if "latest_prediction_request_id" not in st.session_state:
    st.session_state["latest_prediction_request_id"] = None

if "latest_prediction_status" not in st.session_state:
    st.session_state["latest_prediction_status"] = None

if "latest_prediction_image_bytes" not in st.session_state:
    st.session_state["latest_prediction_image_bytes"] = None

if "latest_prediction_image_name" not in st.session_state:
    st.session_state["latest_prediction_image_name"] = None

if "latest_prediction_image_type" not in st.session_state:
    st.session_state["latest_prediction_image_type"] = None

if "latest_batch_request_id" not in st.session_state:
    st.session_state["latest_batch_request_id"] = None

if "latest_batch_status" not in st.session_state:
    st.session_state["latest_batch_status"] = None

if "latest_batch_manifest_uri" not in st.session_state:
    st.session_state["latest_batch_manifest_uri"] = (
        "s3://datasets/silver-manifests/current/manifest_silver.parquet"
    )

if "latest_batch_input_mode" not in st.session_state:
    st.session_state["latest_batch_input_mode"] = "manifest"

if "latest_batch_raw_bucket_name" not in st.session_state:
    st.session_state["latest_batch_raw_bucket_name"] = "datasets"

if "latest_batch_raw_prefix" not in st.session_state:
    st.session_state["latest_batch_raw_prefix"] = "raw"

if "current_view" not in st.session_state:
    st.session_state["current_view"] = "Jobs"

with st.sidebar:
    st.title("Navigation")
    current_view = st.radio(
        "Screen",
        options=["Jobs", "Prediction"],
        key="current_view",
    )

view_placeholder = st.empty()
with view_placeholder.container():
    if current_view == "Jobs":
        render_jobs_screen()
    else:
        render_prediction_screen()
