import os

import requests
import streamlit as st


API_URL = os.getenv("ORCHESTRATOR_API_URL", "http://orchestrator-api:8000")

st.set_page_config(page_title="MRI Docker Platform", layout="wide")

st.title("MRI Docker Platform")
st.caption("Minimal Streamlit UI for the Docker project")

st.subheader("API Connectivity")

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

st.subheader("POC Status")
st.write("Streamlit is running.")
st.write("The next step will be to add job management and inference pages.")
