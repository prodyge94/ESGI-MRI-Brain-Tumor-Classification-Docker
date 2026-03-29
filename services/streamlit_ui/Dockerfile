FROM python:3.12-slim

WORKDIR /app

COPY services/streamlit_ui/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/streamlit_ui/app /app/app

ENTRYPOINT ["streamlit", "run"]
CMD ["app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
