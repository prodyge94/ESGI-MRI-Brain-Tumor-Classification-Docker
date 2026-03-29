FROM python:3.12-slim

WORKDIR /app

COPY services/data_pipeline/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/data_pipeline/app /app/app

ENTRYPOINT ["python", "-m"]
CMD ["app.main"]
