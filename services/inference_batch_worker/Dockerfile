FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends default-jre-headless \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH=/app/src

COPY services/inference_batch_worker/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/inference_batch_worker/app /app/app
COPY src /app/src
COPY conf /app/conf

ENTRYPOINT ["python", "-m"]
CMD ["app.main"]
