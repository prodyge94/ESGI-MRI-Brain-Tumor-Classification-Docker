FROM python:3.12-slim

WORKDIR /app

COPY services/model_training/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/model_training/app /app/app

ENTRYPOINT ["python", "-m"]
CMD ["app.main"]
