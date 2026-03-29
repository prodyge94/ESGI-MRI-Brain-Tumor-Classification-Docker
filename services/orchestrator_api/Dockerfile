FROM python:3.12-slim 

WORKDIR /app

COPY services/orchestrator_api/requirements.txt /app/requirements.txt 
RUN pip install --no-cache-dir -r /app/requirements.txt 


COPY services/orchestrator_api/app /app/app

ENTRYPOINT ["uvicorn"]
CMD ["app.main:app", "--host", "0.0.0.0", "--port", "8000"]
