from fastapi import FastAPI

from app.routers.health import router as health_router
from app.routers.inference import router as inference_router
from app.routers.jobs import router as jobs_router

app = FastAPI(title="Orchestrator API")

app.include_router(jobs_router)
app.include_router(inference_router)
app.include_router(health_router)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Orchestrator API is running"}
