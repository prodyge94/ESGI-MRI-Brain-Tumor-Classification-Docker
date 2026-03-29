from fastapi import FastAPI 

app = FastAPI(title="Orchestrator API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "orchestrator-api"}


@app.get("/") 
def root() -> dict[str, str]:
    return {"message": "Orchestrator API is running"}
