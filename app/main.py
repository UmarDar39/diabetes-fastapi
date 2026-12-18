"""Diabetes Prediction API (FastAPI)."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model_service import service, CLASS_LABELS
from app.schemas import PatientData, PredictionResponse, HealthResponse, ModelInfoResponse

logger = logging.getLogger("diabetes-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        service.load()
        logger.info("Model and scaler loaded")
    except Exception as exc:  # API still starts; /health will report the problem
        logger.error("Could not load model: %s", exc)
    yield


app = FastAPI(
    title="Diabetes Prediction API",
    description="Serves the best model (Random Forest) from Assignment 1.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = [
        {
            "field": ".".join(str(p) for p in err["loc"] if p != "body") or "body",
            "message": err["msg"],
            "type": err["type"],
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"error": "Validation failed", "details": details},
    )


@app.get("/")
def root():
    return {"message": "Welcome to the Diabetes Prediction API. Open /docs for interactive documentation."}


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok" if service.loaded else "unavailable", "model_loaded": service.loaded}


@app.get("/model", response_model=ModelInfoResponse)
def model_info():
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {
        "model_name": service.metadata.get("model_name", "Random Forest Classifier"),
        "algorithm": service.metadata.get("algorithm", type(service.model).__name__),
        "n_features": len(service.features),
        "features": service.features,
        "classes": {str(k): v for k, v in CLASS_LABELS.items()},
        "preprocessing": "MinMaxScaler (fitted on training data in Assignment 1)",
        "metadata": service.metadata,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData):
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    try:
        return service.predict(patient.model_dump())
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
