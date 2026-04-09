"""
Heart Disease Prediction API
Production-ready FastAPI deployment
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# ─────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Model loading with lifespan (modern FastAPI)
# ─────────────────────────────────────────────
ml_models: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, clean up on shutdown."""
    logger.info("Loading ML model and scaler...")
    try:
        ml_models["model"] = joblib.load("heart_model.pkl")
        ml_models["scaler"] = joblib.load("scaler.pkl")
        logger.info("✅ Model and scaler loaded successfully.")
    except FileNotFoundError as e:
        logger.error(f"❌ Model file not found: {e}")
        raise RuntimeError("Model files missing. Place heart_model.pkl and scaler.pkl in the same directory.")
    yield
    ml_models.clear()
    logger.info("Models unloaded. Shutting down.")


# ─────────────────────────────────────────────
# App initialization
# ─────────────────────────────────────────────
app = FastAPI(
    title="Heart Disease Prediction API",
    description=(
        "A machine learning API for predicting heart disease risk "
        "based on 13 clinical biomarkers from the Cleveland Heart Disease dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins for dev; restrict to your frontend domain in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / Response Schemas
# ─────────────────────────────────────────────
class PatientData(BaseModel):
    age: int = Field(..., ge=1, le=120, description="Patient age in years")
    sex: int = Field(..., ge=0, le=1, description="Sex: 1 = Male, 0 = Female")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0–3)")
    trestbps: int = Field(..., ge=50, le=250, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=100, le=600, description="Serum cholesterol (mg/dl)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl: 1=True, 0=False")
    restecg: int = Field(..., ge=0, le=2, description="Resting ECG results (0–2)")
    thalach: int = Field(..., ge=50, le=250, description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina: 1=Yes, 0=No")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")
    slope: int = Field(..., ge=0, le=2, description="Slope of peak exercise ST segment (0–2)")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels colored by fluoroscopy (0–4)")
    thal: int = Field(..., ge=0, le=3, description="Thalassemia: 0=Normal, 1=Fixed defect, 2=Reversible defect, 3=Unknown")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 52,
                "sex": 1,
                "cp": 0,
                "trestbps": 125,
                "chol": 212,
                "fbs": 0,
                "restecg": 1,
                "thalach": 168,
                "exang": 0,
                "oldpeak": 1.0,
                "slope": 2,
                "ca": 2,
                "thal": 3,
            }
        }


class PredictionResponse(BaseModel):
    prediction: str
    status_code: int
    confidence: Optional[float] = None
    risk_level: str
    features_received: int
    processing_time_ms: float


# ─────────────────────────────────────────────
# Middleware: Request timing logger
# ─────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = (time.time() - start) * 1000
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({duration:.1f}ms)")
    return response


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.get("/", tags=["Root"])
def root():
    return {
        "service": "Heart Disease Prediction API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check():
    """Kubernetes/Docker-friendly health probe."""
    if "model" not in ml_models or "scaler" not in ml_models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_heart_disease(data: PatientData):
    """
    Predict heart disease risk from 13 clinical features.

    Returns:
    - **prediction**: Human-readable result ("Heart Disease Detected" / "Normal")
    - **status_code**: Binary label (1 = disease, 0 = normal)
    - **confidence**: Model probability score (if supported by the classifier)
    - **risk_level**: LOW / MODERATE / HIGH
    - **processing_time_ms**: Inference latency
    """
    if "model" not in ml_models:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available. Please try again shortly.",
        )

    t0 = time.perf_counter()

    input_array = np.array([[
        data.age, data.sex, data.cp, data.trestbps, data.chol,
        data.fbs, data.restecg, data.thalach, data.exang,
        data.oldpeak, data.slope, data.ca, data.thal,
    ]])

    scaled = ml_models["scaler"].transform(input_array)
    prediction = int(ml_models["model"].predict(scaled)[0])

    # Probability (works for classifiers with predict_proba, e.g. RandomForest, LogReg)
    confidence = None
    try:
        proba = ml_models["model"].predict_proba(scaled)[0]
        confidence = round(float(proba[prediction]), 4)
    except AttributeError:
        pass  # SVM and some other classifiers don't have predict_proba

    # Risk bucketing
    if confidence is not None:
        risk = "HIGH" if confidence >= 0.75 else "MODERATE" if confidence >= 0.50 else "LOW"
    else:
        risk = "HIGH" if prediction == 1 else "LOW"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

    logger.info(f"Prediction: {prediction} | Confidence: {confidence} | Risk: {risk}")

    return PredictionResponse(
        prediction="Heart Disease Detected" if prediction == 1 else "Normal",
        status_code=prediction,
        confidence=confidence,
        risk_level=risk,
        features_received=len(input_array[0]),
        processing_time_ms=elapsed_ms,
    )


@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(patients: list[PatientData]):
    """Batch predictions for multiple patients at once (max 100)."""
    if len(patients) > 100:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Batch size cannot exceed 100 patients.",
        )
    results = []
    for patient in patients:
        result = predict_heart_disease(patient)
        results.append(result)
    return {"total": len(results), "results": results}


# ─────────────────────────────────────────────
# Global exception handler
# ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please contact support."},
    )


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)