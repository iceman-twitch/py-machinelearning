"""FastAPI app that serves Iris predictions from the trained model.

Start with:
    uvicorn api.main:app --reload

Interactive docs are available at http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict

import joblib
from fastapi import FastAPI, HTTPException

from api.schemas import (
    HealthResponse,
    IrisFeatures,
    PredictionResponse,
)
from src.train import METADATA_PATH, MODEL_PATH

# Module-level cache populated on startup so we load the model only once.
_model: Any = None
_metadata: Dict[str, Any] = {}


def _load_artifacts() -> None:
    """Load the model and metadata into module-level caches if present."""
    global _model, _metadata
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        _metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Warm the caches when the server boots."""
    _load_artifacts()
    yield


app = FastAPI(
    title="Quick ML - Iris Classifier",
    description="Serves predictions from the best of two trained models.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", response_model=HealthResponse)
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report liveness and whether a model is loaded."""
    return HealthResponse(status="ok", model_loaded=_model is not None)


@app.get("/metadata")
def metadata() -> Dict[str, Any]:
    """Return training metadata (best model, scores, class names)."""
    if not _metadata:
        raise HTTPException(status_code=503, detail="Model metadata not available.")
    return _metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures) -> PredictionResponse:
    """Run inference on a single sample and return class + confidence scores."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run training (run_train.bat) first.",
        )

    target_names = _metadata.get(
        "target_names", ["setosa", "versicolor", "virginica"]
    )

    row = [features.to_row()]
    proba = _model.predict_proba(row)[0]
    predicted_index = int(proba.argmax())

    return PredictionResponse(
        predicted_class=target_names[predicted_index],
        predicted_index=predicted_index,
        confidence=float(proba[predicted_index]),
        probabilities={
            name: float(p) for name, p in zip(target_names, proba)
        },
    )
