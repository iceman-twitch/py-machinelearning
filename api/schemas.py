"""Pydantic request/response schemas for the Iris prediction API."""
from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field


class IrisFeatures(BaseModel):
    """A single Iris sample. Units are centimetres, matching the sklearn dataset."""

    sepal_length: float = Field(..., ge=0, description="Sepal length (cm)")
    sepal_width: float = Field(..., ge=0, description="Sepal width (cm)")
    petal_length: float = Field(..., ge=0, description="Petal length (cm)")
    petal_width: float = Field(..., ge=0, description="Petal width (cm)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        }
    }

    def to_row(self) -> List[float]:
        """Return features in the order expected by the trained model."""
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


class PredictionResponse(BaseModel):
    """Prediction result with per-class confidence scores."""

    predicted_class: str = Field(..., description="Predicted Iris species name")
    predicted_index: int = Field(..., description="Predicted class index")
    confidence: float = Field(..., description="Probability of the predicted class")
    probabilities: Dict[str, float] = Field(
        ..., description="Probability for every class"
    )


class HealthResponse(BaseModel):
    """Health-check payload."""

    status: str
    model_loaded: bool
