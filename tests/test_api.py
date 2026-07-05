"""End-to-end tests for training + the FastAPI service.

The training run is executed once per test session (fixture below) so the API
has a real model artifact to load.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.train import MODEL_PATH, train


@pytest.fixture(scope="session", autouse=True)
def trained_model() -> None:
    """Ensure a model artifact exists before the API is exercised."""
    if not MODEL_PATH.exists():
        train()


@pytest.fixture()
def client() -> TestClient:
    """A TestClient that triggers startup events (model loading)."""
    from api.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_metadata(client: TestClient) -> None:
    response = client.get("/metadata")
    assert response.status_code == 200
    assert "best_model" in response.json()


def test_predict_setosa(client: TestClient) -> None:
    """A classic setosa sample should be classified as setosa with high conf."""
    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == "setosa"
    assert 0.0 <= body["confidence"] <= 1.0
    assert pytest.approx(sum(body["probabilities"].values()), abs=1e-6) == 1.0


def test_predict_validation_error(client: TestClient) -> None:
    """Missing fields must yield a 422 from Pydantic validation."""
    response = client.post("/predict", json={"sepal_length": 5.1})
    assert response.status_code == 422
