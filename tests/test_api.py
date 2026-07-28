"""API endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.database.session import init_db
from backend.main import app


client = TestClient(app)


def setup_module():
    init_db()


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_config():
    resp = client.get("/config")
    assert resp.status_code == 200
    assert "grid_size_meters" in resp.json()


def test_predict_endpoint():
    payload = {
        "latitude": 41.8781,
        "longitude": -87.6298,
        "crimes_last_week": 12,
        "crime_density": 12,
        "arrest_rate": 0.2,
        "violent_ratio": 0.3,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0 <= data["probability"] <= 1
    assert "risk_level" in data
    assert "explanation" in data
    assert "recommendations" in data


def test_statistics():
    resp = client.get("/statistics")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_crimes" in data


def test_models_endpoint():
    resp = client.get("/models")
    assert resp.status_code == 200
    assert "models" in resp.json()
