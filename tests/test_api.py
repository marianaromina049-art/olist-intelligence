import numpy as np
from fastapi.testclient import TestClient

from app import main as app_main
from app.main import app

client = TestClient(app)


class DummyClassifier:
    def predict_proba(self, frame):
        n = len(frame)
        probs = np.full(n, 0.42, dtype=float)
        return np.column_stack([1.0 - probs, probs])


SAMPLE_PAYLOAD = {
    "customer_state": "RJ",
    "seller_state": "SP",
    "category": "informatica_acessorios",
    "price": 120.0,
    "freight_value": 25.0,
    "n_items": 1,
    "weight_g": 800,
    "volume_cm3": 6000,
    "freight_ratio": 0.21,
    "promised_days": 18,
    "distance_km": 430,
    "same_state": 0,
    "purch_month": 11,
    "purch_dow": 4,
    "seller_prev_late": 0.07,
    "seller_prev_orders": 120,
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_probability(monkeypatch):
    if app_main.model is None:
        monkeypatch.setattr(app_main, "model", DummyClassifier())

    response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["late_probability"] <= 1.0
    assert body["risk"] in {"alto", "bajo"}
    assert "threshold" in body
