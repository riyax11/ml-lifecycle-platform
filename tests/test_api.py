import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 450.0,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.csv"))
    with TestClient(app) as c:
        yield c


def test_health_is_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_valid_customer_gets_a_prediction(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"low", "medium", "high"}


def test_invalid_contract_is_rejected(client):
    bad = {**VALID, "Contract": "Weekly"}
    assert client.post("/predict", json=bad).status_code == 422


def test_negative_tenure_is_rejected(client):
    bad = {**VALID, "tenure": -3}
    assert client.post("/predict", json=bad).status_code == 422


def test_prediction_is_logged(client, tmp_path):
    client.post("/predict", json=VALID)
    log = pd.read_csv(tmp_path / "predictions.csv")
    assert len(log) == 1
    assert "probability" in log.columns