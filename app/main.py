import csv
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]

_log_lock = threading.Lock()


class Customer(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100)
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=200)
    TotalCharges: float = Field(ge=0)


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_level: str
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = Path(os.getenv("MODEL_DIR", "model"))
    app.state.model = joblib.load(model_dir / "model.joblib")
    meta_path = model_dir / "metadata.json"
    app.state.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    yield


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


def log_prediction(record: dict):
    """Append one prediction to the CSV log that the monitoring step reads later."""
    path = Path(os.getenv("PREDICTION_LOG", "logs/predictions.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock:
        is_new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            if is_new:
                writer.writeheader()
            writer.writerow(record)


def risk_level(probability: float) -> str:
    if probability < 0.3:
        return "low"
    if probability < 0.6:
        return "medium"
    return "high"


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_version": request.app.state.meta.get("version", "unknown"),
    }


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, request: Request):
    features = customer.model_dump()
    probability = float(
        request.app.state.model.predict_proba(pd.DataFrame([features]))[0, 1]
    )
    version = str(request.app.state.meta.get("version", "unknown"))
    will_churn = probability >= 0.5

    log_prediction({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **features,
        "probability": round(probability, 4),
        "prediction": int(will_churn),
        "model_version": version,
    })

    return Prediction(
        churn_probability=round(probability, 4),
        will_churn=will_churn,
        risk_level=risk_level(probability),
        model_version=version,
    )