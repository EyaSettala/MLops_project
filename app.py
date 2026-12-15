"""API FastAPI de prédiction du churn (back) + page web (front)."""

import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "classifier.joblib")
INDEX_HTML = Path(__file__).parent / "static" / "index.html"
# Même ordre de colonnes que pendant l'entraînement (model_pipeline.py)
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

app = FastAPI(title="Churn API", version="1.0.0")
_model = None


def get_model():
    """Charge le modèle une seule fois (cache mémoire)."""
    global _model
    if _model is None:
        if not Path(MODEL_PATH).exists():
            raise HTTPException(status_code=503, detail="Modèle introuvable")
        _model = joblib.load(MODEL_PATH)
    return _model


class Customer(BaseModel):
    CreditScore: int = Field(..., ge=300, le=900)
    Gender: Literal["Male", "Female"]
    Age: int = Field(..., ge=18, le=100)
    Tenure: int = Field(..., ge=0, le=10)
    Balance: float = Field(..., ge=0)
    NumOfProducts: int = Field(..., ge=1, le=4)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0)


@app.get("/", include_in_schema=False)
def home():
    """Page web (front) pour tester l'API."""
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": Path(MODEL_PATH).exists()}


@app.post("/predict")
def predict(customer: Customer):
    model = get_model()
    row = customer.model_dump()
    # LabelEncoder (ordre alphabétique) : Female -> 0, Male -> 1
    row["Gender"] = 1 if row["Gender"] == "Male" else 0
    df = pd.DataFrame([row], columns=FEATURES)
    proba = float(model.predict_proba(df)[0][1])
    return {
        "prediction": int(proba >= 0.5),
        "churn_probability": round(proba, 4),
        "label": "Client à risque de départ" if proba >= 0.5 else "Client fidèle",
    }
