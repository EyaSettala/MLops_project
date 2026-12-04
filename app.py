from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API")

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    model = None
    print("Erreur de chargement du modèle :", e)


class ChurnFeatures(BaseModel):
    CreditScore: int
    Gender: str  # "Male" ou "Female"
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.get("/")
def index():
    return {"message": "Churn Prediction API is running"}


@app.post("/predict")
def predict_route(features: ChurnFeatures):
    """Effectue une prédiction à partir des caractéristiques fournies."""
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        return {"prediction": predict(model, features.model_dump())}
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")
