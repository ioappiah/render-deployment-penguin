"""
app/main.py — serves the penguin classifier behind a typed HTTP API.

  * Pydantic request model -> validation + auto docs at /docs
  * Pipeline loaded ONCE at startup (not per request)
  * /health for Render health checks and cold-start probing
  * Returns the predicted species AND the model's confidence
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "penguin_model.pkl"

app = FastAPI(
    title="Penguin Species Classifier",
    version="1.0.0",
    description="Predicts penguin species (Adelie / Chinstrap / Gentoo).",
)

model = joblib.load(MODEL_PATH)


class Penguin(BaseModel):
    """Mirrors FEATURES in train.py. Examples populate the /docs form."""

    bill_length_mm: float = Field(..., gt=0, examples=[45.2])
    bill_depth_mm: float = Field(..., gt=0, examples=[15.3])
    flipper_length_mm: float = Field(..., gt=0, examples=[215.0])
    body_mass_g: float = Field(..., gt=0, examples=[5100.0])
    island: str = Field(..., examples=["Biscoe"])
    sex: str = Field(..., examples=["male"])


class Prediction(BaseModel):
    species: str
    confidence: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=Prediction)
def predict(penguin: Penguin) -> Prediction:
    df = pd.DataFrame([penguin.model_dump()])
    species = str(model.predict(df)[0])
    confidence = float(model.predict_proba(df).max())
    return Prediction(species=species, confidence=round(confidence, 4))
