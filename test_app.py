"""test_app.py — tests the artifact and the live API. Run with: pytest -q"""

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE = {
    "bill_length_mm": 45.2,
    "bill_depth_mm": 15.3,
    "flipper_length_mm": 215.0,
    "body_mass_g": 5100.0,
    "island": "Biscoe",
    "sex": "male",
}
SPECIES = {"Adelie", "Chinstrap", "Gentoo"}


def test_model_artifact_predicts_valid_species():
    pipe = joblib.load("app/penguin_model.pkl")
    pred = pipe.predict(pd.DataFrame([SAMPLE]))
    assert pred[0] in SPECIES


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_valid_shape():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["species"] in SPECIES
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_rejects_bad_input():
    bad = {**SAMPLE, "body_mass_g": -10}  # violates gt=0
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
