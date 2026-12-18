"""Loads the saved model + scaler once and runs predictions."""
import json
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
SCALER_PATH = BASE_DIR / "models" / "minmax_scaler.pkl"
META_PATH = BASE_DIR / "models" / "model_metadata.json"

CLASS_LABELS = {0: "No diabetes", 1: "Diabetes"}


class ModelService:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.metadata = {}
        self.features = []

    @property
    def loaded(self) -> bool:
        return self.model is not None and self.scaler is not None

    def load(self):
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.features = list(self.scaler.feature_names_in_)
        self.metadata = json.loads(META_PATH.read_text(encoding="utf-8"))

    def predict(self, data: dict) -> dict:
        row = pd.DataFrame([data])[self.features]          # correct column order
        scaled = pd.DataFrame(self.scaler.transform(row), columns=self.features)
        pred = int(self.model.predict(scaled)[0])
        proba = float(self.model.predict_proba(scaled)[0][1])
        return {
            "model_name": self.metadata.get("model_name", "Random Forest Classifier"),
            "predicted_class": pred,
            "predicted_label": CLASS_LABELS[pred],
            "probability_diabetes": round(proba, 4),
        }


service = ModelService()
