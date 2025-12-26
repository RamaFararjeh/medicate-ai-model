# main.py
# ----------------------------------
# FastAPI service for symptom-based disease prediction.
# - Loads the trained LogisticRegression model from models/symptom_model.pkl
# - Loads the symptom feature names from data_clean.csv
# - Exposes:
#     GET  /symptoms   -> list all available symptom names
#     POST /predict    -> predict top diseases given a list of symptom names
# ----------------------------------

from typing import List

import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data_clean.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "symptom_model.pkl")

# ---------- Load model ----------
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model file not found at {MODEL_PATH}. Train the model first.")

print(f"[INFO] Loading model from: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

# ---------- Load feature (symptom) names ----------
print(f"[INFO] Loading feature names from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

if "disease" not in df.columns:
    raise RuntimeError("Expected a 'disease' column in data_clean.csv.")

# All columns except 'disease' are symptom features
FEATURE_NAMES: List[str] = list(df.columns[1:])

print(f"[INFO] Loaded {len(FEATURE_NAMES)} symptom features.")

# ---------- FastAPI app ----------
app = FastAPI(
    title="Medicate-AI Symptom Diagnosis API",
    description="Predicts possible diseases based on selected symptoms.",
    version="1.0.0",
)


# ---------- Request & Response models ----------
class PredictionRequest(BaseModel):
    symptoms: List[str]


class PredictionItem(BaseModel):
    disease: str
    probability: float
    home_care: List[str] | None = None
    when_to_see_doctor: List[str] | None = None

# ---------- Simple treatment / advice knowledge base ----------
TREATMENTS = {
    "Influenza": {
        "home_care": [
            "Get plenty of rest and sleep.",
            "Drink plenty of fluids (water, soup, herbal drinks).",
            "Use paracetamol to reduce fever and pain if it is safe for you.",
            "Avoid contact with others to reduce spreading the infection."
        ],
        "when_to_see_doctor": [
            "Very high fever for more than 3 days.",
            "Difficulty breathing or chest pain.",
            "Severe weakness or confusion.",
            "You have chronic diseases (heart, lung, immune problems) and symptoms are getting worse."
        ],
    },
    "Common Cold": {
        "home_care": [
            "Rest and keep yourself warm.",
            "Drink warm fluids such as tea with honey or soup.",
            "Use saline nasal spray or steam inhalation to relieve congestion.",
            "Over-the-counter cold medications can help with symptoms (according to pharmacist/doctor advice)."
        ],
        "when_to_see_doctor": [
            "Symptoms last more than 10–14 days without improvement.",
            "Very high fever or shortness of breath.",
            "Severe ear pain, sinus pain, or chest pain."
        ],
    },
    "COVID-19": {
        "home_care": [
            "Isolate yourself from others as much as possible.",
            "Wear a mask if you have to be around people.",
            "Drink fluids and monitor your temperature and breathing.",
            "Follow local health authority guidance about testing and isolation."
        ],
        "when_to_see_doctor": [
            "Difficulty breathing or shortness of breath at rest.",
            "Chest pain or pressure.",
            "Bluish lips or face, or severe confusion.",
            "Oxygen saturation below the normal range if you have a pulse oximeter."
        ],
    },
    # ممكن تضيفي أمراض أخرى لاحقاً بنفس الشكل:
    # "Migraine": { ... },
    # "Gastritis": { ... },
}

class PredictionResponse(BaseModel):
    predictions: List[PredictionItem]


# ---------- Helper: build feature vector ----------
def build_feature_vector(selected_symptoms: List[str]) -> np.ndarray:
    """
    Convert a list of symptom names into a 1D NumPy array of 0/1
    in the exact order of FEATURE_NAMES.
    """
    selected_set = set(s.lower() for s in selected_symptoms)

    # Binary vector: 1 if symptom is in the selected list, else 0
    values = [
        1 if feature.lower() in selected_set else 0
        for feature in FEATURE_NAMES
    ]

    return np.array(values).reshape(1, -1)  # shape: (1, num_features)


# ---------- Routes ----------

@app.get("/symptoms", response_model=List[str])
def list_symptoms():
    """
    Return all symptom feature names known by the model.
    The frontend (Laravel) can use this to build checkboxes / UI.
    """
    return FEATURE_NAMES


@app.post("/predict", response_model=PredictionResponse)
def predict_disease(request: PredictionRequest):
    """
    Given a list of symptom names, return the top predicted diseases
    with their probabilities.
    """
    if not request.symptoms:
        raise HTTPException(status_code=400, detail="No symptoms provided.")

    # Build input vector
    X = build_feature_vector(request.symptoms)

    # Some models don't implement predict_proba; LogisticRegression does.
    if not hasattr(model, "predict_proba"):
        raise HTTPException(status_code=500, detail="Model does not support probability predictions.")

    # Predict probabilities for each disease class
    probs = model.predict_proba(X)[0]  # shape: (num_classes,)

    # Get top N predictions (e.g., top 5)
    top_n = 5
    top_indices = np.argsort(probs)[-top_n:][::-1]

    classes = model.classes_
    predictions = []
    for i in top_indices:
        disease_name = str(classes[i])
        base_item = {
            "disease": disease_name,
            "probability": float(probs[i]),
        }
        extra = TREATMENTS.get(disease_name, {})
        predictions.append(PredictionItem(
            **base_item,
            home_care=extra.get("home_care"),
            when_to_see_doctor=extra.get("when_to_see_doctor"),
        ))

    return PredictionResponse(predictions=predictions)

@app.get("/")
def root():
    return {
        "message": "Medicate-AI Symptom Diagnosis API is running.",
        "endpoints": ["/symptoms", "/predict"],
    }
