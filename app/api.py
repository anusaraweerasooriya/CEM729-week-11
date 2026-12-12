from pathlib import Path

from fastapi import FastAPI
import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"

app = FastAPI(title="House Price Prediction API")
model = joblib.load(MODEL_PATH)

# Order the model was trained on (California Housing columns)
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


@app.get("/")
def root():
    return {"message": "House Price Prediction API. POST features to /predict.", "features": FEATURES}


@app.post("/predict")
def predict(features: dict):
    # Read values by name so the order of keys in the request does not matter
    x = np.array([[float(features[f]) for f in FEATURES]]).reshape(1, -1)
    prediction = model.predict(x)[0]
    return {"predicted_price": float(prediction * 100000)}
