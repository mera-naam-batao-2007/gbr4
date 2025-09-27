
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel  # <-- 1. IMPORT BaseModel
import joblib
import os

# --- Pydantic Model ---
# 2. DEFINE the structure of your request body
class PredictionFeatures(BaseModel):
    features: list

# Load model
gbr = joblib.load("gbr.model.pkl")

# API Key
API_KEY = os.getenv("API_KEY", "your-secret-key")

app = FastAPI(title="Crop Yield Prediction API")

@app.get("/")
def root():
    return {"message": "Welcome to Crop Yield Prediction API!"}

@app.post("/predict")
# 3. CHANGE the function to expect the Pydantic model
def predict(payload: PredictionFeatures, x_api_key: str = Header(None)):
    # Check API Key
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Access the features list via payload.features
    prediction = gbr.predict([payload.features])

    return {"prediction": float(prediction[0])}
