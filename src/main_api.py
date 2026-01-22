from fastapi import FastAPI, HTTPException
import joblib
import os
import time
from typing import List, Dict, Any
from prometheus_client import make_asgi_app, Counter, Histogram

from configs.configs import PathsConfig, ModelConfig
from src.preprocessing import preprocess_data
from src.features import generate_features

app = FastAPI()

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

predictions = Counter("energy_forecast_predictions_total", "Total number of predictions")
request_latency = Histogram("energy_forecast_request_latency_seconds", "Request latency in seconds")
schema_validation_failures = Counter("energy_forecast_schema_validation_failures_total", "Count of schema validation failures")
prediction_value = Histogram("energy_forecast_prediction_value", "Distribution of predicted energy values")

model_path = os.path.join(PathsConfig.model_path, f"{ModelConfig.model_name}.pkl")
model = None

@app.on_event("startup")
def load_model():
    global model
    try:
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print(f"Model loaded from {model_path}")
        else:
            print(f"Warning: Model not found at {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/predict")
def predict(data: List[Dict[str, Any]]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        with request_latency.time():
            processed_df = preprocess_data(data, mode="inference")
            features_df = generate_features(processed_df, mode="inference")
            prediction = model.predict(features_df)
            
            value = float(prediction[0])
            predictions.inc()
            prediction_value.observe(value)
            
            return {
                "prediction": value, 
                "prediction_time": str(features_df["Datetime"].iloc[0])
            }
    except Exception as e:
        schema_validation_failures.inc()
        raise e

@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_loaded": True}

@app.post("/reload")
def reload_model():
    load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "model reloaded successfully", "path": model_path}
