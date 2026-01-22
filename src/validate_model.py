import json
import os
import sys
import joblib
from configs.configs import PathsConfig, ModelConfig

def validate():
    metrics_path = os.path.join(PathsConfig.model_path, "metrics.json")
    model_path = os.path.join(PathsConfig.model_path, f"{ModelConfig.model_name}.pkl")
    
    if not os.path.exists(metrics_path) or not os.path.exists(model_path):
        print("Metrics or Model file missing.")
        sys.exit(1)
    try:
        _ = joblib.load(model_path)
        print(f"{model_path} loaded successfully.")
    except Exception as e:
        print(f"Model corrupt or unloadable. Error: {e}")
        sys.exit(1)

    with open(metrics_path, "r") as f:
        metrics = json.load(f)
        
    model_r2 = metrics.get("model_r2", -float('inf'))
    baseline_r2 = metrics.get("baseline_r2", 0.0)
    model_mae = metrics.get("model_mae", float('inf'))
    baseline_mae = metrics.get("baseline_mae", float('inf'))

    if model_r2 < baseline_r2: 
        print("Model R2 is worse than baseline.")
        sys.exit(1)

    if model_mae > baseline_mae:
        print("Model MAE is worse than baseline.")
        sys.exit(1)

    print("Validation passed.")

if __name__ == "__main__":
    validate()
