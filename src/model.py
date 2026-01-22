from dataclasses import dataclass, field
from typing import Dict
import xgboost as xgb
import pandas as pd
from configs.configs import FeatureConfig, ModelConfig
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression


@dataclass
class Model:
    estimator: xgb.XGBRegressor = field(default_factory=lambda: xgb.XGBRegressor(**ModelConfig.hyperparameters))
    baseline_estimator: LinearRegression = field(default_factory=lambda: LinearRegression())

    def _get_X_y(self, data: pd.DataFrame):
        target = FeatureConfig.target_col
        features = [c for c in data.columns if c not in ["Datetime", target]]
        y = data[target] if target in data.columns else None
        return data[features], y

    def train_model(self, data: pd.DataFrame) -> None:
        X, y = self._get_X_y(data)
        
        self.estimator.fit(X, y)
        self.baseline_estimator.fit(X, y)
        
        print("Model training completed.")

    def test_model(self, data: pd.DataFrame) -> Dict[str, float]:
        X, y = self._get_X_y(data)
        
        y_pred = self.estimator.predict(X)
        y_base = self.baseline_estimator.predict(X)
        
        scores = {
            "model_r2": r2_score(y, y_pred),
            "model_mae": mean_absolute_error(y, y_pred),
            
            "baseline_r2": r2_score(y, y_base),
            "baseline_mae": mean_absolute_error(y, y_base),
        }

        return scores

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        X, _ = self._get_X_y(data)
        return self.estimator.predict(X)
