import pytest
import pandas as pd
from unittest.mock import MagicMock
from src.model import Model


@pytest.fixture
def mock_estimators():
    mock_xgb = MagicMock()
    mock_lr = MagicMock()
    model = Model(estimator=mock_xgb, baseline_estimator=mock_lr)
    return model, mock_xgb, mock_lr


def test_get_X_y(mock_estimators):
    model, mock_xgb, mock_lr = mock_estimators
    
    df = pd.DataFrame({
        "Datetime": ["2023-01-01"],
        "Global_active_power": [10.0],
        "feature1": [1.0]
    })
    
    X, y = model._get_X_y(df)
    
    assert list(X.columns) == ["feature1"]
    assert y.name == "Global_active_power"
    assert len(X) == 1
    assert len(y) == 1


def test_predict(mock_estimators):
    model, mock_xgb, mock_lr = mock_estimators
    mock_xgb.predict.return_value = [42.0]
    
    df = pd.DataFrame({
        "Datetime": ["2023-01-01"],
        "feature": [1.0],
    })
    
    preds = model.predict(df)
    
    assert preds == [42.0]
