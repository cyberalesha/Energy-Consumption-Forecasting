import pytest
import sys
from unittest.mock import MagicMock, patch
from http import HTTPStatus
from fastapi.testclient import TestClient

@pytest.fixture
def api_mocks():
    mocks = {
        "pyspark": MagicMock(),
        "pyspark.sql": MagicMock(),
        "pyspark.sql.functions": MagicMock(),
        "src.preprocessing": MagicMock(),
        "src.features": MagicMock(),
        "joblib": MagicMock(),
    }
    
    with patch.dict(sys.modules, mocks):
        import src.main_api
        from src.main_api import app
        yield mocks, src.main_api, app

@pytest.fixture
def client(api_mocks):
    mocks, main_api_module, app = api_mocks
    return TestClient(app)

def test_reload_success(client, api_mocks):
    mocks, main_api_module, app = api_mocks
    mock_joblib = mocks["joblib"]
    
    mock_model = MagicMock()
    mock_joblib.load.return_value = mock_model
    
    with patch("src.main_api.os.path.exists", return_value=True):
        response = client.post("/reload")
        assert response.status_code == HTTPStatus.OK
        assert main_api_module.model == mock_model

def test_predict_success(client, api_mocks):
    mocks, main_api_module, app = api_mocks
    
    mock_prep = mocks["src.preprocessing"].preprocess_data
    mock_features_gen = mocks["src.features"].generate_features
    
    mock_feats_df = MagicMock()
    mock_feats_df["Datetime"].iloc = ["2023-01-01 12:00:00"]
    mock_features_gen.return_value = mock_feats_df
    
    mock_model = MagicMock()
    mock_model.predict.return_value = [100.0]
    main_api_module.model = mock_model
    
    response = client.post("/predict", json=[{}])
    
    assert response.status_code == 200
    assert response.json() == {"prediction": 100.0, "prediction_time": "2023-01-01 12:00:00"}
    mock_prep.assert_called_once()

def test_health_check(client, api_mocks):
    mocks, main_api_module, app = api_mocks
    
    main_api_module.model = MagicMock()
    assert client.get("/health").status_code == 200
    
    main_api_module.model = None
    assert client.get("/health").status_code == 503
