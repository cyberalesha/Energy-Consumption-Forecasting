import pytest
import os
import json
import joblib
import tempfile
from unittest import mock
import src.validate_model as validate_model
from dataclasses import dataclass

@dataclass
class MockPathsConfig:
    model_path: str

@dataclass
class MockModelConfig:
    model_name: str = "test_model"

def test_validate_success():
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "test_model.pkl")
        joblib.dump("dummy_model", model_path)
        
        metrics_path = os.path.join(tmpdir, "metrics.json")
        metrics = {
            "model_r2": 0.9,
            "baseline_r2": 0.8,
            "model_mae": 0.1,
            "baseline_mae": 0.2
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)
            
        with mock.patch("src.validate_model.PathsConfig", MockPathsConfig(tmpdir)):
            with mock.patch("src.validate_model.ModelConfig", MockModelConfig()):
                validate_model.validate()

def test_validate_failure_r2():
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "test_model.pkl")
        joblib.dump("dummy_model", model_path)
        
        metrics_path = os.path.join(tmpdir, "metrics.json")
        metrics = {
            "model_r2": 0.7,
            "baseline_r2": 0.8,
            "model_mae": 0.1,
            "baseline_mae": 0.2
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)
            
        with mock.patch("src.validate_model.PathsConfig", MockPathsConfig(tmpdir)):
            with mock.patch("src.validate_model.ModelConfig", MockModelConfig()):
                with pytest.raises(SystemExit) as exc:
                    validate_model.validate()
                assert exc.value.code == 1

def test_validate_failure_mae():
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = os.path.join(tmpdir, "test_model.pkl")
        joblib.dump("dummy_model", model_path)
        
        metrics_path = os.path.join(tmpdir, "metrics.json")
        metrics = {
            "model_r2": 0.9,
            "baseline_r2": 0.8,
            "model_mae": 0.3,
            "baseline_mae": 0.2
        }
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)
            
        with mock.patch("src.validate_model.PathsConfig", MockPathsConfig(tmpdir)):
            with mock.patch("src.validate_model.ModelConfig", MockModelConfig()):
                with pytest.raises(SystemExit) as exc:
                    validate_model.validate()
                assert exc.value.code == 1
