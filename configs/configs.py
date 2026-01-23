from dataclasses import dataclass, field
import os


@dataclass(init=False, frozen=True)
class SparkConfig:
    spark_master_url: str = "local[2]"
    spark_warehouse_dir: str = "/tmp/spark-warehouse"


@dataclass(init=False, frozen=True)
class PathsConfig:
    raw_data_path:           str = "data/household_power_consumption.txt.gz"
    preprocessing_data_path: str = "data/preprocessing/"
    features_data_path:      str = "data/features/"
    
    model_path:              str = "models/"

    host_data_dir:           str = os.getenv("HOST_DATA_DIR")
    host_models_dir:         str = os.getenv("HOST_MODELS_DIR")


@dataclass(init=False, frozen=True)
class FeatureConfig:
    target_col: str = "Global_active_power"
    lags: tuple = (60, 61, 62)


class ModelConfig:
    model_name: str = "alpha"
    split_ratio: float = 0.8
    hyperparameters: dict = {
        "n_estimators": 1000,
        "learning_rate": 0.01,
        "max_depth": 10,
        "n_jobs": -1,
        "random_state": 42,
    }
