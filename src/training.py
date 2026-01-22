import joblib
import os
import click
import json

from pyspark.sql import SparkSession

from configs.configs import PathsConfig, ModelConfig, SparkConfig
from src.preprocessing import preprocess_data, load_raw_data
from src.features import generate_features
from src.model import Model


@click.command()
@click.option("--preprocess", is_flag=True)
@click.option("--features",   is_flag=True)
@click.option("--training",   is_flag=True)
def train(preprocess: bool, features: bool, training: bool): # pragma: no cover
    spark = SparkSession.builder \
        .master(SparkConfig.spark_master_url) \
        .config("spark.sql.warehouse.dir", SparkConfig.spark_warehouse_dir) \
        .getOrCreate()

    if preprocess:
        raw_data = load_raw_data(spark)
        data = preprocess_data(raw_data, mode="train")
        data.write.parquet(PathsConfig.preprocessing_data_path, mode="overwrite")
    
    if features:
        data = spark.read.parquet(PathsConfig.preprocessing_data_path)
        data = generate_features(data, mode="train")
        data.write.parquet(PathsConfig.features_data_path, mode="overwrite")
    
    if training:
        data = spark.read.parquet(PathsConfig.features_data_path).orderBy("Datetime").toPandas()

        split_idx = int(len(data) * ModelConfig.split_ratio)
        train_data, test_data = data.iloc[:split_idx], data.iloc[split_idx:]

        model = Model()
        model.train_model(train_data)
        scores = model.test_model(test_data)

        os.makedirs(PathsConfig.model_path, exist_ok=True)
        model_path = os.path.join(PathsConfig.model_path, f"{ModelConfig.model_name}.pkl")
        joblib.dump(model, model_path)
        
        metrics_path = os.path.join(PathsConfig.model_path, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(scores, f)


if __name__ == "__main__": # pragma: no cover
    train()
