from pyspark.sql import SparkSession, DataFrame as SparkDataFrame
import pyspark.sql.functions as F
import pandas as pd
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from configs.configs import PathsConfig, FeatureConfig


def load_raw_data(spark: SparkSession) -> SparkDataFrame:
    schema = StructType([
        StructField("Date", StringType()),
        StructField("Time", StringType()),
        StructField("Global_active_power", DoubleType()),
        StructField("Global_reactive_power", DoubleType()),
        StructField("Voltage", DoubleType()),
        StructField("Global_intensity", DoubleType()),
        StructField("Sub_metering_1", DoubleType()),
        StructField("Sub_metering_2", DoubleType()),
        StructField("Sub_metering_3", DoubleType()),
    ])
    return spark.read.csv(PathsConfig.raw_data_path, header=True, sep=";", schema=schema)


def preprocess_data(data, mode: str):
    if mode == "train":
        return _preprocess_train(data)
    elif mode == "inference":
        return _preprocess_inference(data)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _make_datetime_train(df: SparkDataFrame) -> SparkDataFrame:
    full_date_string = F.concat_ws(" ", F.col("Date"), F.col("Time"))
    datetime = F.to_timestamp(full_date_string, "d/M/y H:m:s")
    
    df = df.withColumn("Datetime", datetime)
    return df.drop("Date", "Time")


def _preprocess_train(data: SparkDataFrame) -> SparkDataFrame:
    data = data.na.drop()
    data = _make_datetime_train(data)
    data = data.select("Datetime", FeatureConfig.target_col)
    return data


def _make_datetime_inference(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    return df.drop(columns=["Date", "Time"])


def _preprocess_inference(data: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(data)
    df = _make_datetime_inference(df)
    df = df[["Datetime", FeatureConfig.target_col]]
    return df
