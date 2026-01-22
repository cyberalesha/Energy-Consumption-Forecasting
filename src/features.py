from pyspark.sql import DataFrame as SparkDataFrame
import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql.window import Window

from configs.configs import FeatureConfig


def generate_features(df, mode: str):
    if mode == "train":
        return _features_train(df)
    elif mode == "inference":
        return _features_inference(df)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _add_time_features_train(df: SparkDataFrame) -> SparkDataFrame:

    df = (
        df.withColumn("hour", F.hour("Datetime"))
          .withColumn("day_of_week", F.dayofweek("Datetime"))
          .withColumn("day_of_month", F.dayofmonth("Datetime"))
          .withColumn("month", F.month("Datetime"))
          .withColumn("year", F.year("Datetime"))
    )

    return df


def _add_lag_features_train(df: SparkDataFrame) -> SparkDataFrame:

    target_col  = FeatureConfig.target_col
    lags        = FeatureConfig.lags
    window_spec = Window.partitionBy(F.year("Datetime")).orderBy("Datetime")
    
    for lag in lags:
        col_name = f"{target_col}_lag_{lag}"
        df = df.withColumn(col_name, F.lag(target_col, lag).over(window_spec))
        
    return df.na.drop()


def _features_train(df: SparkDataFrame) -> SparkDataFrame:
    df = _add_lag_features_train(df)
    df = _add_time_features_train(df)
    return df


def _add_time_features_inference(df: pd.DataFrame) -> pd.DataFrame:

    df["hour"] = df["Datetime"].dt.hour
    df["day_of_week"] = df["Datetime"].dt.dayofweek.apply(lambda x: (x + 2) if x < 6 else 1)
    df["day_of_month"] = df["Datetime"].dt.day
    df["month"] = df["Datetime"].dt.month
    df["year"] = df["Datetime"].dt.year
    
    return df


def _add_lag_features_inference(df: pd.DataFrame) -> pd.DataFrame:
    
    target_col = FeatureConfig.target_col
    lags = FeatureConfig.lags
    
    df = df.sort_values("Datetime")
    most_recent_time = df["Datetime"].iloc[-1]
    pred_time = most_recent_time + pd.Timedelta(minutes=lags[0])
    
    result = {"Datetime": pred_time}
    
    df_indexed = df.set_index("Datetime")
    
    for lag in lags:
        lookup_time = pred_time - pd.Timedelta(minutes=lag)
        val = df_indexed.loc[lookup_time, target_col]
        result[f"{target_col}_lag_{lag}"] = val
    
    return pd.DataFrame([result])


def _features_inference(df: pd.DataFrame) -> pd.DataFrame:
    df = _add_lag_features_inference(df)
    df = _add_time_features_inference(df)
    return df
