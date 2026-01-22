import pytest
import pandas as pd
from datetime import datetime
from unittest.mock import patch
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType, IntegerType
from pyspark.testing.utils import assertDataFrameEqual
from pandas.testing import assert_frame_equal
from src.features import generate_features


@patch("src.features.FeatureConfig")
def test_generate_features_train(mock_config, spark_fixture):

    mock_config.lags = (1, 2)
    mock_config.target_col = "Global_active_power"

    input_data = [
        (datetime(2023, 1, 1, 12, 0, 0), 10.0),
        (datetime(2023, 1, 1, 12, 1, 0), 20.0),
        (datetime(2023, 1, 1, 12, 2, 0), 30.0),
        (datetime(2023, 1, 1, 12, 3, 0), 40.0),
    ]
    input_schema = StructType([
        StructField("Datetime", TimestampType(), True),
        StructField("Global_active_power", DoubleType(), True)
    ])
    input_df = spark_fixture.createDataFrame(input_data, schema=input_schema)

    output_df = generate_features(input_df, mode="train")

    expected_data = [
        (datetime(2023, 1, 1, 12, 2, 0), 30.0, 20.0, 10.0, 12, 1, 1, 1, 2023),
        (datetime(2023, 1, 1, 12, 3, 0), 40.0, 30.0, 20.0, 12, 1, 1, 1, 2023)
    ]
    expected_schema = StructType([
        StructField("Datetime", TimestampType(), True),
        StructField("Global_active_power", DoubleType(), True),
        StructField("Global_active_power_lag_1", DoubleType(), True),
        StructField("Global_active_power_lag_2", DoubleType(), True),
        StructField("hour", IntegerType(), True),
        StructField("day_of_week", IntegerType(), True),
        StructField("day_of_month", IntegerType(), True),
        StructField("month", IntegerType(), True),
        StructField("year", IntegerType(), True),
    ])
    expected_df = spark_fixture.createDataFrame(expected_data, schema=expected_schema)

    assertDataFrameEqual(output_df, expected_df)


@patch("src.features.FeatureConfig")
def test_generate_features_inference(mock_config):

    mock_config.lags = (1, 2)
    mock_config.target_col = "Global_active_power"
    
    input_data = pd.DataFrame({
        "Datetime": [
            datetime(2023, 1, 1, 12, 0, 0),
            datetime(2023, 1, 1, 12, 1, 0),
            datetime(2023, 1, 1, 12, 2, 0),
            datetime(2023, 1, 1, 12, 3, 0),
        ],
        "Global_active_power": [10.0, 20.0, 30.0, 40.0]
    })
    
    output_df = generate_features(input_data, mode="inference")
    
    pred_time = datetime(2023, 1, 1, 12, 4, 0)
    
    expected_df = pd.DataFrame([{
        "Datetime": pred_time,
        "Global_active_power_lag_1": 40.0,
        "Global_active_power_lag_2": 30.0,
        "hour": 12,
        "day_of_week": 1,
        "day_of_month": 1,
        "month": 1,
        "year": 2023
    }])

    assert_frame_equal(output_df, expected_df, check_like=True, check_dtype=False)
