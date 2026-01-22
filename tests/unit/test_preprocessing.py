import pytest
import pandas as pd
from datetime import datetime
from src.preprocessing import preprocess_data
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType
from pandas.testing import assert_frame_equal
from pyspark.testing.utils import assertDataFrameEqual


def test_preprocess_data_train(spark_fixture):

    input_data = [
        ("16/12/2006", "17:24:00", 4.216, 234.0),
        ("16/12/2006", "17:25:00", 5.360, 235.0),
    ]
    input_schema = StructType([
        StructField("Date", StringType(), True),
        StructField("Time", StringType(), True),
        StructField("Global_active_power", DoubleType(), True),
        StructField("Voltage", DoubleType(), True)
    ])
    input_df = spark_fixture.createDataFrame(input_data, schema=input_schema)

    output_df = preprocess_data(input_df, mode="train")
    
    expected_data = [
        (datetime(2006, 12, 16, 17, 24, 0), 4.216),
        (datetime(2006, 12, 16, 17, 25, 0), 5.360),
    ]
    expected_schema = StructType([
        StructField("Datetime", TimestampType(), True),
        StructField("Global_active_power", DoubleType(), True)
    ])
    expected_df = spark_fixture.createDataFrame(expected_data, schema=expected_schema)

    assertDataFrameEqual(output_df, expected_df)


def test_preprocess_data_inference():
    
    input_data = [
        {"Date": "16/12/2006", "Time": "17:24:00", "Global_active_power": 4.216, "Voltage": 234.0},
        {"Date": "16/12/2006", "Time": "17:25:00", "Global_active_power": 5.360, "Voltage": 235.0},
    ]

    output_df = preprocess_data(input_data, mode="inference")
    
    expected_data = {
        "Datetime": [datetime(2006, 12, 16, 17, 24, 0), datetime(2006, 12, 16, 17, 25, 0)],
        "Global_active_power": [4.216, 5.360]
    }
    expected_df = pd.DataFrame(expected_data)

    assert_frame_equal(output_df, expected_df)
