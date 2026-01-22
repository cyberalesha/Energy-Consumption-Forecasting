import os
import sys
import pytest
from pyspark.sql import SparkSession
from configs.configs import SparkConfig


@pytest.fixture
def spark_fixture():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    spark = SparkSession.builder.master(SparkConfig.spark_master_url).getOrCreate()
    yield spark
