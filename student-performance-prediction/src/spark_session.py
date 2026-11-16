"""
SparkSession Management Module for Student Performance Prediction Project.
Configures PySpark local environment, Hadoop binaries on Windows, and session lifecycle.
"""

import os
import sys
from pathlib import Path
from pyspark.sql import SparkSession

_SPARK_INSTANCE = None

def init_environment():
    """Configure system environment variables for PySpark on local machine."""
    current_python = sys.executable
    os.environ["PYSPARK_PYTHON"] = current_python
    os.environ["PYSPARK_DRIVER_PYTHON"] = current_python

    # Configure HADOOP_HOME for Windows compatibility
    base_dirs = [
        Path(__file__).resolve().parent.parent / "hadoop",
        Path.cwd() / "student-performance-prediction" / "hadoop",
        Path.cwd() / "hadoop",
        Path(os.environ.get("HADOOP_HOME", ""))
    ]

    for p in base_dirs:
        bin_dir = p / "bin"
        if (bin_dir / "winutils.exe").exists():
            hadoop_path = str(p.resolve())
            os.environ["HADOOP_HOME"] = hadoop_path
            current_path = os.environ.get("PATH", "")
            if str(bin_dir) not in current_path:
                os.environ["PATH"] = f"{bin_dir};{current_path}"
            break


def get_spark_session(app_name="StudentPerformancePrediction"):
    """
    Get or create an optimized PySpark SparkSession.
    Configured for smooth local execution on 8GB RAM laptops.
    """
    global _SPARK_INSTANCE
    init_environment()

    # If active session exists, return it
    active_session = SparkSession.getActiveSession()
    if active_session is not None and not active_session._sc._jsc.sc().isStopped():
        _SPARK_INSTANCE = active_session
        return _SPARK_INSTANCE

    if _SPARK_INSTANCE is not None:
        try:
            if not _SPARK_INSTANCE._sc._jsc.sc().isStopped():
                return _SPARK_INSTANCE
        except Exception:
            _SPARK_INSTANCE = None

    builder = (
        SparkSession.builder
        .master("local[*]")
        .appName(app_name)
        .config("spark.driver.memory", "2g")
        .config("spark.executor.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.python.worker.faulthandler.enabled", "true")
    )

    _SPARK_INSTANCE = builder.getOrCreate()
    _SPARK_INSTANCE.sparkContext.setLogLevel("WARN")
    return _SPARK_INSTANCE


def stop_spark_session():
    """Safely stop the active SparkSession."""
    global _SPARK_INSTANCE
    if _SPARK_INSTANCE is not None:
        try:
            _SPARK_INSTANCE.stop()
        except Exception:
            pass
        _SPARK_INSTANCE = None


if __name__ == "__main__":
    spark = get_spark_session()
    print(f"SparkSession successfully initialized! Version: {spark.version}")
    test_df = spark.createDataFrame([(1, "Success")], ["id", "status"])
    test_df.show()
    stop_spark_session()
