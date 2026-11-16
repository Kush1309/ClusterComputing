"""
Data Preprocessing Module for Student Performance Prediction.
Implements PySpark MLlib preprocessing: StringIndexer, OneHotEncoder, VectorAssembler,
and train/test splitting with data leakage prevention.
"""

import os
from pathlib import Path
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler

try:
    from src.spark_session import get_spark_session
except ImportError:
    from spark_session import get_spark_session

# Canonical features expected by the project specification
FEATURE_COLS_NUMERIC = [
    "study_hours_per_day",
    "attendance_percentage",
    "mental_health_rating",
    "sleep_hours",
]
FEATURE_COL_CATEGORICAL = "part_time_job"
TARGET_COL = "exam_score"


def load_dataset(spark, csv_path: str = None) -> DataFrame:
    """
    Load student dataset from CSV into a PySpark DataFrame with schema inference.
    """
    if csv_path is None or not os.path.exists(csv_path):
        candidates = [
            Path(__file__).resolve().parent.parent / "data" / "student_performance.csv",
            Path.cwd() / "student-performance-prediction" / "data" / "student_performance.csv",
            Path.cwd() / "data" / "student_performance.csv",
            Path.cwd() / "student_habits_performance.csv",
        ]
        for c in candidates:
            if c.exists():
                csv_path = str(c.resolve())
                break

    if csv_path is None or not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset CSV not found at {csv_path}")

    # Normalize path for Spark
    norm_path = Path(csv_path).resolve().as_posix()
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(norm_path)
    )
    return df


def inspect_dataset_info(df: DataFrame) -> dict:
    """
    Compute dataset summary statistics and column null counts using PySpark.
    """
    total_records = df.count()
    columns = df.columns
    dtypes = dict(df.dtypes)

    # Check missing values per column
    null_exprs = [
        F.count(
            F.when(
                F.col(c).isNull() | F.isnan(c) if dtypes[c] in ["double", "float"] else F.col(c).isNull(),
                c
            )
        ).alias(c)
        for c in columns
    ]
    null_counts_row = df.select(null_exprs).collect()[0].asDict()

    return {
        "total_records": total_records,
        "total_columns": len(columns),
        "columns": columns,
        "dtypes": dtypes,
        "null_counts": null_counts_row,
    }


def clean_dataset(df: DataFrame) -> DataFrame:
    """
    Clean dataset:
    - Remove duplicate records
    - Handle missing values (impute numeric with mean, categorical with mode)
    - Cast expected numeric types explicitly
    """
    # 1. Deduplicate
    cleaned_df = df.dropDuplicates()

    # 2. Verify target is non-null
    cleaned_df = cleaned_df.filter(F.col(TARGET_COL).isNotNull())

    # 3. Handle missing values for numerical features
    for col_name in FEATURE_COLS_NUMERIC + [TARGET_COL]:
        if col_name in cleaned_df.columns:
            cleaned_df = cleaned_df.withColumn(col_name, F.col(col_name).cast(DoubleType()))
            mean_val = cleaned_df.select(F.mean(F.col(col_name))).collect()[0][0]
            if mean_val is not None:
                cleaned_df = cleaned_df.na.fill({col_name: float(mean_val)})

    # 4. Handle categorical column missing values
    if FEATURE_COL_CATEGORICAL in cleaned_df.columns:
        cleaned_df = cleaned_df.na.fill({FEATURE_COL_CATEGORICAL: "No"})

    return cleaned_df


def get_preprocessing_stages():
    """
    Build PySpark MLlib preprocessing stages:
    - StringIndexer for part_time_job
    - OneHotEncoder for indexed categorical feature
    - VectorAssembler to combine numeric and encoded features
    
    Returns:
        tuple: (stages_list, feature_assembler_output_name)
    """
    # 1. StringIndexer converts string 'Yes'/'No' to numeric indices
    indexer = StringIndexer(
        inputCol=FEATURE_COL_CATEGORICAL,
        outputCol="part_time_idx",
        handleInvalid="keep"
    )

    # 2. OneHotEncoder maps categorical feature to binary vectors
    encoder = OneHotEncoder(
        inputCol="part_time_idx",
        outputCol="part_time_vec"
    )

    # 3. VectorAssembler merges all feature columns into a single vector
    assembler_inputs = FEATURE_COLS_NUMERIC + ["part_time_vec"]
    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="features",
        handleInvalid="skip"
    )

    stages = [indexer, encoder, assembler]
    return stages, "features"


def split_data(df: DataFrame, train_ratio: float = 0.8, seed: int = 42):
    """
    Split dataset into training and testing sets.
    Default: 80% train, 20% test.
    """
    train_df, test_df = df.randomSplit([train_ratio, 1.0 - train_ratio], seed=seed)
    return train_df, test_df


if __name__ == "__main__":
    spark = get_spark_session()
    df = load_dataset(spark)
    print(f"Loaded dataset rows: {df.count()}")
    info = inspect_dataset_info(df)
    print("Null counts:", info["null_counts"])
    cleaned = clean_dataset(df)
    train_df, test_df = split_data(cleaned)
    print(f"Train rows: {train_df.count()}, Test rows: {test_df.count()}")
    stages, feat_col = get_preprocessing_stages()
    print(f"Preprocessing stages ready: {[s.__class__.__name__ for s in stages]}")
    spark.stop()
