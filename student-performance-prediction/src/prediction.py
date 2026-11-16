"""
Student Score Prediction Module using trained PySpark MLlib Pipeline Models.
Validates student input, constructs PySpark DataFrames, executes inference,
categorizes academic performance, and benchmarks against dataset norms.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
from pyspark.sql.types import (
    StructType,
    StructField,
    DoubleType,
    StringType,
    IntegerType
)

try:
    from src.spark_session import get_spark_session
    from src.train_models import load_best_model, MODEL_DIRS
except ImportError:
    from spark_session import get_spark_session
    from train_models import load_best_model, MODEL_DIRS

# Global cache for loaded PipelineModels to avoid reloading on repeated predictions
_MODEL_CACHE = {}


def get_student_input_schema():
    """Returns PySpark schema matching training data feature definitions."""
    return StructType([
        StructField("study_hours_per_day", DoubleType(), False),
        StructField("attendance_percentage", DoubleType(), False),
        StructField("mental_health_rating", DoubleType(), False),
        StructField("sleep_hours", DoubleType(), False),
        StructField("part_time_job", StringType(), False),
    ])


def validate_student_input(
    study_hours: float,
    attendance: float,
    mental_health: int,
    sleep_hours: float,
    part_time_job: str
) -> Tuple[bool, str]:
    """
    Validate user inputs against realistic educational bounds.
    """
    if not (0.0 <= study_hours <= 12.0):
        return False, "Daily study hours must be between 0.0 and 12.0 hours."
    if not (0.0 <= attendance <= 100.0):
        return False, "Attendance percentage must be between 0.0% and 100.0%."
    if not (1 <= mental_health <= 10):
        return False, "Mental health rating must be an integer between 1 and 10."
    if not (0.0 <= sleep_hours <= 12.0):
        return False, "Sleep hours must be between 0.0 and 12.0 hours."
    if part_time_job not in ["Yes", "No"]:
        return False, "Part-time job must be either 'Yes' or 'No'."
    return True, ""


def categorize_performance(score: float) -> Tuple[str, str, str]:
    """
    Categorize predicted exam score into syllabus performance tiers.
    Returns: (Category, Badge Color, Actionable Recommendation)
    """
    if score >= 85.0:
        return (
            "Excellent",
            "#10B981", # Emerald
            "Outstanding academic trajectory! Maintain consistent revision, explore advanced topics, and mentor peers."
        )
    elif score >= 70.0:
        return (
            "Good",
            "#3B82F6", # Blue
            "Solid performance above benchmark. Increasing focused study sessions by 1-2 hours could elevate to Excellent."
        )
    elif score >= 50.0:
        return (
            "Average",
            "#F59E0B", # Amber
            "Passing threshold maintained. Focus on boosting attendance and maintaining regular sleep schedules to avoid burnout."
        )
    else:
        return (
            "Needs Improvement",
            "#EF4444", # Red
            "Academic intervention recommended. Prioritize attending all lectures, seek tutoring, and establish daily structured study habits."
        )


def predict_exam_score(
    study_hours: float,
    attendance: float,
    mental_health: int,
    sleep_hours: float,
    part_time_job: str,
    selected_model_name: str = None,
    dataset_mean_score: float = 70.51
) -> Dict[str, Any]:
    """
    Predict single student's exam score using trained PySpark MLlib PipelineModel.
    """
    # 1. Validate inputs
    is_valid, error_msg = validate_student_input(
        study_hours, attendance, mental_health, sleep_hours, part_time_job
    )
    if not is_valid:
        raise ValueError(error_msg)

    # 2. Get SparkSession
    spark = get_spark_session()

    # 3. Model Retrieval / Caching
    global _MODEL_CACHE
    base_proj_dir = Path(__file__).resolve().parent.parent

    if selected_model_name is None:
        if "best" not in _MODEL_CACHE:
            loaded_model, best_name, metrics = load_best_model()
            _MODEL_CACHE["best"] = (loaded_model, best_name, metrics)
        model, model_name, metrics = _MODEL_CACHE["best"]
    else:
        if selected_model_name not in _MODEL_CACHE:
            sub_dir = MODEL_DIRS.get(selected_model_name, "linear_regression")
            model_path = str((base_proj_dir / "models" / sub_dir).resolve()).replace("\\", "/")
            from pyspark.ml import PipelineModel
            loaded_model = PipelineModel.load(model_path)
            _MODEL_CACHE[selected_model_name] = (loaded_model, selected_model_name, {})
        model, model_name, metrics = _MODEL_CACHE[selected_model_name]

    # 4. Construct single-row PySpark DataFrame
    schema = get_student_input_schema()
    input_data = [(
        float(study_hours),
        float(attendance),
        float(mental_health),
        float(sleep_hours),
        str(part_time_job)
    )]
    input_df = spark.createDataFrame(input_data, schema=schema)

    # 5. Transform through Spark Pipeline
    transformed_df = model.transform(input_df)
    raw_pred = transformed_df.select("prediction").collect()[0]["prediction"]

    # 6. Clip predicted score to realistic academic range [0.0, 100.0]
    final_score = round(max(0.0, min(100.0, float(raw_pred))), 1)

    # 7. Category & Comparison
    category, badge_color, recommendation = categorize_performance(final_score)
    delta_avg = round(final_score - dataset_mean_score, 1)

    return {
        "predicted_score": final_score,
        "model_name": model_name,
        "category": category,
        "badge_color": badge_color,
        "recommendation": recommendation,
        "dataset_mean_score": dataset_mean_score,
        "delta_vs_average": delta_avg,
        "inputs": {
            "study_hours_per_day": study_hours,
            "attendance_percentage": attendance,
            "mental_health_rating": mental_health,
            "sleep_hours": sleep_hours,
            "part_time_job": part_time_job
        }
    }


if __name__ == "__main__":
    result = predict_exam_score(
        study_hours=5.5,
        attendance=92.0,
        mental_health=8,
        sleep_hours=7.5,
        part_time_job="No"
    )
    print("\n--- Spark MLlib Prediction Test ---")
    print(f"Model Used: {result['model_name']}")
    print(f"Predicted Score: {result['predicted_score']} / 100")
    print(f"Category: {result['category']}")
    print(f"Delta vs Avg: {result['delta_vs_average']:+0.1f} pts")
    print(f"Recommendation: {result['recommendation']}")
