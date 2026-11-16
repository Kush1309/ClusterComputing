"""
Model Evaluation Module for PySpark MLlib Models.
Computes R², RMSE, and MAE using RegressionEvaluator, compares models,
and automatically selects the best performing model.
"""

import json
import os
from pathlib import Path
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.ml.evaluation import RegressionEvaluator

try:
    from src.data_preprocessing import TARGET_COL
except ImportError:
    from data_preprocessing import TARGET_COL


def evaluate_predictions(predictions_df: DataFrame, label_col: str = TARGET_COL, pred_col: str = "prediction") -> dict:
    """
    Evaluate regression predictions using PySpark MLlib RegressionEvaluator.
    Returns:
        dict: {'r2': float, 'rmse': float, 'mae': float}
    """
    r2_evaluator = RegressionEvaluator(
        labelCol=label_col,
        predictionCol=pred_col,
        metricName="r2"
    )
    rmse_evaluator = RegressionEvaluator(
        labelCol=label_col,
        predictionCol=pred_col,
        metricName="rmse"
    )
    mae_evaluator = RegressionEvaluator(
        labelCol=label_col,
        predictionCol=pred_col,
        metricName="mae"
    )

    r2 = float(r2_evaluator.evaluate(predictions_df))
    rmse = float(rmse_evaluator.evaluate(predictions_df))
    mae = float(mae_evaluator.evaluate(predictions_df))

    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4)
    }


def compare_models(model_results: dict, outputs_dir: str = None) -> tuple:
    """
    Compare multiple models, build comparison DataFrame, select the best model,
    and persist results to outputs/model_comparison.csv and outputs/evaluation_results.json.
    
    model_results format:
    {
        'Linear Regression': {'r2': ..., 'rmse': ..., 'mae': ...},
        'Decision Tree': {'r2': ..., 'rmse': ..., 'mae': ...},
        'Random Forest': {'r2': ..., 'rmse': ..., 'mae': ...}
    }
    
    Returns:
        tuple: (comparison_df, best_model_name, best_metrics)
    """
    records = []
    for model_name, metrics in model_results.items():
        records.append({
            "Model": model_name,
            "R² Score": metrics["r2"],
            "RMSE": metrics["rmse"],
            "MAE": metrics["mae"]
        })

    comparison_df = pd.DataFrame(records)

    # Sort primarily by highest R² score, secondarily by lowest RMSE
    sorted_df = comparison_df.sort_values(by=["R² Score", "RMSE"], ascending=[False, True]).reset_index(drop=True)
    best_model_name = sorted_df.iloc[0]["Model"]
    best_metrics = model_results[best_model_name]

    if outputs_dir is None:
        outputs_dir = Path(__file__).resolve().parent.parent / "outputs"
    else:
        outputs_dir = Path(outputs_dir)

    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV comparison
    csv_path = outputs_dir / "model_comparison.csv"
    sorted_df.to_csv(csv_path, index=False)

    # Save JSON summary
    json_path = outputs_dir / "evaluation_results.json"
    full_output = {
        "models": model_results,
        "best_model": best_model_name,
        "best_metrics": best_metrics,
        "ranking": sorted_df.to_dict(orient="records"),
        "evaluation_notes": {
            "r2_definition": "Coefficient of Determination (proportion of variance explained by model)",
            "rmse_definition": "Root Mean Squared Error (standard deviation of residuals in exam score units)",
            "mae_definition": "Mean Absolute Error (average magnitude of score forecast errors)",
            "metric_type": "Regression Metrics (R² is not classification accuracy)"
        }
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=4)

    return sorted_df, best_model_name, best_metrics


def load_saved_evaluation(outputs_dir: str = None) -> dict:
    """
    Load persisted evaluation results if available.
    """
    if outputs_dir is None:
        outputs_dir = Path(__file__).resolve().parent.parent / "outputs"
    else:
        outputs_dir = Path(outputs_dir)

    json_path = outputs_dir / "evaluation_results.json"
    csv_path = outputs_dir / "model_comparison.csv"

    if json_path.exists() and csv_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.read_csv(csv_path)
        return {
            "data": data,
            "df": df,
            "best_model": data.get("best_model"),
            "best_metrics": data.get("best_metrics")
        }
    return None
