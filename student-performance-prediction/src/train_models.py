"""
Model Training Module for PySpark MLlib Regressors.
Trains Linear Regression, Decision Tree Regression, and Random Forest Regression.
Persists trained PipelineModels and generates test-set predictions.
"""

import json
import os
import shutil
from pathlib import Path
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.regression import LinearRegression, DecisionTreeRegressor, RandomForestRegressor

try:
    from src.spark_session import get_spark_session
    from src.data_preprocessing import (
        load_dataset,
        clean_dataset,
        split_data,
        get_preprocessing_stages,
        TARGET_COL,
        FEATURE_COLS_NUMERIC,
    )
    from src.model_evaluation import evaluate_predictions, compare_models
except ImportError:
    from spark_session import get_spark_session
    from data_preprocessing import (
        load_dataset,
        clean_dataset,
        split_data,
        get_preprocessing_stages,
        TARGET_COL,
        FEATURE_COLS_NUMERIC,
    )
    from model_evaluation import evaluate_predictions, compare_models


# Model Directory Mapping
MODEL_DIRS = {
    "Linear Regression": "linear_regression",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest"
}


def build_models():
    """
    Instantiate the 3 PySpark MLlib regression estimators with tuned hyperparameters.
    """
    lr = LinearRegression(
        featuresCol="features",
        labelCol=TARGET_COL,
        maxIter=100,
        regParam=0.01,
        elasticNetParam=0.0
    )

    dt = DecisionTreeRegressor(
        featuresCol="features",
        labelCol=TARGET_COL,
        maxDepth=6,
        seed=42
    )

    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol=TARGET_COL,
        numTrees=40,
        maxDepth=7,
        seed=42
    )

    return {
        "Linear Regression": lr,
        "Decision Tree": dt,
        "Random Forest": rf
    }


def train_and_evaluate_all(csv_path: str = None, models_base_dir: str = None, outputs_dir: str = None):
    """
    End-to-end training and evaluation:
    1. Initialize SparkSession.
    2. Load and clean student dataset.
    3. Train-test split (80/20) with seed 42.
    4. Fit PySpark Pipelines (preventing data leakage).
    5. Evaluate all models on test set (R², RMSE, MAE).
    6. Persist models to disk for reuse.
    7. Save comparison metrics, feature importances, and sample predictions.
    """
    spark = get_spark_session()

    # Paths resolution
    base_proj_dir = Path(__file__).resolve().parent.parent
    if models_base_dir is None:
        models_base_dir = base_proj_dir / "models"
    else:
        models_base_dir = Path(models_base_dir)

    if outputs_dir is None:
        outputs_dir = base_proj_dir / "outputs"
    else:
        outputs_dir = Path(outputs_dir)

    models_base_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading and cleaning dataset with PySpark...")
    raw_df = load_dataset(spark, csv_path)
    cleaned_df = clean_dataset(raw_df)
    total_count = cleaned_df.count()
    print(f"      Total records ready for training: {total_count}")

    print("[2/5] Splitting dataset into 80% train and 20% test...")
    train_df, test_df = split_data(cleaned_df, train_ratio=0.8, seed=42)
    train_count = train_df.count()
    test_count = test_df.count()
    print(f"      Training records: {train_count}, Testing records: {test_count}")

    models_dict = build_models()
    evaluation_results = {}
    fitted_models = {}
    predictions_map = {}
    feature_names = FEATURE_COLS_NUMERIC + ["part_time_job_encoded"]
    feature_importances_dict = {}

    print("[3/5] Fitting PySpark MLlib models and saving pipelines...")
    for model_name, estimator in models_dict.items():
        print(f"      --> Training {model_name}...")
        prep_stages, _ = get_preprocessing_stages()
        pipeline = Pipeline(stages=prep_stages + [estimator])
        
        # Fit on training data ONLY to prevent data leakage
        fitted_model = pipeline.fit(train_df)
        fitted_models[model_name] = fitted_model

        # Save model pipeline
        sub_dir = models_base_dir / MODEL_DIRS[model_name]
        save_path = str(sub_dir.resolve()).replace("\\", "/")
        try:
            fitted_model.write().overwrite().save(save_path)
            print(f"          Saved to: {save_path}")
        except Exception as e:
            print(f"          Model write warning: {e}")

        # Predict on test set
        test_predictions = fitted_model.transform(test_df)
        predictions_map[model_name] = test_predictions

        # Evaluate performance
        metrics = evaluate_predictions(test_predictions, label_col=TARGET_COL, pred_col="prediction")
        evaluation_results[model_name] = metrics
        print(f"          Metrics: R²={metrics['r2']}, RMSE={metrics['rmse']}, MAE={metrics['mae']}")

        # Extract model-specific feature importances or coefficients
        try:
            trained_estimator = fitted_model.stages[-1]
            if hasattr(trained_estimator, "featureImportances"):
                importances = [float(val) for val in trained_estimator.featureImportances.toArray()]
                feature_importances_dict[model_name] = dict(zip(feature_names, importances))
            elif hasattr(trained_estimator, "coefficients"):
                coeffs = [float(val) for val in trained_estimator.coefficients.toArray()]
                feature_importances_dict[model_name] = {
                    "coefficients": dict(zip(feature_names, coeffs)),
                    "intercept": float(trained_estimator.intercept)
                }
        except Exception as err:
            print(f"          Feature importance extraction note: {err}")

    # Persist feature importances
    fi_path = outputs_dir / "feature_importances.json"
    with open(fi_path, "w", encoding="utf-8") as f:
        json.dump(feature_importances_dict, f, indent=4)

    print("[4/5] Comparing models and auto-selecting the best model...")
    comparison_df, best_model_name, best_metrics = compare_models(evaluation_results, str(outputs_dir))
    print(f"      Best Model Selected: {best_model_name}")
    print(f"      Best Model Metrics: R²={best_metrics['r2']}, RMSE={best_metrics['rmse']}, MAE={best_metrics['mae']}")

    print("[5/5] Exporting sample test predictions for interactive dashboard...")
    # Select sample from best model predictions for visualization
    best_preds_df = predictions_map[best_model_name]
    sample_pd = (
        best_preds_df
        .select(
            "study_hours_per_day",
            "attendance_percentage",
            "mental_health_rating",
            "sleep_hours",
            "part_time_job",
            TARGET_COL,
            "prediction"
        )
        .limit(1000)
        .toPandas()
    )
    sample_pd["residual"] = sample_pd["prediction"] - sample_pd[TARGET_COL]
    sample_pd.to_csv(outputs_dir / "sample_predictions.csv", index=False)

    print("PySpark MLlib Training & Evaluation pipeline completed successfully!")
    return {
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "best_metrics": best_metrics,
        "evaluation_results": evaluation_results,
        "feature_importances": feature_importances_dict,
        "train_count": train_count,
        "test_count": test_count,
    }


def load_best_model(models_base_dir: str = None, outputs_dir: str = None):
    """
    Load the automatically selected best PySpark PipelineModel from disk.
    """
    base_proj_dir = Path(__file__).resolve().parent.parent
    if outputs_dir is None:
        outputs_dir = base_proj_dir / "outputs"
    else:
        outputs_dir = Path(outputs_dir)

    json_path = outputs_dir / "evaluation_results.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Evaluation results not found at {json_path}. Please train models first.")

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    best_model_name = meta["best_model"]
    sub_dir_name = MODEL_DIRS.get(best_model_name, "random_forest")

    if models_base_dir is None:
        model_path = base_proj_dir / "models" / sub_dir_name
    else:
        model_path = Path(models_base_dir) / sub_dir_name

    norm_path = str(model_path.resolve()).replace("\\", "/")
    loaded_model = PipelineModel.load(norm_path)
    return loaded_model, best_model_name, meta["best_metrics"]


if __name__ == "__main__":
    train_and_evaluate_all()
