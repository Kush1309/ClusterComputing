# Student Performance Analysis and Exam Score Prediction Using Apache Spark & PySpark MLlib

**B.Tech Final-Year Academic Project • Syllabus: Spark ML Programming and PySpark**

---

## 1. Project Overview

The **Student Performance Analysis and Exam Score Prediction** platform is an end-to-end Big Data machine learning application built with **Apache Spark** and **PySpark MLlib**. The system ingests student academic and lifestyle data, performs distributed data preprocessing, trains three separate machine learning regression models, evaluates their performance using test-set metrics, automatically identifies the best-performing model, and provides an interactive Streamlit UI for real-time exam score forecasting.

### Key Highlights
- **100% PySpark MLlib Implementation**: Uses native distributed Spark ML algorithms (`LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`), not Scikit-learn replacements.
- **Strict Data Leakage Prevention**: Preprocessing stages (`StringIndexer`, `OneHotEncoder`, `VectorAssembler`) are encapsulated inside a `pyspark.ml.Pipeline` fitted strictly on the 80% training partition.
- **Zero Hardcoded Metrics**: All R², RMSE, and MAE values are dynamically evaluated on an unseen 20% test partition using `RegressionEvaluator`.
- **Automated Model Selection**: Selects the champion model based on highest R² and lowest RMSE.
- **Laptop-Friendly (8GB RAM Compatible)**: Optimized for local Spark execution (`local[*]`) with custom Windows Hadoop FS compatibility (`winutils.exe` and `hadoop.dll` included).
- **Interactive Educational Dashboard**: 7-page modern blue & white Streamlit UI with 11 distinct analytical and model evaluation charts.

---

## 2. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Distributed Big Data Engine** | Apache Spark 4.2.0, PySpark MLlib |
| **Language & Environment** | Python 3.13 / Java 25 (OpenJDK / Oracle JDK) |
| **Data Manipulation & Analysis** | Pandas, NumPy |
| **Data Visualization** | Matplotlib 3.10, Seaborn 0.13 |
| **Web UI & Dashboard** | Streamlit 1.51 |
| **Windows Hadoop Utility** | `winutils.exe` & `hadoop.dll` (Hadoop 3.3.6 compatible) |

---

## 3. Project Directory Architecture

```text
student-performance-prediction/
│
├── app.py                      # Main 7-page Streamlit dashboard application
├── requirements.txt            # Python dependencies
├── README.md                   # Comprehensive documentation and viva guide
│
├── data/
│   ├── student_performance.csv                 # 8,000 realistic student benchmark records
│   └── original_student_habits_performance.csv # 1,103 original student records
│
├── src/
│   ├── __init__.py             # Python package indicator
│   ├── spark_session.py        # SparkSession initialization & Windows Hadoop configuration
│   ├── data_preprocessing.py   # Data ingestion, cleaning, StringIndexer, OneHotEncoder, VectorAssembler
│   ├── train_models.py         # PySpark MLlib pipeline training & model serialization
│   ├── model_evaluation.py     # RegressionEvaluator (R², RMSE, MAE) & automated selection
│   ├── prediction.py           # Real-time single & batch inference pipeline
│   └── visualization.py        # Matplotlib & Seaborn educational dashboard charts
│
├── models/
│   ├── linear_regression/      # Persisted PySpark PipelineModel
│   ├── decision_tree/          # Persisted PySpark PipelineModel
│   └── random_forest/          # Persisted PySpark PipelineModel
│
├── hadoop/
│   └── bin/
│       ├── winutils.exe        # Windows Hadoop binary for file system commits
│       └── hadoop.dll          # Windows native library
│
└── outputs/
    ├── model_comparison.csv    # Exported evaluation metrics comparison table
    ├── evaluation_results.json # Full evaluation summary, ranking, and definitions
    ├── feature_importances.json# Extracted Gini importances & linear coefficients
    └── sample_predictions.csv  # 1,000 test predictions for visual evaluation
```

---

## 4. Quick Start

Run the dashboard from the project directory:
```bash
streamlit run app.py
```
Or from within `student-performance-prediction`:
```bash
cd student-performance-prediction
streamlit run app.py
```
