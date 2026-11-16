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

## 4. Dataset Specification

The project supports both the benchmark 8,000 student records and the original 1,103 student records.

### Core Features & Target Variable
| Feature Column | Data Type | Permissible Range | Description |
| :--- | :--- | :--- | :--- |
| `study_hours_per_day` | Double | `0.0 – 12.0` | Average daily study duration outside class |
| `attendance_percentage` | Double | `0.0% – 100.0%`| Semester lecture attendance percentage |
| `mental_health_rating` | Integer | `1 – 10` | Student self-reported well-being rating |
| `sleep_hours` | Double | `0.0 – 12.0` | Average nightly sleep duration |
| `part_time_job` | String | `'Yes' / 'No'` | Employment status during academic term |
| **`exam_score` (Target)** | Double | `0.0 – 100.0` | Final course examination percentage |

Additional lifestyle attributes present in the dataset include: `age`, `gender`, `social_media_hours`, `netflix_hours`, `diet_quality`, `exercise_frequency`, `parental_education_level`, `internet_quality`, and `extracurricular_participation`.

---

## 5. PySpark MLlib Pipeline & Data Leakage Prevention

To ensure strict academic rigor, feature engineering and preprocessing transformers are fitted **strictly on the 80% training partition**:

```
[Raw Student CSV]
       │
       ▼ (SparkSession.read.csv)
[Cleaned Spark DataFrame]
       │
       ▼ (80% Train / 20% Test Split)
[pyspark.ml.Pipeline Stages]
 ├── 1. StringIndexer: 'part_time_job' ➔ 'part_time_idx'
 ├── 2. OneHotEncoder: 'part_time_idx' ➔ 'part_time_vec'
 ├── 3. VectorAssembler: ['study_hours_per_day', 'attendance_percentage', 
 │                       'mental_health_rating', 'sleep_hours', 'part_time_vec'] ➔ 'features'
 └── 4. Regressor: LinearRegression / DecisionTreeRegressor / RandomForestRegressor
       │
       ▼ (Pipeline.fit on Train Only)
[Trained PipelineModel]
       │
       ▼ (PipelineModel.transform on Test Split)
[Test Predictions & RegressionEvaluator]
```

---

## 6. Machine Learning Models & Evaluation Results

All three models are trained using PySpark MLlib and evaluated on the identical 20% unseen test split ($N = 1,527$ test records):

| Model | R² Score | RMSE (Exam Points) | MAE (Exam Points) | Selection Status |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | **0.8463** | **5.3157** | **4.1070** | 🥇 **Champion (Best Model)** |
| **Random Forest Regression** | **0.8254** | **5.6661** | **4.5169** | Runner-up |
| **Decision Tree Regression** | **0.8139** | **5.8496** | **4.5750** | Third Place |

> **Important Viva Note**: In regression, target variables are continuous real numbers. $R^2$ (Coefficient of Determination) quantifies the proportion of variance in exam score explained by the features ($84.63\%$). **$R^2$ is never referred to as classification accuracy.**

---

## 7. Educational Analytics Dashboard (11 Required Components)

The Streamlit UI provides 11 distinct analytical and evaluation visualizations:
1. **Total Number of Students**: Displayed as high-impact KPI card ($8,000$ cohort).
2. **Average Exam Score**: Displayed as baseline metric card ($70.5 / 100$).
3. **Average Attendance**: Displayed as class presence KPI ($82.5\%$).
4. **Average Study Hours**: Displayed as daily dedication KPI ($3.8$ hrs/day).
5. **Model Performance Comparison Chart**: 3-panel bar chart comparing R², RMSE, and MAE across all three algorithms.
6. **Actual vs Predicted Score Chart**: Scatter plot of test predictions against actual scores with ideal $y = x$ reference line.
7. **Residual Error Distribution**: Histogram with KDE overlay showing normal distribution of errors centered at zero.
8. **Feature Importance Chart**: Normalized Gini split importance for Decision Tree and Random Forest.
9. **Correlation Heatmap**: Pearson correlation matrix of lifestyle factors and exam scores.
10. **Student Performance Distribution**: Histogram with shaded academic tiers (*Needs Improvement*, *Average*, *Good*, *Excellent*).
11. **Study Hours vs Exam Score Scatter Plot**: Scatter plot with linear regression trendline and part-time job breakdown.

---

## 8. Interactive Prediction Module

The prediction page allows examiners or students to enter real lifestyle values:
- **Inputs**: Daily Study Hours ($0–12$), Attendance ($0–100\%$), Mental Health Rating ($1–10$), Sleep Hours ($0–12$), Part-Time Job (*Yes/No*).
- **Processing**: Inputs are converted into a PySpark DataFrame and passed through the saved PipelineModel.
- **Outputs**:
  - Predicted Exam Score (e.g., $88.3 / 100$).
  - Performance Category (*Excellent*, *Good*, *Average*, *Needs Improvement*).
  - Difference vs University Average (e.g., $+17.8$ points above mean).
  - Model Name used for inference.
  - Actionable academic advisory recommendations.

---

## 9. Non-Regression ML Algorithms in Syllabus

While this project addresses continuous score estimation via Regression, the following syllabus algorithms are mapped for viva voce defense:

| Algorithm | PySpark Class | ML Category | Student Domain Application |
| :--- | :--- | :--- | :--- |
| **K-Means Clustering** | `pyspark.ml.clustering.KMeans` | Unsupervised Learning | Unsupervised student profiling (e.g., High-achievers vs High-stress students) without exam labels. |
| **Logistic Regression** | `pyspark.ml.classification.LogisticRegression` | Supervised Classification | Binary prediction of Graduation status (**Pass vs Fail**) or dropout risk. |
| **Support Vector Machines (SVM)** | `pyspark.ml.classification.LinearSVC` | Supervised Classification | Robust classification of students eligible for scholarships with high-dimensional separation. |
| **Naive Bayes** | `pyspark.ml.classification.NaiveBayes` | Supervised Probabilistic | Sentiment classification of student course feedback surveys and grievance text. |

---

## 10. Installation & Execution Guide

### Step 1: Prerequisites
Ensure Python 3.10+ and Java (JDK 11, 17, or 21/25) are installed:
```bash
python --version
java -version
```

### Step 2: Install Dependencies
```bash
cd student-performance-prediction
pip install -r requirements.txt
```

### Step 3: Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Or from the project root:
```bash
streamlit run student-performance-prediction/app.py
```

### Step 4: Retrain Models (Optional)
To retrain models from CLI:
```bash
python src/train_models.py
```

---

## 11. B.Tech College Viva Voce Defense Cheat Sheet

1. **Why use Apache Spark for Machine Learning instead of standard Scikit-learn?**  
   *Answer:* Scikit-learn runs in a single process and is bounded by single-machine RAM. PySpark MLlib distributes data and model computation across a cluster of worker nodes, enabling training on datasets with millions of rows.
2. **What is the difference between a Transformer and an Estimator?**  
   *Answer:* An **Estimator** implements `.fit()` to produce a Transformer (e.g., `LinearRegression.fit(train_df)` produces `LinearRegressionModel`). A **Transformer** implements `.transform()` to convert one DataFrame to another (e.g., `VectorAssembler.transform(df)`).
3. **Why do we need VectorAssembler in PySpark?**  
   *Answer:* Spark MLlib requires all independent variables to be packaged into a single vector column named `features`. VectorAssembler merges individual numeric and encoded columns into this required format.
4. **How do you explain R² of 0.8463?**  
   *Answer:* The model explains $84.63\%$ of the variance in final student exam scores based on their daily study hours, attendance, sleep, mental health, and employment status.
5. **How does this project handle Hadoop on Windows?**  
   *Answer:* Spark local execution on Windows requires `winutils.exe` and `hadoop.dll` to manage local POSIX file permissions during model serialization. Our `spark_session.py` auto-detects and binds the included `hadoop/bin` directory.
