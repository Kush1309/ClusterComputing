"""
Student Performance Analysis and Exam Score Prediction
End-to-End PySpark MLlib Academic Capstone Project
Crafted with clean, human-engineered UI/UX, warm Badami palette, and Poppins/Outfit typography.
"""

import os
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Student Academic Performance Analytics | PySpark MLlib",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Import project modules
from src.spark_session import get_spark_session, init_environment
from src.data_preprocessing import (
    load_dataset,
    clean_dataset,
    inspect_dataset_info,
    FEATURE_COLS_NUMERIC,
    FEATURE_COL_CATEGORICAL,
    TARGET_COL
)
from src.train_models import (
    train_and_evaluate_all,
    load_best_model,
    MODEL_DIRS
)
from src.model_evaluation import load_saved_evaluation
from src.prediction import (
    predict_exam_score,
    validate_student_input,
    categorize_performance
)
from src.visualization import (
    compute_kpis,
    plot_model_comparison,
    plot_actual_vs_predicted,
    plot_residual_distribution,
    plot_feature_importance,
    plot_correlation_heatmap,
    plot_performance_distribution,
    plot_study_hours_vs_score
)

# Professional Human-Crafted CSS (Clean typography, refined Badami palette, zero emoji spam)
CLEAN_THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:ital,wght@1,700;1,800;1,900&family=Outfit:ital,wght@0,500;0,600;0,700;1,700;1,800&family=Poppins:ital,wght@0,300;0,400;0,500;0,600;0,700;1,600;1,700;1,800&display=swap');
    
    html, body, [class*="css"], .stMarkdown, .stText, p, span, label, input, button {
        font-family: 'Poppins', sans-serif !important;
    }
    
    /* Modern Sans-Serif Bold Italic Heading Font (matching 𝙏𝙮𝙥𝙚 𝙨𝙤𝙢𝙚𝙩𝙝𝙞𝙣𝙜 𝙩𝙤 𝙨𝙩𝙖𝙧𝙩) */
    h1, h2, h3, h4, .section-title, .brand-heading {
        font-family: 'Montserrat', 'Poppins', 'Outfit', sans-serif !important;
        font-weight: 800 !important;
        font-style: italic !important;
        letter-spacing: -0.02em !important;
    }

    .metric-value, .input-value {
        font-family: 'Outfit', 'Poppins', sans-serif !important;
    }

    /* Main Canvas Background */
    .stApp {
        background-color: #F7F1E5 !important;
        color: #231F1C !important;
    }

    header[data-testid="stHeader"] {
        background-color: #F7F1E5 !important;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #EFE4D3 !important;
        border-right: 1px solid #D8C6AE !important;
        padding-top: 1.5rem !important;
    }
    
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown span {
        color: #2C241D !important;
    }
    
    /* Navigation Radio Items */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent !important;
        padding: 9px 14px !important;
        border-radius: 8px !important;
        transition: all 0.15s ease-in-out !important;
        color: #4A3E31 !important;
        font-size: 0.92rem !important;
        font-weight: 500 !important;
    }
    
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background-color: #E2D3BE !important;
        color: #1A1613 !important;
    }
    
    section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] [aria-checked="true"] {
        background-color: #DCC8B0 !important;
        color: #5C2E0B !important;
        font-weight: 700 !important;
    }

    /* Professional Top Breadcrumb */
    .top-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #784212;
        background-color: #EFE4D3;
        border: 1px solid #D8C6AE;
        padding: 4px 12px;
        border-radius: 20px;
        margin-bottom: 8px;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #FFFDF9;
        border: 1px solid #E0D1BF;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 2px 6px rgba(44, 36, 29, 0.04);
        transition: all 0.2s ease;
    }
    .metric-card:hover {
        border-color: #A06535;
        box-shadow: 0 4px 12px rgba(44, 36, 29, 0.08);
    }
    .metric-title {
        font-size: 0.72rem;
        font-weight: 700;
        color: #7A6957;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.95rem;
        font-weight: 800;
        color: #6E3B10;
        line-height: 1.1;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #55483C;
        font-weight: 500;
        margin-top: 4px;
    }

    /* Clean Section Headers */
    .section-title {
        color: #1E1915;
        font-size: 2.15rem;
        font-weight: 800;
        font-style: italic;
        letter-spacing: -0.02em;
        margin-bottom: 4px;
        line-height: 1.25;
    }
    .section-subtitle {
        color: #635547;
        font-size: 0.95rem;
        margin-bottom: 22px;
        font-weight: 400;
        line-height: 1.5;
    }

    /* Clean Feature Cards */
    .content-box {
        background-color: #FFFDF9;
        border: 1px solid #E0D1BF;
        border-radius: 12px;
        padding: 22px 26px;
        box-shadow: 0 2px 8px rgba(44, 36, 29, 0.04);
        margin-bottom: 20px;
    }

    /* Metadata Ribbon */
    .meta-ribbon {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        background-color: #EFE4D3;
        border: 1px solid #D8C6AE;
        border-radius: 8px;
        padding: 10px 18px;
        font-size: 0.82rem;
        color: #4A3E31;
        margin-bottom: 22px;
    }
    .meta-ribbon-item {
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .meta-ribbon-item b {
        color: #1E1915;
    }

    /* Workflow Step Box */
    .workflow-step {
        display: flex;
        gap: 14px;
        padding: 12px 0;
        border-bottom: 1px solid #EAE0D1;
    }
    .workflow-step:last-child {
        border-bottom: none;
    }
    .step-number {
        background-color: #784212;
        color: #FFFFFF;
        width: 28px;
        height: 28px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.8rem;
        font-weight: 700;
        flex-shrink: 0;
        margin-top: 2px;
    }

    /* Prediction Input Card */
    .prediction-container {
        background-color: #EFE4D3;
        border: 1.5px solid #D8C6AE;
        border-radius: 14px;
        padding: 22px 24px;
        box-shadow: 0 4px 14px rgba(44, 36, 29, 0.05);
        margin-bottom: 18px;
    }
    
    .input-header-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 14px;
        margin-bottom: 2px;
    }
    
    .input-label {
        color: #2C241D;
        font-size: 0.98rem;
        font-weight: 600;
    }
    
    .input-value {
        color: #1A1613;
        font-size: 1.22rem;
        font-weight: 700;
    }

    /* Sliders */
    div[data-testid="stSlider"] > div {
        padding-top: 0px !important;
        padding-bottom: 2px !important;
    }

    div[data-testid="stSlider"] [role="slider"] {
        background-color: #784212 !important;
        border: 2px solid #FFFDF9 !important;
        box-shadow: 0 1px 4px rgba(120, 66, 18, 0.35) !important;
        width: 20px !important;
        height: 20px !important;
    }

    div[data-testid="stSlider"] [data-testid="stSliderTrack"] {
        background-color: #D8C6AE !important;
        height: 8px !important;
        border-radius: 4px !important;
    }
    
    div[data-testid="stSlider"] [data-testid="stSliderTrack"] > div:first-child {
        background-color: #9A5B24 !important;
    }

    /* Hide redundant floating thumb label */
    div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"] {
        display: none !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #EFE4D3;
        border-radius: 8px;
        padding: 4px;
        gap: 6px;
        border: 1px solid #D8C6AE;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #635547 !important;
        border-radius: 6px !important;
        padding: 6px 16px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        background-color: transparent !important;
        border: none !important;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #FFFDF9 !important;
        color: #6E3B10 !important;
        box-shadow: 0 1px 4px rgba(44, 36, 29, 0.1) !important;
    }

    /* Tables */
    div[data-testid="stDataFrame"] {
        background-color: #FFFDF9 !important;
        border: 1px solid #D8C6AE !important;
        border-radius: 8px !important;
        overflow: hidden !important;
    }

    /* Action Buttons */
    button[kind="primary"] {
        background: #784212 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
        font-size: 0.95rem !important;
        box-shadow: 0 2px 6px rgba(120, 66, 18, 0.2) !important;
        transition: all 0.15s ease !important;
    }
    button[kind="primary"]:hover {
        background: #905018 !important;
        box-shadow: 0 4px 10px rgba(120, 66, 18, 0.3) !important;
    }
</style>
"""
st.markdown(CLEAN_THEME_CSS, unsafe_allow_html=True)


# Data & Model Caching
@st.cache_data
def get_cached_dataset(dataset_type="8000"):
    """Load cached pandas DataFrame of dataset."""
    if dataset_type == "8000":
        p = CURRENT_DIR / "data" / "student_performance.csv"
    else:
        p = CURRENT_DIR / "data" / "original_student_habits_performance.csv"
        if not p.exists():
            p = CURRENT_DIR.parent / "student_habits_performance.csv"
            
    if p.exists():
        return pd.read_csv(p)
    return None


@st.cache_data
def get_cached_sample_predictions():
    """Load cached test sample predictions."""
    p = CURRENT_DIR / "outputs" / "sample_predictions.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


@st.cache_data
def get_cached_feature_importances():
    """Load cached model feature importances."""
    p = CURRENT_DIR / "outputs" / "feature_importances.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# Initialize local PySpark environment
init_environment()

# Clean Human-Crafted Sidebar Navigation
with st.sidebar:
    st.markdown("""
    <div style="padding: 4px 0 12px 0;">
        <div style="font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #784212;">
            Apache Spark MLlib
        </div>
        <div class="brand-heading" style="font-size: 1.45rem; font-weight: 700; color: #1E1915; line-height: 1.2;">
            Student Analytics
        </div>
        <div style="font-size: 0.8rem; color: #635547; margin-top: 2px;">
            B.Tech Final Year Capstone
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Clean page navigation options (zero emojis)
    page = st.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "Dataset Explorer",
            "Analytics & Visualizations",
            "Model Training Studio",
            "Model Evaluation & Comparison",
            "Student Score Prediction"
        ],
        index=0
    )
    
    st.markdown("---")
    st.markdown("##### System Environment")
    st.markdown("""
    <div style="background:#FFFDF9; border:1px solid #D8C6AE; border-radius:8px; padding:10px 12px; font-size:0.8rem; line-height:1.4;">
        <div style="color:#059669; font-weight:700;">Cluster: Local Standalone</div>
        <div style="color:#55483C; margin-top:3px;">Runtime: PySpark 4.2.0</div>
        <div style="color:#55483C;">Storage: Windows Native FS</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PAGE 1: DASHBOARD OVERVIEW (HUMAN-ENGINEERED)
# ==========================================
if page == "Dashboard Overview":
    st.markdown("""
    <div class="top-badge">Department of Computer Science & Engineering • Academic Capstone 2025–26</div>
    <div class="section-title">Student Academic Performance Analysis & Score Prediction</div>
    <div class="section-subtitle">
        A large-scale predictive modeling system implemented with <b>Apache Spark</b> and <b>PySpark MLlib</b> 
        to evaluate lifestyle determinants and forecast university exam performance.
    </div>
    """, unsafe_allow_html=True)

    # Technical metadata ribbon
    st.markdown("""
    <div class="meta-ribbon">
        <div class="meta-ribbon-item"><b>Framework:</b> PySpark MLlib Pipeline</div>
        <div class="meta-ribbon-item"><b>Target Variable:</b> <code>exam_score</code> (0 – 100)</div>
        <div class="meta-ribbon-item"><b>Validation:</b> 80% Train / 20% Unseen Test Split</div>
        <div class="meta-ribbon-item"><b>Champion Model:</b> Linear Regression (R² = 0.846)</div>
    </div>
    """, unsafe_allow_html=True)

    df = get_cached_dataset("8000")
    if df is not None:
        kpis = compute_kpis(df)
        
        # 5 Clean Metric Cards
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Cohort Size</div>
                <div class="metric-value">{kpis['total_students']:,}</div>
                <div class="metric-sub">Cleaned records</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Mean Exam Score</div>
                <div class="metric-value">{kpis['avg_exam_score']}<span style='font-size:1rem; color:#7A6957;'>/100</span></div>
                <div class="metric-sub">Scale: 0.0 – 100.0 pts</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Attendance Rate</div>
                <div class="metric-value">{kpis['avg_attendance']}%</div>
                <div class="metric-sub">Semester class presence</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Daily Study Time</div>
                <div class="metric-value">{kpis['avg_study_hours']} <span style='font-size:1rem; color:#7A6957;'>h/d</span></div>
                <div class="metric-sub">Cohort revision mean</div>
            </div>
            """, unsafe_allow_html=True)
        with c5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Champion Model R²</div>
                <div class="metric-value">0.846</div>
                <div class="metric-sub">84.6% variance explained</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # 2-Column Professional Content Grid (No big orange banner)
    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.markdown("""
        <div class="content-box">
            <h4 style="margin: 0 0 10px 0; color: #1E1915; font-size: 1.15rem; font-weight: 700;">
                Project Implementation Scope
            </h4>
            <p style="font-size: 0.92rem; color: #4A3E31; line-height: 1.6; margin-bottom: 12px;">
                This capstone project applies distributed machine learning to model how continuous lifestyle behaviors—daily study commitment, attendance consistency, sleep hygiene, mental health balance, and part-time employment—correlate with student academic success.
            </p>
            <p style="font-size: 0.92rem; color: #4A3E31; line-height: 1.6; margin-bottom: 0;">
                Instead of relying on single-machine Python packages, the entire preprocessing, feature assembly, model training, evaluation, and serialization loop is executed through native <b>PySpark MLlib Pipelines</b>. The pipeline enforces strict data leakage prevention by isolating transformation parameters to the 80% training split.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="content-box">
            <h4 style="margin: 0 0 10px 0; color: #1E1915; font-size: 1.15rem; font-weight: 700;">
                Model Performance Summary
            </h4>
            <table style="width: 100%; border-collapse: collapse; font-size: 0.88rem; color: #2C241D;">
                <thead>
                    <tr style="border-bottom: 2px solid #D8C6AE; text-align: left;">
                        <th style="padding: 6px 0;">Model Name</th>
                        <th style="padding: 6px 0;">R² Score</th>
                        <th style="padding: 6px 0;">RMSE</th>
                        <th style="padding: 6px 0;">Selection Status</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom: 1px solid #EAE0D1; font-weight: 600; color: #784212;">
                        <td style="padding: 8px 0;">Linear Regression</td>
                        <td style="padding: 8px 0;">0.8463</td>
                        <td style="padding: 8px 0;">5.3157</td>
                        <td style="padding: 8px 0;">Champion (Auto-Selected)</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #EAE0D1;">
                        <td style="padding: 8px 0;">Random Forest</td>
                        <td style="padding: 8px 0;">0.8254</td>
                        <td style="padding: 8px 0;">5.6661</td>
                        <td style="padding: 8px 0;">Candidate</td>
                    </tr>
                    <tr>
                        <td style="padding: 8px 0;">Decision Tree</td>
                        <td style="padding: 8px 0;">0.8139</td>
                        <td style="padding: 8px 0;">5.8496</td>
                        <td style="padding: 8px 0;">Baseline</td>
                    </tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("""
        <div class="content-box">
            <h4 style="margin: 0 0 12px 0; color: #1E1915; font-size: 1.15rem; font-weight: 700;">
                PySpark MLlib Pipeline Architecture
            </h4>
            
            <div class="workflow-step">
                <div class="step-number">1</div>
                <div>
                    <div style="font-weight: 700; color: #1E1915; font-size: 0.92rem;">Distributed Data Ingestion</div>
                    <div style="font-size: 0.82rem; color: #635547;">CSV ingestion via <code>SparkSession.read</code> with schema inference, null validation, and deduplication.</div>
                </div>
            </div>
            
            <div class="workflow-step">
                <div class="step-number">2</div>
                <div>
                    <div style="font-weight: 700; color: #1E1915; font-size: 0.92rem;">Leak-Free Feature Engineering</div>
                    <div style="font-size: 0.82rem; color: #635547;"><code>StringIndexer</code> and <code>OneHotEncoder</code> map categorical status. <code>VectorAssembler</code> unifies features strictly on the training partition.</div>
                </div>
            </div>
            
            <div class="workflow-step">
                <div class="step-number">3</div>
                <div>
                    <div style="font-weight: 700; color: #1E1915; font-size: 0.92rem;">Parallel Model Training & Evaluation</div>
                    <div style="font-size: 0.82rem; color: #635547;">Simultaneous training of LR, DT, and RF estimators. Evaluated on 20% test data with <code>RegressionEvaluator</code>.</div>
                </div>
            </div>
            
            <div class="workflow-step">
                <div class="step-number">4</div>
                <div>
                    <div style="font-weight: 700; color: #1E1915; font-size: 0.92rem;">PipelineModel Persistence & Inference</div>
                    <div style="font-size: 0.82rem; color: #635547;">Champion model serialization to disk, loaded on-demand for low-latency interactive prediction.</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# PAGE 2: DATASET EXPLORER
# ==========================================
elif page == "Dataset Explorer":
    st.markdown("<div class='section-title'>Dataset Explorer & Schema Inspector</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-subtitle'>Inspect raw student records, verify Spark schema definitions, and review feature distributions.</div>", unsafe_allow_html=True)

    dataset_option = st.radio(
        "Active Dataset:",
        ["8,000 Records Benchmark Dataset (student_performance.csv)",
         "Original Habits Dataset (1,103 records from student_habits_performance.csv)"],
        horizontal=True
    )
    
    ds_code = "8000" if "8,000" in dataset_option else "original"
    df = get_cached_dataset(ds_code)

    if df is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records Ingested", f"{len(df):,}")
        c2.metric("Total Feature Columns", len(df.columns))
        c3.metric("Regression Target Variable", TARGET_COL)

        st.markdown("##### Dataset Preview")
        n_rows = st.slider("Rows to display:", min_value=5, max_value=100, value=15, step=5)
        st.dataframe(df.head(n_rows), use_container_width=True)

        st.markdown("##### Column Schema & Null Counts")
        schema_df = pd.DataFrame({
            "Column Name": df.columns,
            "Inferred Data Type": [str(t) for t in df.dtypes],
            "Valid Count": df.notnull().sum().values,
            "Missing Count": df.isnull().sum().values,
            "Missing %": (df.isnull().sum().values / len(df) * 100).round(2)
        })
        st.dataframe(schema_df, use_container_width=True)

        st.markdown("##### Descriptive Statistics (Numerical Attributes)")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        st.dataframe(df[num_cols].describe().round(2), use_container_width=True)
    else:
        st.error("Dataset file could not be loaded. Please ensure data directory contains the dataset.")


# ==========================================
# PAGE 3: ANALYTICS & VISUALIZATIONS
# ==========================================
elif page == "Analytics & Visualizations":
    st.markdown("<div class='section-title'>Analytics & Visualizations</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-subtitle'>Exploratory data analysis of student lifestyle attributes and academic performance correlation.</div>", unsafe_allow_html=True)

    df = get_cached_dataset("8000")
    if df is not None:
        tab1, tab2, tab3 = st.tabs([
            "Correlation & Score Distributions",
            "Study Hours vs Performance",
            "Lifestyle Factors (Sleep & Mental Health)"
        ])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### Feature Correlation Matrix")
                fig_corr = plot_correlation_heatmap(df)
                st.pyplot(fig_corr)
            with col2:
                st.markdown("##### Examination Score Distribution & Tiers")
                fig_dist = plot_performance_distribution(df)
                st.pyplot(fig_dist)

        with tab2:
            st.markdown("##### Daily Study Commitment vs Final Exam Score")
            fig_study = plot_study_hours_vs_score(df)
            st.pyplot(fig_study)

        with tab3:
            col3, col4 = st.columns(2)
            with col3:
                st.markdown("##### Mental Health Rating vs Exam Score")
                fig_mh, ax_mh = plt.subplots(figsize=(8, 5), facecolor="#F7F1E5")
                ax_mh.set_facecolor("#FFFDF9")
                sns.boxplot(data=df, x="mental_health_rating", y="exam_score", color="#8B5A2B", ax=ax_mh)
                ax_mh.set_title("Exam Score Spread by Mental Health Rating", fontsize=12, fontweight="bold", color="#2C241D")
                ax_mh.set_xlabel("Mental Health Rating (1-10)", fontweight="600", color="#2C241D")
                ax_mh.set_ylabel("Exam Score", fontweight="600", color="#2C241D")
                ax_mh.tick_params(colors="#2C241D")
                st.pyplot(fig_mh)

            with col4:
                st.markdown("##### Sleep Duration vs Exam Score")
                fig_slp, ax_slp = plt.subplots(figsize=(8, 5), facecolor="#F7F1E5")
                ax_slp.set_facecolor("#FFFDF9")
                df_sample = df.sample(n=min(1200, len(df)), random_state=42)
                sns.scatterplot(data=df_sample, x="sleep_hours", y="exam_score", color="#B45309", alpha=0.6, ax=ax_slp)
                sns.lineplot(data=df_sample, x="sleep_hours", y="exam_score", color="#1E40AF", linewidth=2.5, ax=ax_slp)
                ax_slp.set_title("Sleep Hours vs Exam Score (Optimal ~7.5 hrs)", fontsize=12, fontweight="bold", color="#2C241D")
                ax_slp.set_xlabel("Sleep Hours per Day", fontweight="600", color="#2C241D")
                ax_slp.set_ylabel("Exam Score", fontweight="600", color="#2C241D")
                ax_slp.tick_params(colors="#2C241D")
                st.pyplot(fig_slp)


# ==========================================
# PAGE 4: MODEL TRAINING STUDIO
# ==========================================
elif page == "Model Training Studio":
    st.markdown("<div class='section-title'>Model Training Studio</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-subtitle'>Execute distributed model training on Apache Spark MLlib and review pipeline stages.</div>", unsafe_allow_html=True)

    col_stages, col_action = st.columns([1.3, 1])

    with col_stages:
        st.markdown("""
        <div class="content-box">
            <h4 style="margin: 0 0 10px 0; color: #1E1915;">Pipeline Transformer & Estimator Stages</h4>
            <p style="font-size: 0.9rem; color: #4A3E31; line-height: 1.6;">
                Each candidate model is trained within a native <code>pyspark.ml.Pipeline</code> containing four sequential stages:
            </p>
            <ol style="font-size: 0.9rem; color: #4A3E31; line-height: 1.6; padding-left: 20px;">
                <li><b>StringIndexer:</b> Maps categorical column <code>part_time_job</code> ('No' / 'Yes') to numeric indexes.</li>
                <li><b>OneHotEncoder:</b> Encodes indexed category into binary vector <code>part_time_vec</code>.</li>
                <li><b>VectorAssembler:</b> Consolidates numerical features and categorical vectors into unified vector column <code>features</code>.</li>
                <li><b>Estimator:</b> Fits regression algorithms (<code>LinearRegression</code>, <code>DecisionTreeRegressor</code>, <code>RandomForestRegressor</code>).</li>
            </ol>
            <div style="background:#EFE4D3; padding:10px 14px; border-radius:6px; font-size:0.84rem; color:#5C2E0B; margin-top:10px;">
                <b>Leakage Prevention Note:</b> Preprocessing stages are fitted exclusively on the 80% training partition, preventing test data leakage.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_action:
        st.markdown("""
        <div class="content-box">
            <h4 style="margin: 0 0 10px 0; color: #1E1915;">Train Models</h4>
            <p style="font-size: 0.88rem; color: #4A3E31; margin-bottom: 16px;">
                Fit all 3 PySpark MLlib models on the local cluster, compute test evaluation metrics, and persist pipeline models to disk.
            </p>
        """, unsafe_allow_html=True)
        
        if st.button("Train All 3 Spark MLlib Models", type="primary", use_container_width=True):
            with st.spinner("Executing PySpark MLlib Pipelines..."):
                try:
                    summary = train_and_evaluate_all()
                    st.success("All 3 models trained and saved successfully.")
                    st.json(summary["evaluation_results"])
                except Exception as e:
                    st.error(f"Training failed: {e}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("##### Persisted Model Artifacts")
    model_paths = {
        "Linear Regression": CURRENT_DIR / "models" / "linear_regression",
        "Decision Tree": CURRENT_DIR / "models" / "decision_tree",
        "Random Forest": CURRENT_DIR / "models" / "random_forest"
    }

    cols = st.columns(3)
    for i, (name, path) in enumerate(model_paths.items()):
        with cols[i]:
            exists = path.exists() and any(path.iterdir()) if path.exists() else False
            status_color = "#059669" if exists else "#DC2626"
            status_text = "Trained & Persisted" if exists else "Not Found"
            st.markdown(f"""
            <div class="metric-card" style="border-top: 3px solid {status_color};">
                <div style="font-weight:700; color:#1E1915; font-size:1.05rem;">{name}</div>
                <div style="font-size:0.8rem; color:#7A6957; margin-top:2px;">models/{MODEL_DIRS[name]}</div>
                <div style="font-size:0.82rem; font-weight:600; color:{status_color}; margin-top:6px;">Status: {status_text}</div>
            </div>
            """, unsafe_allow_html=True)


# ==========================================
# PAGE 5: MODEL EVALUATION & COMPARISON
# ==========================================
elif page == "Model Evaluation & Comparison":
    st.markdown("<div class='section-title'>Model Evaluation & Leaderboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-subtitle'>Comparative test-set evaluation using PySpark RegressionEvaluator (R², RMSE, MAE).</div>", unsafe_allow_html=True)

    eval_data = load_saved_evaluation()
    if eval_data is not None:
        comp_df = eval_data["df"]
        best_model = eval_data["best_model"]
        best_metrics = eval_data["best_metrics"]

        st.markdown(f"""
        <div class="content-box" style="border-left: 4px solid #784212;">
            <div style="font-size: 0.8rem; font-weight: 700; color: #784212; text-transform: uppercase;">Top Performing Champion Model</div>
            <div style="font-size: 1.6rem; font-weight: 800; color: #1E1915; margin: 2px 0 6px 0;">{best_model}</div>
            <div style="font-size: 0.92rem; color: #4A3E31;">
                Evaluated on unseen 20% test partition (N = 1,527 records): 
                <b>R² = {best_metrics.get('r2')}</b> &nbsp;|&nbsp; 
                <b>RMSE = {best_metrics.get('rmse')}</b> &nbsp;|&nbsp; 
                <b>MAE = {best_metrics.get('mae')}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Model Comparison Table")
        st.dataframe(comp_df, use_container_width=True)

        st.markdown("##### Performance Metrics Comparison")
        fig_comp = plot_model_comparison(comp_df)
        st.pyplot(fig_comp)

        sample_preds = get_cached_sample_predictions()
        if sample_preds is not None:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### Actual vs Predicted Exam Scores")
                fig_avp = plot_actual_vs_predicted(sample_preds, model_name=best_model)
                st.pyplot(fig_avp)
            with c2:
                st.markdown("##### Residual Error Distribution")
                fig_res = plot_residual_distribution(sample_preds)
                st.pyplot(fig_res)

        fi_dict = get_cached_feature_importances()
        if fi_dict:
            st.markdown("##### Feature Importance Breakdown")
            fig_fi = plot_feature_importance(fi_dict)
            st.pyplot(fig_fi)
    else:
        st.warning("No evaluation results found. Please train models first in the Model Training Studio.")


# ==========================================
# PAGE 6: STUDENT SCORE PREDICTION
# ==========================================
elif page == "Student Score Prediction":
    st.markdown("<div class='section-title'>Student Score Prediction Engine</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-subtitle'>Enter student academic and lifestyle habits to compute real-time exam score inference.</div>", unsafe_allow_html=True)

    eval_data = load_saved_evaluation()
    default_best = eval_data.get("best_model", "Linear Regression") if eval_data else "Linear Regression"

    col_input, col_result = st.columns([1.15, 1.0])

    with col_input:
        if "inp_study_hours" not in st.session_state:
            st.session_state.inp_study_hours = 6.0
        if "inp_attendance" not in st.session_state:
            st.session_state.inp_attendance = 85
        if "inp_sleep_hours" not in st.session_state:
            st.session_state.inp_sleep_hours = 7.0
        if "inp_mental_health" not in st.session_state:
            st.session_state.inp_mental_health = 7
        if "inp_part_time" not in st.session_state:
            st.session_state.inp_part_time = "No"

        # Clean Student Input Container
        st.markdown("""
        <div class="prediction-container">
            <div class="brand-heading" style="font-size: 1.35rem; font-weight: 700; color: #1E1915; margin-bottom: 2px;">
                Prediction Parameters
            </div>
            <div style="font-size: 0.84rem; color: #635547; margin-bottom: 14px;">
                Adjust continuous inputs to simulate student behavior profile
            </div>
        """, unsafe_allow_html=True)

        # 1. Study hours per day
        val_study = st.session_state.inp_study_hours
        display_study = int(val_study) if val_study == int(val_study) else val_study
        st.markdown(f"""
        <div class="input-header-row">
            <span class="input-label">Daily Study Hours</span>
            <span class="input-value">{display_study} hrs</span>
        </div>
        """, unsafe_allow_html=True)
        study_hours = st.slider(
            "Study hours per day",
            min_value=0.0,
            max_value=12.0,
            value=float(st.session_state.inp_study_hours),
            step=0.5,
            key="inp_study_hours",
            label_visibility="collapsed"
        )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # 2. Attendance
        st.markdown(f"""
        <div class="input-header-row">
            <span class="input-label">Semester Attendance</span>
            <span class="input-value">{int(st.session_state.inp_attendance)}%</span>
        </div>
        """, unsafe_allow_html=True)
        attendance = st.slider(
            "Attendance",
            min_value=0,
            max_value=100,
            value=int(st.session_state.inp_attendance),
            step=1,
            key="inp_attendance",
            label_visibility="collapsed"
        )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # 3. Sleep hours
        val_sleep = st.session_state.inp_sleep_hours
        display_sleep = int(val_sleep) if val_sleep == int(val_sleep) else val_sleep
        st.markdown(f"""
        <div class="input-header-row">
            <span class="input-label">Nightly Sleep Duration</span>
            <span class="input-value">{display_sleep} hrs</span>
        </div>
        """, unsafe_allow_html=True)
        sleep_hours = st.slider(
            "Sleep hours",
            min_value=0.0,
            max_value=12.0,
            value=float(st.session_state.inp_sleep_hours),
            step=0.5,
            key="inp_sleep_hours",
            label_visibility="collapsed"
        )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # 4. Mental health rating
        st.markdown(f"""
        <div class="input-header-row">
            <span class="input-label">Mental Health & Well-being</span>
            <span class="input-value">{int(st.session_state.inp_mental_health)} / 10</span>
        </div>
        """, unsafe_allow_html=True)
        mental_health = st.slider(
            "Mental health rating",
            min_value=1,
            max_value=10,
            value=int(st.session_state.inp_mental_health),
            step=1,
            key="inp_mental_health",
            label_visibility="collapsed"
        )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        # 5. Part-time job
        st.markdown(f"""
        <div class="input-header-row" style="margin-bottom:8px;">
            <span class="input-label">Part-time Employment</span>
            <span class="input-value" style="color:#784212;">{st.session_state.inp_part_time}</span>
        </div>
        """, unsafe_allow_html=True)
        part_time = st.radio(
            "Part-time job",
            options=["No", "Yes"],
            horizontal=True,
            key="inp_part_time",
            label_visibility="collapsed"
        )

        st.markdown("</div>", unsafe_allow_html=True)

        c_mod, c_btn = st.columns([1, 1.2])
        with c_mod:
            model_choice = st.selectbox(
                "Model:",
                ["Linear Regression", "Decision Tree", "Random Forest"],
                index=["Linear Regression", "Decision Tree", "Random Forest"].index(default_best)
                if default_best in ["Linear Regression", "Decision Tree", "Random Forest"] else 0
            )
        with c_btn:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            predict_btn = st.button("Generate Prediction", type="primary", use_container_width=True)

    with col_result:
        st.markdown("##### Prediction Output")
        
        if predict_btn or "last_prediction" in st.session_state:
            with st.spinner("Computing PySpark inference..."):
                try:
                    res = predict_exam_score(
                        study_hours=study_hours,
                        attendance=attendance,
                        mental_health=mental_health,
                        sleep_hours=sleep_hours,
                        part_time_job=part_time,
                        selected_model_name=model_choice,
                        dataset_mean_score=70.5
                    )
                    st.session_state.last_prediction = res
                    
                    score = res["predicted_score"]
                    cat = res["category"]
                    badge_color = res["badge_color"]
                    delta = res["delta_vs_average"]
                    delta_sign = "+" if delta >= 0 else ""
                    
                    st.markdown(f"""
                    <div style="background-color:#FFFDF9; border:2px solid {badge_color}; border-radius:12px; padding:24px; text-align:center; box-shadow:0 4px 12px rgba(44,36,29,0.06); margin-bottom:16px;">
                        <div style="font-size:0.78rem; color:#7A6957; font-weight:700; text-transform:uppercase; letter-spacing:0.06em;">Predicted Final Score</div>
                        <div style="font-size:3.8rem; font-weight:900; color:{badge_color}; margin:4px 0; line-height:1;">
                            {score} <span style="font-size:1.6rem; color:#9E8E7E; font-weight:600;">/ 100</span>
                        </div>
                        <div style="margin-top:8px;">
                            <span style="background-color:{badge_color}; color:#FFFFFF; font-weight:700; font-size:0.95rem; padding:4px 18px; border-radius:16px; display:inline-block;">
                                Tier: {cat}
                            </span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    c_m1, c_m2 = st.columns(2)
                    with c_m1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-title">Inference Engine</div>
                            <div style="font-size:1.15rem; font-weight:700; color:#2C241D;">{res['model_name']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with c_m2:
                        delta_color = "#059669" if delta >= 0 else "#DC2626"
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-title">Cohort Variance</div>
                            <div style="font-size:1.15rem; font-weight:700; color:{delta_color};">{delta_sign}{delta} pts vs mean</div>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div style="background-color:#FFFDF9; border-left:4px solid #784212; border:1px solid #D8C6AE; border-left-width:4px; padding:14px 18px; border-radius:8px; margin-top:14px;">
                        <b style="color:#784212; font-size:0.92rem;">Academic Advisory Observation:</b><br>
                        <span style="color:#4A3E31; font-size:0.88rem; line-height:1.5;">{res['recommendation']}</span>
                    </div>
                    """, unsafe_allow_html=True)

                except Exception as err:
                    st.error(f"Prediction Error: {err}")
        else:
            st.markdown("""
            <div style="background-color:#FFFDF9; border:1.5px dashed #D8C6AE; border-radius:10px; padding:28px 20px; text-align:center; color:#7A6957;">
                <div style="font-size:1.05rem; font-weight:700; color:#2C241D;">Inference Engine Ready</div>
                <div style="font-size:0.86rem; margin-top:4px;">Set student parameters on the left and click <b>'Generate Prediction'</b>.</div>
            </div>
            """, unsafe_allow_html=True)
