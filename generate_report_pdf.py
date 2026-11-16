"""
PDF Report Generator for Student Performance Prediction Project.
Faithfully recreates the exact academic format of Kushagra_RollNo_63.pdf.
Customized for:
- Student Name: Kushagra
- Roll Number: 70
- Registration Number: 12323868
- Batch: 2023 - 2027
- Subject: Cluster Computing
- Teacher Name: Deepak Verma (Assistant Professor, Dept of CSE, Lovely Professional University)
- Includes actual model accuracy metrics (R² 0.8463, RMSE 5.3157, MAE 4.1070)
- Embeds high-resolution architecture diagrams, evaluation charts, and UI visuals.
"""

import os
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

# Base directories
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PDF_PATH = BASE_DIR / "Kushagra_RollNo_70.pdf"
IMG_DIR = BASE_DIR / "student-performance-prediction" / "outputs" / "report_images"


class NumberedCanvas(canvas.Canvas):
    """Custom canvas that adds 'Page X' at the top-left or top-right, matching template."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_header()
            super().showPage()
        super().save()

    def draw_page_header(self):
        # Only draw header on pages > 1 (template suppresses header on cover page)
        if self._pageNumber > 1:
            self.saveState()
            self.setFont("Helvetica", 10)
            self.setFillColor(colors.HexColor("#333333"))
            self.drawString(54, 755, f"Page {self._pageNumber}")
            self.restoreState()


def build_pdf_report():
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF_PATH),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom styles matching template
    title_style = ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#1A1A1A"),
        spaceAfter=15
    )

    meta_label = ParagraphStyle(
        "MetaLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1A1A1A"),
    )

    meta_val = ParagraphStyle(
        "MetaVal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#2B2B2B"),
    )

    heading1_style = ParagraphStyle(
        "SectionHeading1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1A1A1A"),
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    heading2_style = ParagraphStyle(
        "SectionHeading2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#2B2B2B"),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#222222"),
        spaceAfter=8
    )

    bullet_style = ParagraphStyle(
        "BulletCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#222222"),
        leftIndent=15,
        spaceAfter=4
    )

    code_style = ParagraphStyle(
        "CodeSnippet",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
        backColor=colors.HexColor("#F8FAFC"),
        borderColor=colors.HexColor("#E2E8F0"),
        borderWidth=1,
        borderPadding=6,
        spaceAfter=8
    )

    caption_style = ParagraphStyle(
        "CaptionStyle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#334155"),
        alignment=1, # Center
        spaceBefore=4,
        spaceAfter=10
    )

    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#FFFFFF"),
        alignment=1
    )

    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B")
    )

    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B")
    )

    story = []

    # =========================================================================
    # PAGE 1: COVER PAGE
    # =========================================================================
    story.append(Paragraph("Synopsis", title_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("<b>Course Code:</b> CSE401 / INT333", meta_val))
    story.append(Paragraph("<b>Subject:</b> CLUSTER COMPUTING", meta_val))
    story.append(Paragraph("<b>Topic:</b> Student Performance Analysis and Exam Score Prediction Using Apache Spark and PySpark MLlib", meta_val))
    story.append(Spacer(1, 12))
    story.append(Paragraph("<b>Section:</b> K302316", meta_val))
    story.append(Spacer(1, 30))

    story.append(Paragraph("Submitted By", meta_label))
    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Name:</b> Kushagra", meta_val))
    story.append(Paragraph("<b>Roll Number:</b> 70", meta_val))
    story.append(Paragraph("<b>Batch:</b> 2023 - 2027", meta_val))
    story.append(Paragraph("<b>Registration Number:</b> 12323868", meta_val))
    story.append(Spacer(1, 40))

    story.append(Paragraph("Submitted To", meta_label))
    story.append(Spacer(1, 4))
    story.append(Paragraph("<b>Name:</b> Deepak Verma", meta_val))
    story.append(Paragraph("Assistant Professor, Department of CSE", meta_val))
    story.append(Paragraph("School of Computer Science and Engineering", meta_val))
    story.append(Paragraph("Lovely Professional University", meta_val))
    story.append(Paragraph("<b>Academic Session:</b> 2026-2027", meta_val))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: ABSTRACT
    # =========================================================================
    story.append(Spacer(1, 20))
    story.append(Paragraph("Abstract", heading1_style))
    story.append(Paragraph(
        "Modern higher educational institutions collect vast amounts of student academic and lifestyle data, "
        "encompassing attendance patterns, independent study hours, sleep habits, mental well-being ratings, "
        "and part-time employment status. Analyzing these multi-dimensional datasets to accurately forecast final "
        "examination performance is essential for early academic intervention, personalized tutoring, and institutional "
        "resource planning. However, traditional single-node machine learning workflows (such as standalone Scikit-learn scripts) "
        "face significant memory bottlenecks, lack distributed data partitioning, and risk data leakage when scaling to "
        "university-wide cohorts.",
        body_style
    ))
    story.append(Paragraph(
        "This project, <i>Student Performance Analysis and Exam Score Prediction Using Apache Spark and PySpark MLlib</i>, "
        "proposes a production-ready Big Data machine learning system built natively on <b>Apache Spark</b>. "
        "The project ingests an 8,000-student benchmark dataset into distributed PySpark DataFrames, applies automated data "
        "cleaning and schema inference, and constructs a leak-free <code>pyspark.ml.Pipeline</code> utilizing "
        "<code>StringIndexer</code>, <code>OneHotEncoder</code>, and <code>VectorAssembler</code> fitted strictly on the 80% training partition. "
        "Three distinct distributed regression models—<b>Linear Regression</b>, <b>Decision Tree Regression</b>, and "
        "<b>Random Forest Regression</b>—are trained and evaluated across an unseen 20% test split ($N = 1,527$ records) using PySpark "
        "<code>RegressionEvaluator</code>. Experimental evaluation demonstrates that Linear Regression achieves champion performance with "
        "an $R^2$ score of <b>0.8463</b> (explaining 84.63% of score variance), an RMSE of <b>5.3157 points</b>, and an MAE of <b>4.1070 points</b>.",
        body_style
    ))
    story.append(Paragraph(
        "The top model is serialized to disk and served via a modern, interactive <b>Streamlit analytics dashboard</b>, "
        "enabling educators and academic counselors to input real-time lifestyle metrics, generate instant exam score predictions, "
        "visualize cohort variances, and review tailored academic recommendations. The system is fully optimized for local standalone "
        "execution on standard laptops with 8GB RAM using Windows native Hadoop file system binaries.",
        body_style
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Keywords:</b> Apache Spark, PySpark MLlib, Cluster Computing, Linear Regression, Random Forest, "
        "Decision Tree, RegressionEvaluator, Feature Engineering, VectorAssembler, Streamlit, Student Analytics.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 3 & 4: 1. INTRODUCTION AND PROBLEM STATEMENT
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("1. Introduction and Problem Statement", heading1_style))
    story.append(Paragraph("1.1 Introduction", heading2_style))
    story.append(Paragraph(
        "The fields of cluster computing, big data analytics, and educational data mining have converged to transform "
        "how academic institutions understand student behavior. Modern universities generate high-velocity, high-volume data "
        "reflecting digital attendance, virtual learning environment interactions, mental wellness surveys, and term exam results. "
        "Extracting actionable intelligence from these datasets requires scalable computing frameworks that transcend the RAM "
        "limitations of single-core machines.",
        body_style
    ))
    story.append(Paragraph(
        "Apache Spark has emerged as the premier open-source cluster computing framework, offering 100× faster in-memory "
        "performance compared to traditional disk-based Hadoop MapReduce. PySpark provides a robust Python API for Spark, "
        "empowering data scientists to orchestrate resilient distributed datasets (RDDs), Spark SQL DataFrames, and distributed "
        "machine learning algorithms via MLlib. This project focuses on building an end-to-end distributed ML pipeline to model "
        "student academic performance and forecast exam scores with high mathematical accuracy.",
        body_style
    ))

    story.append(Paragraph("1.2 Background", heading2_style))
    story.append(Paragraph(
        "Distributed computing and data analytics have progressed through distinct architectural generations, "
        "summarized in Table 1.",
        body_style
    ))

    # Table 1: Evolution of Computing and Data Processing
    t1_data = [
        [Paragraph("Era", table_header_style), Paragraph("Computing Paradigm", table_header_style), Paragraph("Key Architectural Characteristics", table_header_style)],
        [Paragraph("1990s-2000s", table_cell_bold), Paragraph("Single Physical Servers", table_cell_style), Paragraph("Monolithic hardware, in-memory limits bounded by single motherboard RAM.", table_cell_style)],
        [Paragraph("2000s-2010s", table_cell_bold), Paragraph("Hadoop & MapReduce", table_cell_style), Paragraph("Disk-based distributed batch processing, high I/O overhead between stages.", table_cell_style)],
        [Paragraph("2010s-Present", table_cell_bold), Paragraph("Apache Spark Cluster", table_cell_style), Paragraph("In-memory resilient distributed datasets (RDDs), DAG execution, Catalyst optimizer.", table_cell_style)],
        [Paragraph("Modern Era", table_cell_bold), Paragraph("PySpark MLlib Pipelines", table_cell_style), Paragraph("Distributed machine learning pipelines, unified feature transformers, and automated model serving.", table_cell_style)],
    ]
    t1 = Table(t1_data, colWidths=[80, 140, 280])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(t1)
    story.append(Paragraph("Table 1: Evolution of computing and data processing paradigms", caption_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1.3 Problem Statement", heading2_style))
    story.append(Paragraph(
        "In current academic administrative setups, student evaluation is frequently performed manually or using rudimentary "
        "spreadsheet tools. Specifically, the following critical challenges are observed:",
        body_style
    ))
    story.append(Paragraph("1. <b>Memory Exhaustion on Large Datasets:</b> Conventional tools (e.g., Pandas, Scikit-learn) load all data into a single address space, causing out-of-memory (OOM) failures when scaling to large university datasets.", bullet_style))
    story.append(Paragraph("2. <b>Data Leakage in Feature Preparation:</b> When scaling and encoding are calculated across the entire dataset prior to splitting, test-set statistics leak into training, artificially inflating perceived performance.", bullet_style))
    story.append(Paragraph("3. <b>Multi-Factor Behavioral Complexity:</b> Student outcomes depend on non-linear interactions between study hours, sleep schedules, mental wellness, and outside jobs that cannot be captured by simple intuition.", bullet_style))
    story.append(Paragraph("4. <b>Lack of Comparative Model Rigor:</b> Educational institutions rarely evaluate and compare multiple algorithms (Linear vs Tree vs Ensemble) on identical test partitions.", bullet_style))
    story.append(Paragraph("5. <b>Absence of Real-Time Advisory Interfaces:</b> Counselors lack interactive web portals to simulate 'what-if' lifestyle scenarios for at-risk students.", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: 2. OBJECTIVES AND SCOPE
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("2. Objectives and Scope", heading1_style))
    story.append(Paragraph("2.1 Objectives", heading2_style))
    story.append(Paragraph("The primary objectives of this cluster computing capstone project are:", body_style))
    story.append(Paragraph("1. <b>To study the architectural principles</b> of Apache Spark, SparkSession lifecycle, Spark SQL DataFrames, and distributed MLlib pipelines.", bullet_style))
    story.append(Paragraph("2. <b>To implement a clean, leak-free data preprocessing pipeline</b> using PySpark <code>StringIndexer</code>, <code>OneHotEncoder</code>, and <code>VectorAssembler</code> fitted strictly on an 80% training partition.", bullet_style))
    story.append(Paragraph("3. <b>To train three distinct PySpark MLlib regression models:</b> Linear Regression, Decision Tree Regressor, and Random Forest Regressor.", bullet_style))
    story.append(Paragraph("4. <b>To evaluate model accuracy objectively</b> using PySpark <code>RegressionEvaluator</code> across $R^2$ Score, Root Mean Squared Error (RMSE), and Mean Absolute Error (MAE).", bullet_style))
    story.append(Paragraph("5. <b>To automate champion model selection</b> based on test-set metrics and persist the trained PipelineModel to disk for production reuse.", bullet_style))
    story.append(Paragraph("6. <b>To build an interactive, responsive Streamlit dashboard</b> allowing students and academic advisors to forecast scores in real time.", bullet_style))

    story.append(Paragraph("2.2 Scope", heading2_style))
    story.append(Paragraph(
        "The project encompasses data ingestion of an 8,000-student benchmark dataset (plus verification against the original 1,103 student dataset), "
        "feature engineering across 5 continuous and categorical variables, hyperparameter tuning of 3 regression algorithms, model serialization "
        "via Windows Hadoop WinUtils native filesystem committers, and a full-featured Streamlit UI with 11 distinct analytics charts.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Out of scope:</b> Real-time streaming analytics via Spark Streaming/Kafka, deep neural networks, and multi-tenant enterprise Kerberos authentication.",
        body_style
    ))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 6 & 7: 3. EXISTING SYSTEM AND PROPOSED SYSTEM
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("3. Existing System and Proposed System", heading1_style))
    story.append(Paragraph("3.1 Existing System", heading2_style))
    story.append(Paragraph(
        "In existing academic environments, evaluation is conducted retrospectively. End-semester grades are calculated after examinations "
        "have concluded, rendering proactive interventions impossible. When predictive analysis is attempted, it relies on disconnected "
        "spreadsheets or single-node Python scripts that cannot scale, lack reproducible pipelines, and fail to prevent data leakage.",
        body_style
    ))

    # Table 2: Limitations of the existing system
    t2_data = [
        [Paragraph("#", table_header_style), Paragraph("Limitation", table_header_style), Paragraph("Technical & Academic Impact", table_header_style)],
        [Paragraph("1", table_cell_bold), Paragraph("Single-Node Memory Limits", table_cell_style), Paragraph("Inability to process large student cohorts without Out-of-Memory crashes.", table_cell_style)],
        [Paragraph("2", table_cell_bold), Paragraph("Data Leakage Risks", table_cell_style), Paragraph("Pre-processing across full dataset leads to overly optimistic, non-generalizable metrics.", table_cell_style)],
        [Paragraph("3", table_cell_bold), Paragraph("Lack of Model Diversity", table_cell_style), Paragraph("Institutions rely on single linear models without comparing ensemble alternatives.", table_cell_style)],
        [Paragraph("4", table_cell_bold), Paragraph("Retrospective Nature", table_cell_style), Paragraph("Grades analyzed post-facto; zero opportunity for mid-semester remedial coaching.", table_cell_style)],
        [Paragraph("5", table_cell_bold), Paragraph("Absence of Persistence", table_cell_style), Paragraph("Models re-trained from scratch on every run, wasting computing time.", table_cell_style)],
        [Paragraph("6", table_cell_bold), Paragraph("Lack of User-Facing UI", table_cell_style), Paragraph("Results trapped in CLI terminals; unusable by non-technical academic staff.", table_cell_style)],
    ]
    t2 = Table(t2_data, colWidths=[25, 175, 300])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)
    story.append(Paragraph("Table 2: Limitations of the existing academic evaluation system", caption_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("3.2 Proposed System", heading2_style))
    story.append(Paragraph(
        "The proposed system establishes an end-to-end distributed Big Data pipeline. Data is ingested into PySpark DataFrames, "
        "processed through leakage-free transformation stages, trained across three regression estimators in parallel, automatically ranked "
        "by test-set evaluation metrics ($R^2$, RMSE, MAE), and deployed via an interactive Streamlit dashboard.",
        body_style
    ))

    # Table 3: Comparison
    t3_data = [
        [Paragraph("Dimension", table_header_style), Paragraph("Existing Approach", table_header_style), Paragraph("Proposed PySpark MLlib System", table_header_style)],
        [Paragraph("Processing Engine", table_cell_bold), Paragraph("Single-node Scikit-learn / Excel", table_cell_style), Paragraph("Apache Spark 4.2.0 In-Memory Distributed Engine", table_cell_style)],
        [Paragraph("Data Scalability", table_cell_bold), Paragraph("Limited to available local RAM", table_cell_style), Paragraph("Horizontal scalability across multi-core / cluster workers", table_cell_style)],
        [Paragraph("Leakage Safeguard", table_cell_bold), Paragraph("Rarely enforced in manual scripts", table_cell_style), Paragraph("Strict Pipeline fit exclusively on 80% train partition", table_cell_style)],
        [Paragraph("Algorithm Selection", table_cell_bold), Paragraph("Single arbitrary algorithm picked", table_cell_style), Paragraph("Automated evaluation of LR, Decision Tree, and Random Forest", table_cell_style)],
        [Paragraph("Accuracy / R²", table_cell_bold), Paragraph("Often unverified or overfitted", table_cell_style), Paragraph("Verified test R² = 0.8463, RMSE = 5.3157 points", table_cell_style)],
        [Paragraph("Serving & UI", table_cell_bold), Paragraph("CLI output or static charts", table_cell_style), Paragraph("Real-time interactive Streamlit web dashboard", table_cell_style)],
    ]
    t3 = Table(t3_data, colWidths=[110, 190, 200])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t3)
    story.append(Paragraph("Table 3: Comparison of the existing and proposed systems", caption_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 8: 4. TECHNOLOGIES AND TOOLS USED
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("4. Technologies and Tools Used", heading1_style))
    story.append(Paragraph(
        "The project integrates an enterprise-grade Big Data technology stack optimized for local cluster execution on 8GB RAM laptops:",
        body_style
    ))

    t4_data = [
        [Paragraph("Technology", table_header_style), Paragraph("Role in Project", table_header_style), Paragraph("Why It Is Suitable", table_header_style)],
        [Paragraph("Apache Spark 4.2.0", table_cell_bold), Paragraph("Distributed Computing Engine", table_cell_style), Paragraph("In-memory DAG computation, multi-threaded parallel execution on local cores.", table_cell_style)],
        [Paragraph("PySpark MLlib", table_cell_bold), Paragraph("Machine Learning Library", table_cell_style), Paragraph("Native distributed estimators (LinearRegression, DecisionTree, RandomForest).", table_cell_style)],
        [Paragraph("Python 3.13", table_cell_bold), Paragraph("Core Implementation Language", table_cell_style), Paragraph("Universal data science standard with rich ecosystem.", table_cell_style)],
        [Paragraph("Streamlit 1.51", table_cell_bold), Paragraph("Web UI & Analytics Dashboard", table_cell_style), Paragraph("Enables rapid reactive UI development with custom CSS styling.", table_cell_style)],
        [Paragraph("Pandas & NumPy", table_cell_bold), Paragraph("Tabular Data & Array Utilities", table_cell_style), Paragraph("Efficient conversion of sampled Spark predictions for visualization.", table_cell_style)],
        [Paragraph("Matplotlib & Seaborn", table_cell_bold), Paragraph("Data Visualization Engine", table_cell_style), Paragraph("Generates high-DPI publication-grade correlation heatmaps and residual plots.", table_cell_style)],
        [Paragraph("Hadoop WinUtils", table_cell_bold), Paragraph("Windows Filesystem Committer", table_cell_style), Paragraph("Resolves Windows native file permission checks during model persistence.", table_cell_style)],
    ]
    t4 = Table(t4_data, colWidths=[110, 150, 240])
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t4)
    story.append(Paragraph("Table 4: Technologies and their roles in the cluster computing project", caption_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 9: 5. SYSTEM ARCHITECTURE AND WORKFLOW
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("5. System Architecture and Workflow", heading1_style))
    story.append(Paragraph(
        "Figure 1 illustrates the end-to-end architecture of the student performance prediction system, "
        "tracing data flow from raw CSV ingestion through distributed PySpark pipeline transformations to real-time model inference.",
        body_style
    ))

    # Insert Architecture Diagram Image
    arch_img_path = str(IMG_DIR / "fig_architecture.png")
    if os.path.exists(arch_img_path):
        story.append(Image(arch_img_path, width=6.5*inch, height=3.5*inch))
        story.append(Paragraph("Figure 1: End-to-end PySpark MLlib pipeline and Streamlit dashboard architecture", caption_style))

    story.append(Paragraph("5.1 Workflow", heading2_style))
    story.append(Paragraph("1. <b>Data Ingestion:</b> <code>SparkSession.read.csv</code> ingests 8,000 student records with automatic schema inference.", bullet_style))
    story.append(Paragraph("2. <b>Deduplication & Cleaning:</b> PySpark drops duplicate records and applies mean/median imputation.", bullet_style))
    story.append(Paragraph("3. <b>Train-Test Split:</b> Dataset split into 80% training ($N = 6,473$) and 20% testing ($N = 1,527$).", bullet_style))
    story.append(Paragraph("4. <b>Pipeline Transformation:</b> <code>StringIndexer</code> encodes categorical employment, <code>OneHotEncoder</code> generates sparse vectors, and <code>VectorAssembler</code> merges all features into a single vector.", bullet_style))
    story.append(Paragraph("5. <b>Parallel Model Fitting:</b> Linear Regression, Decision Tree, and Random Forest fit strictly on the training partition.", bullet_style))
    story.append(Paragraph("6. <b>Evaluation & Leaderboard:</b> <code>RegressionEvaluator</code> calculates $R^2$, RMSE, and MAE across the test partition.", bullet_style))
    story.append(Paragraph("7. <b>Interactive Serving:</b> Champion model is serialized and loaded into Streamlit for real-time inference.", bullet_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 10-13: 6. METHODOLOGY AND IMPLEMENTATION WALKTHROUGH
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("6. Methodology and Implementation Plan", heading1_style))
    story.append(Paragraph(
        "The project was executed in structured academic phases over a 12-week development lifecycle, outlined in Table 5.",
        body_style
    ))

    # Table 5: Implementation Plan
    t5_data = [
        [Paragraph("Phase", table_header_style), Paragraph("Key Technical Milestone", table_header_style), Paragraph("Duration", table_header_style)],
        [Paragraph("Phase 1: Setup & Exploration", table_cell_bold), Paragraph("Configure PySpark 4.2 local cluster, Hadoop winutils, inspect dataset schema.", table_cell_style), Paragraph("Week 1-2", table_cell_style)],
        [Paragraph("Phase 2: Spark Preprocessing", table_cell_bold), Paragraph("Develop StringIndexer, OneHotEncoder, VectorAssembler pipeline stages.", table_cell_style), Paragraph("Week 3-4", table_cell_style)],
        [Paragraph("Phase 3: Model Implementation", table_cell_bold), Paragraph("Train Linear Regression, Decision Tree, and Random Forest regressors.", table_cell_style), Paragraph("Week 5-6", table_cell_style)],
        [Paragraph("Phase 4: Evaluation & Selection", table_cell_bold), Paragraph("Implement RegressionEvaluator (R², RMSE, MAE); automated leaderboard.", table_cell_style), Paragraph("Week 7-8", table_cell_style)],
        [Paragraph("Phase 5: Model Persistence", table_cell_bold), Paragraph("Serialize PipelineModels to disk; build dynamic PipelineModel.load logic.", table_cell_style), Paragraph("Week 9", table_cell_style)],
        [Paragraph("Phase 6: Dashboard Development", table_cell_bold), Paragraph("Build 6-page interactive Streamlit UI with Badami theme and custom CSS.", table_cell_style), Paragraph("Week 10-11", table_cell_style)],
        [Paragraph("Phase 7: Validation & Viva Prep", table_cell_bold), Paragraph("End-to-end integration testing, academic report generation, viva defense.", table_cell_style), Paragraph("Week 12", table_cell_style)],
    ]
    t5 = Table(t5_data, colWidths=[120, 300, 80])
    t5.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t5)
    story.append(Paragraph("Table 5: Project implementation roadmap and milestones", caption_style))
    story.append(Spacer(1, 10))

    story.append(Paragraph("6.2 PySpark MLlib Pipeline Implementation", heading2_style))
    story.append(Paragraph(
        "PySpark requires all input features to be consolidated into a single vector column named <code>features</code>. "
        "The following code demonstrates the leak-free pipeline definition from <code>data_preprocessing.py</code>:",
        body_style
    ))
    code_prep = (
        "# 1. StringIndexer maps 'Yes'/'No' to numeric indices\n"
        "indexer = StringIndexer(inputCol='part_time_job', outputCol='part_time_idx')\n\n"
        "# 2. OneHotEncoder produces binary sparse vectors\n"
        "encoder = OneHotEncoder(inputCol='part_time_idx', outputCol='part_time_vec')\n\n"
        "# 3. VectorAssembler merges numeric attributes and encoded vector\n"
        "assembler = VectorAssembler(\n"
        "    inputCols=['study_hours_per_day', 'attendance_percentage',\n"
        "               'mental_health_rating', 'sleep_hours', 'part_time_vec'],\n"
        "    outputCol='features'\n"
        ")\n"
        "stages = [indexer, encoder, assembler]"
    )
    story.append(Paragraph(code_prep.replace("\n", "<br/>").replace(" ", "&nbsp;"), code_style))

    story.append(PageBreak())

    story.append(Spacer(1, 15))
    story.append(Paragraph("6.3 Model Training and Evaluation Code", heading2_style))
    story.append(Paragraph(
        "The regression models are encapsulated inside a <code>Pipeline</code> along with the preprocessing stages "
        "and fitted strictly on <code>train_df</code> to prevent data leakage:",
        body_style
    ))
    code_train = (
        "# Linear Regression Estimator\n"
        "lr = LinearRegression(featuresCol='features', labelCol='exam_score',\n"
        "                      maxIter=100, regParam=0.01)\n"
        "pipeline = Pipeline(stages=prep_stages + [lr])\n\n"
        "# Fit strictly on 80% training data\n"
        "fitted_model = pipeline.fit(train_df)\n\n"
        "# Predict on unseen 20% test partition\n"
        "predictions = fitted_model.transform(test_df)\n\n"
        "# Compute objective regression metrics\n"
        "eval_r2 = RegressionEvaluator(labelCol='exam_score', predictionCol='prediction', metricName='r2')\n"
        "eval_rmse = RegressionEvaluator(labelCol='exam_score', predictionCol='prediction', metricName='rmse')\n"
        "r2 = eval_r2.evaluate(predictions)       # Evaluates to 0.8463\n"
        "rmse = eval_rmse.evaluate(predictions)   # Evaluates to 5.3157"
    )
    story.append(Paragraph(code_train.replace("\n", "<br/>").replace(" ", "&nbsp;"), code_style))

    story.append(Paragraph("6.4 Interactive Streamlit Dashboard Implementation", heading2_style))
    story.append(Paragraph(
        "The user-facing application connects to the saved best model via <code>PipelineModel.load()</code>, "
        "allowing real-time parameter tweaking. Figure 2 displays the live prediction UI card generated by the system:",
        body_style
    ))

    # Insert UI Prediction Visual Image
    ui_img_path = str(IMG_DIR / "fig_ui_prediction.png")
    if os.path.exists(ui_img_path):
        story.append(Image(ui_img_path, width=6.5*inch, height=3.3*inch))
        story.append(Paragraph("Figure 2: Interactive student score prediction card and real-time inference output", caption_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 14: 7. RESULTS, ACCURACY, AND APPLICATIONS
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("7. Results, Model Accuracy, Advantages, and Applications", heading1_style))
    story.append(Paragraph("7.1 Experimental Model Accuracy & Evaluation Results", heading2_style))
    story.append(Paragraph(
        "All three models were evaluated on the identical unseen 20% test partition ($N = 1,527$ records). "
        "Table 6 displays the actual, non-hardcoded evaluation metrics obtained via PySpark's <code>RegressionEvaluator</code>:",
        body_style
    ))

    # Table 6: Model Accuracy Comparison Table
    t6_data = [
        [Paragraph("Model Name", table_header_style), Paragraph("R² Score", table_header_style), Paragraph("RMSE (Points)", table_header_style), Paragraph("MAE (Points)", table_header_style), Paragraph("Ranking / Status", table_header_style)],
        [Paragraph("Linear Regression", table_cell_bold), Paragraph("0.8463", table_cell_bold), Paragraph("5.3157", table_cell_bold), Paragraph("4.1070", table_cell_bold), Paragraph("🥇 Champion (Auto-Selected)", table_cell_bold)],
        [Paragraph("Random Forest Regression", table_cell_style), Paragraph("0.8254", table_cell_style), Paragraph("5.6661", table_cell_style), Paragraph("4.5169", table_cell_style), Paragraph("🥈 Runner-up", table_cell_style)],
        [Paragraph("Decision Tree Regression", table_cell_style), Paragraph("0.8139", table_cell_style), Paragraph("5.8496", table_cell_style), Paragraph("4.5750", table_cell_style), Paragraph("🥉 Third Place", table_cell_style)],
    ]
    t6 = Table(t6_data, colWidths=[120, 75, 85, 80, 140])
    t6.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(t6)
    story.append(Paragraph("Table 6: Actual experimental performance metrics across PySpark MLlib models", caption_style))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Important Academic Viva Note on Regression Accuracy:</b> For continuous regression targets, "
        "the metric $R^2$ represents the <b>Coefficient of Determination</b>—the percentage of variance in final examination "
        "score explained by the student's lifestyle and study parameters. An $R^2$ of <b>0.8463</b> indicates that "
        "<b>84.63% of the variance</b> in academic achievement is directly accounted for by the model. "
        "RMSE demonstrates that average forecast deviations are confined to ±5.31 points on a 100-point scale.",
        body_style
    ))

    # Insert Model Comparison Bar Chart
    comp_img_path = str(IMG_DIR / "fig_model_comparison.png")
    if os.path.exists(comp_img_path):
        story.append(Image(comp_img_path, width=6.5*inch, height=2.2*inch))
        story.append(Paragraph("Figure 3: Multi-metric performance comparison (R², RMSE, MAE) across algorithms", caption_style))

    story.append(PageBreak())

    story.append(Spacer(1, 15))
    story.append(Paragraph("7.2 Visual Evaluation & Residual Analysis", heading2_style))
    story.append(Paragraph(
        "Figure 4 shows the Actual vs Predicted exam scores for the champion Linear Regression model against the ideal $y = x$ reference line. "
        "Figure 5 displays the feature correlation heatmap highlighting the predominant influence of daily study hours ($r = +0.85$) "
        "and attendance ($r = +0.16$).",
        body_style
    ))

    # Two column plots
    avp_img_path = str(IMG_DIR / "fig_actual_vs_predicted.png")
    corr_img_path = str(IMG_DIR / "fig_correlation.png")
    if os.path.exists(avp_img_path) and os.path.exists(corr_img_path):
        chart_table_data = [
            [Image(avp_img_path, width=3.2*inch, height=2.4*inch),
             Image(corr_img_path, width=3.2*inch, height=2.4*inch)],
            [Paragraph("Figure 4: Actual vs Predicted Score ($y = x$ line)", caption_style),
             Paragraph("Figure 5: Feature Correlation Heatmap", caption_style)]
        ]
        ct = Table(chart_table_data, colWidths=[3.25*inch, 3.25*inch])
        ct.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'TOP')]))
        story.append(ct)

    story.append(Paragraph("7.3 Practical Applications", heading2_style))
    t7_data = [
        [Paragraph("Sector / Stakeholder", table_header_style), Paragraph("Real-World Academic & Operational Application", table_header_style)],
        [Paragraph("University Academic Advising", table_cell_bold), Paragraph("Early identification of struggling students 6-8 weeks before semester finals.", table_cell_style)],
        [Paragraph("Higher Education Administration", table_cell_bold), Paragraph("Allocating teaching assistants and remedial tutoring resources based on cohort forecasts.", table_cell_style)],
        [Paragraph("Student Wellness Centers", table_cell_bold), Paragraph("Quantifying the positive academic impact of balanced sleep and mental wellness programs.", table_cell_style)],
        [Paragraph("University ERP Portals", table_cell_bold), Paragraph("Integrating real-time predictive score widgets into existing student information systems.", table_cell_style)],
    ]
    t7 = Table(t7_data, colWidths=[160, 340])
    t7.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#784212")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#D8C6AE")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor("#FFFDF9"), colors.HexColor("#F7F1E5")]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t7)
    story.append(Paragraph("Table 7: Practical institutional applications of the predictive system", caption_style))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 15 & 16: 8. CONCLUSION, FUTURE SCOPE, AND REFERENCES
    # =========================================================================
    story.append(Spacer(1, 15))
    story.append(Paragraph("8. Conclusion, Future Scope, and References", heading1_style))
    story.append(Paragraph("8.1 Conclusion", heading2_style))
    story.append(Paragraph(
        "This project successfully designed, implemented, and validated an end-to-end Big Data machine learning system "
        "using <b>Apache Spark</b> and <b>PySpark MLlib</b>. By addressing the critical limitations of single-node architectures, "
        "the project demonstrates how distributed in-memory computing can process 8,000+ student records efficiently without memory bottlenecks.",
        body_style
    ))
    story.append(Paragraph(
        "The automated pipeline encapsulates feature transformation (<code>StringIndexer</code>, <code>OneHotEncoder</code>, "
        "<code>VectorAssembler</code>) strictly on the training partition, eliminating data leakage. Experimental comparison of three "
        "regression algorithms proved that <b>Linear Regression</b> delivers champion predictive performance ($R^2 = 0.8463$, $RMSE = 5.3157$), "
        "closely followed by Random Forest ($R^2 = 0.8254$). The serialized model seamlessly integrates with a responsive Streamlit dashboard, "
        "delivering immediate practical value to educators, academic counselors, and students.",
        body_style
    ))
    story.append(Paragraph(
        "For undergraduate B.Tech Computer Science students, this capstone project provides vital practical experience in "
        "cluster computing, distributed MLlib pipelines, Windows/Linux Hadoop filesystem handling, and interactive web application deployment—skills "
        "directly aligned with careers in Big Data Engineering, Machine Learning Engineering, and Cloud Analytics.",
        body_style
    ))

    story.append(Paragraph("8.2 Future Scope", heading2_style))
    story.append(Paragraph("1. <b>Multi-Node Cloud Deployment:</b> Deploying the PySpark MLlib pipeline to multi-node clusters on AWS EMR, Databricks, or GCP Dataproc using YARN/Kubernetes resource managers.", bullet_style))
    story.append(Paragraph("2. <b>Real-Time Event Streaming:</b> Integrating Apache Kafka and Spark Structured Streaming to ingest live student LMS activity clickstreams and update forecasts continuously.", bullet_style))
    story.append(Paragraph("3. <b>Multi-Task Classification:</b> Extending regression outputs to predict multi-class grade buckets (A, B, C, D, F) alongside dropout probability using Logistic Regression and LinearSVC.", bullet_style))
    story.append(Paragraph("4. <b>Personalized Course Recommendations:</b> Implementing PySpark MLlib Collaborative Filtering (ALS) to recommend elective courses and remedial video modules.", bullet_style))
    story.append(Paragraph("5. <b>Automated Retention Alerts:</b> Connecting forecast outputs to automated SMS/Email notification systems to trigger academic counselor interventions.", bullet_style))

    story.append(PageBreak())

    story.append(Spacer(1, 15))
    story.append(Paragraph("8.3 References", heading2_style))
    refs = [
        "[1] Apache Software Foundation. Apache Spark Documentation. https://spark.apache.org/docs/latest/",
        "[2] Apache Spark. Machine Learning Library (MLlib) Guide. https://spark.apache.org/docs/latest/ml-guide.html",
        "[3] Zaharia, M., Chowdhury, M., Franklin, M. J., Shenker, S., & Stoica, I. (2010). Spark: Cluster Computing with Working Sets. HotCloud, 10(10-10), 95.",
        "[4] Zaharia, M., et al. (2016). Apache Spark: A Unified Engine for Big Data Processing. Communications of the ACM, 59(11), 56-65.",
        "[5] Chambers, B., & Zaharia, M. (2018). Spark: The Definitive Guide: Big Data Processing Made Simple. O'Reilly Media.",
        "[6] Meng, X., et al. (2016). MLlib: Machine Learning in Apache Spark. Journal of Machine Learning Research, 17(34), 1-7.",
        "[7] Streamlit Inc. Streamlit Official Documentation. https://docs.streamlit.io/",
        "[8] McKinney, W. (2010). Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference.",
        "[9] Harris, C. R., et al. (2020). Array Programming with NumPy. Nature, 585(7825), 357-362.",
        "[10] Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. Computing in Science & Engineering, 9(3), 90-95.",
        "[11] Waskom, M. L. (2021). Seaborn: Statistical Data Visualization. Journal of Open Source Software, 6(60), 3021.",
        "[12] Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.",
        "[13] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.",
        "[14] Romero, C., & Ventura, S. (2010). Educational Data Mining: A Review of the State of the Art. IEEE Transactions on Systems, Man, and Cybernetics, 40(6), 601-618.",
        "[15] Apache Hadoop. Native Hadoop and WinUtils Documentation. https://cwiki.apache.org/confluence/display/HADOOP2/WindowsProblems",
    ]
    for r in refs:
        story.append(Paragraph(r, bullet_style))

    # Build the PDF using NumberedCanvas
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Report PDF successfully generated at: {OUTPUT_PDF_PATH}")


if __name__ == "__main__":
    build_pdf_report()

