"""
Data Visualization Module for Student Performance Analysis and Prediction.
Generates Matplotlib and Seaborn charts using the shared emerald-and-white dashboard palette.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Shared emerald-and-white chart palette
COLOR_BG = "#FFFFFF"
COLOR_AXES_BG = "#FFFFFF"
COLOR_PRIMARY = "#047857"
COLOR_SECONDARY = "#059669"
COLOR_ACCENT = "#065F46"
COLOR_SUCCESS = "#059669"
COLOR_AMBER = "#047857"
COLOR_RED = "#667085"
COLOR_GRID = "#E5E7EB"
COLOR_TEXT_MAIN = "#101828"
COLOR_TEXT_MUTED = "#667085"

plt.rcParams.update({
    "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans", "Arial"],
    "font.family": "sans-serif",
    "figure.facecolor": COLOR_BG,
    "axes.facecolor": COLOR_AXES_BG,
    "axes.edgecolor": "#E5E7EB",
    "axes.grid": True,
    "grid.color": COLOR_GRID,
    "grid.linestyle": "-",
    "grid.alpha": 0.7,
    "text.color": COLOR_TEXT_MAIN,
    "axes.labelcolor": COLOR_TEXT_MAIN,
    "xtick.color": COLOR_TEXT_MUTED,
    "ytick.color": COLOR_TEXT_MUTED,
})


def compute_kpis(df: pd.DataFrame) -> dict:
    """Compute high-level summary KPIs from student DataFrame."""
    total_students = len(df)
    avg_score = float(df["exam_score"].mean()) if "exam_score" in df.columns else 0.0
    avg_attendance = float(df["attendance_percentage"].mean()) if "attendance_percentage" in df.columns else 0.0
    avg_study_hours = float(df["study_hours_per_day"].mean()) if "study_hours_per_day" in df.columns else 0.0
    pass_rate = (
        float((df["exam_score"] >= 50.0).mean() * 100.0)
        if "exam_score" in df.columns
        else 0.0
    )

    return {
        "total_students": total_students,
        "avg_exam_score": round(avg_score, 1),
        "avg_attendance": round(avg_attendance, 1),
        "avg_study_hours": round(avg_study_hours, 1),
        "pass_rate": round(pass_rate, 1),
    }


def plot_model_comparison(comparison_df: pd.DataFrame) -> plt.Figure:
    """Chart 5: Model performance comparison chart (R², RMSE, MAE)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=COLOR_BG)
    colors = [COLOR_PRIMARY, COLOR_SECONDARY, COLOR_ACCENT]

    # Subplot 1: R² Score
    sns.barplot(
        data=comparison_df,
        x="Model",
        y="R² Score",
        hue="Model",
        palette=colors,
        legend=False,
        ax=axes[0]
    )
    axes[0].set_title("R² Score (Higher is Better)", fontsize=13, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    axes[0].set_ylim(0, 1.0)
    for p in axes[0].patches:
        val = p.get_height()
        axes[0].annotate(f"{val:.3f}", (p.get_x() + p.get_width() / 2., val / 2),
                         ha='center', va='center', color='white', fontweight='bold', fontsize=11)

    # Subplot 2: RMSE
    sns.barplot(
        data=comparison_df,
        x="Model",
        y="RMSE",
        hue="Model",
        palette=colors,
        legend=False,
        ax=axes[1]
    )
    axes[1].set_title("RMSE in Points (Lower is Better)", fontsize=13, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    for p in axes[1].patches:
        val = p.get_height()
        axes[1].annotate(f"{val:.2f}", (p.get_x() + p.get_width() / 2., val / 2),
                         ha='center', va='center', color='white', fontweight='bold', fontsize=11)

    # Subplot 3: MAE
    sns.barplot(
        data=comparison_df,
        x="Model",
        y="MAE",
        hue="Model",
        palette=colors,
        legend=False,
        ax=axes[2]
    )
    axes[2].set_title("MAE in Points (Lower is Better)", fontsize=13, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    for p in axes[2].patches:
        val = p.get_height()
        axes[2].annotate(f"{val:.2f}", (p.get_x() + p.get_width() / 2., val / 2),
                         ha='center', va='center', color='white', fontweight='bold', fontsize=11)

    for ax in axes:
        ax.set_facecolor(COLOR_AXES_BG)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=10, colors=COLOR_TEXT_MAIN)
        ax.tick_params(axis="y", colors=COLOR_TEXT_MUTED)

    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(sample_df: pd.DataFrame, model_name: str = "Best Model") -> plt.Figure:
    """Chart 6: Actual vs Predicted score chart with ideal reference line."""
    fig, ax = plt.subplots(figsize=(8.5, 6), facecolor=COLOR_BG)
    ax.set_facecolor(COLOR_AXES_BG)

    # Scatter of test predictions
    sns.scatterplot(
        data=sample_df,
        x="exam_score",
        y="prediction",
        color=COLOR_SECONDARY,
        alpha=0.65,
        s=45,
        edgecolor=COLOR_BG,
        linewidth=0.5,
        ax=ax,
        label="Test Prediction"
    )

    # 45-degree ideal fit line
    min_val = min(sample_df["exam_score"].min(), sample_df["prediction"].min()) - 2
    max_val = max(sample_df["exam_score"].max(), sample_df["prediction"].max()) + 2
    ax.plot([min_val, max_val], [min_val, max_val], color=COLOR_RED, linestyle="--", linewidth=2, label="Ideal Fit (y = x)")

    ax.set_title(f"Actual vs Predicted Exam Score ({model_name})", fontsize=14, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    ax.set_xlabel("Actual Exam Score", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.set_ylabel("Predicted Exam Score", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.legend(frameon=True, facecolor=COLOR_BG, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT_MAIN)

    plt.tight_layout()
    return fig


def plot_residual_distribution(sample_df: pd.DataFrame) -> plt.Figure:
    """Chart 7: Residual error distribution histogram + KDE."""
    fig, ax = plt.subplots(figsize=(8.5, 5), facecolor=COLOR_BG)
    ax.set_facecolor(COLOR_AXES_BG)

    residuals = sample_df["residual"] if "residual" in sample_df.columns else (sample_df["prediction"] - sample_df["exam_score"])

    sns.histplot(
        residuals,
        kde=True,
        color=COLOR_PRIMARY,
        bins=30,
        stat="density",
        edgecolor=COLOR_BG,
        alpha=0.65,
        ax=ax
    )

    mean_res = residuals.mean()
    std_res = residuals.std()

    ax.axvline(0, color=COLOR_RED, linestyle="--", linewidth=2, label="Zero Error Line")
    ax.axvline(mean_res, color=COLOR_SUCCESS, linestyle="-.", linewidth=1.8, label=f"Mean Error: {mean_res:+.2f}")

    ax.set_title("Residual Error Distribution (Prediction - Actual)", fontsize=14, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    ax.set_xlabel("Residual (Exam Score Points)", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.set_ylabel("Probability Density", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.annotate(
        f"Std Dev (Error): {std_res:.2f}\nMean: {mean_res:.2f}",
        xy=(0.04, 0.78),
        xycoords="axes fraction",
        color=COLOR_TEXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.5", fc="#E8F5EF", ec=COLOR_GRID)
    )
    ax.legend(frameon=True, facecolor=COLOR_BG, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT_MAIN)

    plt.tight_layout()
    return fig


def plot_feature_importance(feature_importances: dict) -> plt.Figure:
    """Chart 8: Feature importance chart for Decision Tree and Random Forest."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True, facecolor=COLOR_BG)

    tree_models = ["Decision Tree", "Random Forest"]
    for i, model_name in enumerate(tree_models):
        ax = axes[i]
        ax.set_facecolor(COLOR_AXES_BG)
        fi_data = feature_importances.get(model_name, {})
        if fi_data:
            s = pd.Series(fi_data).sort_values(ascending=True)
            clean_labels = [label.replace("_", " ").title() for label in s.index]
            bars = ax.barh(clean_labels, s.values, color=COLOR_PRIMARY if i == 0 else COLOR_SECONDARY, edgecolor=COLOR_BG)
            for bar in bars:
                w = bar.get_width()
                ax.annotate(f"{w:.3f}", (w + 0.01, bar.get_y() + bar.get_height() / 2.),
                            va="center", ha="left", fontsize=10, fontweight="bold", color=COLOR_TEXT_MAIN)
            ax.set_xlim(0, max(s.values) * 1.25)
        ax.set_title(f"{model_name} Feature Importance", fontsize=13, fontweight="bold", pad=10, color=COLOR_TEXT_MAIN)
        ax.set_xlabel("Normalized Gini / Split Importance", fontsize=11, fontweight="600", color=COLOR_TEXT_MAIN)
        ax.tick_params(colors=COLOR_TEXT_MAIN)

    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Chart 9: Correlation heatmap of numerical features and target."""
    fig, ax = plt.subplots(figsize=(8.5, 6), facecolor=COLOR_BG)
    ax.set_facecolor(COLOR_AXES_BG)

    cols = [
        "study_hours_per_day",
        "attendance_percentage",
        "mental_health_rating",
        "sleep_hours",
        "exam_score"
    ]
    existing_cols = [c for c in cols if c in df.columns]
    corr_matrix = df[existing_cols].corr()

    display_names = [c.replace("_", " ").title() for c in existing_cols]
    corr_matrix.columns = display_names
    corr_matrix.index = display_names

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        vmin=-0.2,
        vmax=1.0,
        linewidths=1.2,
        linecolor=COLOR_BG,
        cbar_kws={"shrink": 0.8},
        annot_kws={"color": COLOR_TEXT_MAIN, "fontweight": "bold"},
        ax=ax
    )

    ax.set_title("Student Lifestyle & Exam Score Correlation Heatmap", fontsize=14, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    ax.tick_params(colors=COLOR_TEXT_MAIN)
    plt.tight_layout()
    return fig


def plot_performance_distribution(df: pd.DataFrame) -> plt.Figure:
    """Chart 10: Student performance distribution histogram with tier bands."""
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=COLOR_BG)
    ax.set_facecolor(COLOR_AXES_BG)

    sns.histplot(
        df["exam_score"],
        kde=True,
        bins=35,
        color=COLOR_PRIMARY,
        edgecolor=COLOR_BG,
        alpha=0.6,
        ax=ax
    )

    ax.axvspan(0, 50, color="#F3FAF6", alpha=0.65, label="Needs Improvement (<50)")
    ax.axvspan(50, 70, color="#E8F5EF", alpha=0.65, label="Average (50-70)")
    ax.axvspan(70, 85, color="#CFE9DD", alpha=0.5, label="Good (70-85)")
    ax.axvspan(85, 100, color="#A7DCC4", alpha=0.45, label="Excellent (>=85)")

    mean_score = df["exam_score"].mean()
    ax.axvline(mean_score, color=COLOR_ACCENT, linestyle="--", linewidth=2, label=f"Average Score: {mean_score:.1f}")

    ax.set_title("Student Exam Score Distribution & Academic Tiers", fontsize=14, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    ax.set_xlabel("Exam Score (0 - 100)", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.set_ylabel("Student Count", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.set_xlim(15, 100)
    ax.legend(loc="upper left", frameon=True, facecolor=COLOR_BG, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT_MAIN)

    plt.tight_layout()
    return fig


def plot_study_hours_vs_score(df: pd.DataFrame) -> plt.Figure:
    """Chart 11: Study hours vs exam score scatter plot with trendline."""
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor=COLOR_BG)
    ax.set_facecolor(COLOR_AXES_BG)

    sample_size = min(1500, len(df))
    sample_df = df.sample(n=sample_size, random_state=42)

    sns.scatterplot(
        data=sample_df,
        x="study_hours_per_day",
        y="exam_score",
        hue="part_time_job" if "part_time_job" in sample_df.columns else None,
        palette={"No": COLOR_SECONDARY, "Yes": COLOR_ACCENT} if "part_time_job" in sample_df.columns else None,
        alpha=0.65,
        s=45,
        edgecolor=COLOR_BG,
        linewidth=0.4,
        ax=ax
    )

    # Regression Trendline
    sns.regplot(
        data=sample_df,
        x="study_hours_per_day",
        y="exam_score",
        scatter=False,
        color=COLOR_PRIMARY,
        line_kws={"linewidth": 2.2, "linestyle": "--", "label": "Regression Trendline"},
        ax=ax
    )

    ax.set_title("Study Hours vs Exam Score (Sampled N=1,500)", fontsize=14, fontweight="bold", pad=12, color=COLOR_TEXT_MAIN)
    ax.set_xlabel("Daily Study Hours", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.set_ylabel("Exam Score", fontsize=12, fontweight="600", color=COLOR_TEXT_MAIN)
    ax.legend(title="Part-Time Job", frameon=True, facecolor=COLOR_BG, edgecolor=COLOR_GRID, labelcolor=COLOR_TEXT_MAIN)

    plt.tight_layout()
    return fig
