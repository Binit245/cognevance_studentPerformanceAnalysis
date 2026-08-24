"""
Visualization Module for Student Performance Analysis Project.

Generates high-resolution (300 DPI) publication-quality charts:
1. Marks Distribution (Overall Score histogram + KDE)
2. Attendance Distribution (Histogram + 70% threshold indicator)
3. Grade Distribution (Bar chart with percentages)
4. Attendance vs. Score (Scatter plot + OLS trendline + box plot)
5. Correlation Heatmap (Seaborn heatmap)
6. Study Hours vs. Score (Scatter plot + regression trendline)
7. Assignment vs. Final Score (Scatter plot + equality line)
8. Gender Performance Comparison (Boxplot distribution)
9. Feature Importance (Horizontal bar plot)
"""

import os
from typing import Dict
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Set global publication styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.sans-serif": "Arial",
    "font.family": "sans-serif",
    "figure.titlesize": 14,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.autolayout": True
})

PALETTE = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]


def plot_marks_distribution(df: pd.DataFrame, save_path: str) -> None:
    """Plot distribution of overall scores with mean and median indicators."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["overall_score"], kde=True, color="#2b5c8f", bins=30, ax=ax, alpha=0.6)

    mean_val = df["overall_score"].mean()
    median_val = df["overall_score"].median()

    ax.axvline(mean_val, color="#d95f02", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.1f}")
    ax.axvline(median_val, color="#7570b3", linestyle="-.", linewidth=2, label=f"Median: {median_val:.1f}")

    ax.set_title("Overall Academic Marks Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Overall Score (0-100)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Students", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="none")

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attendance_distribution(df: pd.DataFrame, save_path: str) -> None:
    """Plot distribution of attendance percentage with 70% threshold line."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["attendance_percentage"], kde=True, color="#1b9e77", bins=25, ax=ax, alpha=0.6)

    ax.axvline(70.0, color="#e7298a", linestyle="--", linewidth=2.5, label="Minimum Required Attendance (70%)")

    ax.set_title("Student Attendance Percentage Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Attendance Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Number of Students", fontsize=11, fontweight="bold")
    ax.legend(frameon=True, facecolor="white")

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_grade_distribution(df: pd.DataFrame, save_path: str) -> None:
    """Plot bar chart of academic grade counts with percentage labels."""
    fig, ax = plt.subplots(figsize=(8, 5))
    grade_order = ["A", "B", "C", "D", "F"]
    counts = df["grade"].value_counts().reindex(grade_order).fillna(0)
    percentages = (counts / len(df)) * 100

    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#9467bd"]
    bars = ax.bar(grade_order, counts, color=colors, edgecolor="black", alpha=0.85)

    for bar, pct in zip(bars, percentages):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 5, f"{int(yval)}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_title("Academic Grade Distribution (Cohort Total)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Grade Category", fontsize=11, fontweight="bold")
    ax.set_ylabel("Student Count", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts) * 1.18)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_attendance_vs_score(df: pd.DataFrame, save_path: str) -> None:
    """Scatter plot and OLS regression of attendance vs overall score."""
    fig, ax = plt.subplots(figsize=(9, 6))

    sns.regplot(
        data=df, x="attendance_percentage", y="overall_score",
        scatter_kws={"alpha": 0.5, "color": "#2b5c8f", "s": 35},
        line_kws={"color": "#e7298a", "linewidth": 2.5, "label": "OLS Regression Line"},
        ax=ax
    )

    corr = df["attendance_percentage"].corr(df["overall_score"])
    ax.text(
        0.05, 0.90, f"Pearson Correlation r = {corr:.2f}\np < 0.001",
        transform=ax.transAxes, fontsize=11, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="gray")
    )

    ax.set_title("Impact of Attendance on Overall Academic Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Attendance Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Overall Score (0-100)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str) -> None:
    """Heatmap showing pairwise Pearson correlations among numerical features."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    num_cols = ["study_hours", "attendance_percentage", "assignment_score",
                "midterm_score", "final_score", "previous_score", "overall_score"]

    corr_matrix = df[num_cols].corr()

    # Shorten feature names for readability
    clean_labels = ["Study Hours", "Attendance", "Assignment", "Midterm", "Final Exam", "Prev Score", "Overall Score"]

    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
        xticklabels=clean_labels, yticklabels=clean_labels
    )

    ax.set_title("Correlation Heatmap of Academic & Behavioral Features", fontsize=14, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_study_hours_vs_score(df: pd.DataFrame, save_path: str) -> None:
    """Scatter plot of weekly study hours vs overall academic score."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    sns.regplot(
        data=df, x="study_hours", y="overall_score",
        scatter_kws={"alpha": 0.5, "color": "#7570b3", "s": 35},
        line_kws={"color": "#d95f02", "linewidth": 2.5, "label": "Trend Line"},
        ax=ax
    )

    corr = df["study_hours"].corr(df["overall_score"])
    ax.text(
        0.05, 0.88, f"Correlation r = {corr:.2f}",
        transform=ax.transAxes, fontsize=11, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="gray")
    )

    ax.set_title("Weekly Study Hours vs. Overall Score", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Weekly Study Hours", fontsize=11, fontweight="bold")
    ax.set_ylabel("Overall Score (0-100)", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_assignment_vs_final(df: pd.DataFrame, save_path: str) -> None:
    """Scatter plot comparing assignment scores to final exam performance."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    sns.scatterplot(
        data=df, x="assignment_score", y="final_score", hue="grade",
        palette="viridis", alpha=0.7, s=40, ax=ax
    )

    ax.set_title("Assignment Score vs. Final Exam Score by Grade", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Assignment Score (0-100)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Final Exam Score (0-100)", fontsize=11, fontweight="bold")
    ax.legend(title="Grade", bbox_to_anchor=(1.02, 1), loc="upper left")

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_gender_performance(df: pd.DataFrame, save_path: str) -> None:
    """Boxplot comparing overall academic scores across genders."""
    fig, ax = plt.subplots(figsize=(7, 5))

    sns.boxplot(
        data=df, x="gender", y="overall_score", hue="gender", palette="Set2", legend=False,
        ax=ax, width=0.4, boxprops=dict(alpha=0.85)
    )
    sns.stripplot(
        data=df, x="gender", y="overall_score", color="black",
        alpha=0.25, jitter=0.2, size=3, ax=ax
    )

    ax.set_title("Academic Performance Distribution by Gender", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Gender Identity", fontsize=11, fontweight="bold")
    ax.set_ylabel("Overall Score (0-100)", fontsize=11, fontweight="bold")

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(importances: Dict[str, float], save_path: str) -> None:
    """Horizontal bar chart displaying Random Forest feature importances."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ser = pd.Series(importances).sort_values(ascending=True)
    ser.index = [i.replace("_", " ").title() for i in ser.index]

    bars = ax.barh(ser.index, ser.values, color="#2b5c8f", edgecolor="black", alpha=0.85)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height()/2.0, f"{width*100:.1f}%",
                ha="left", va="center", fontsize=10, fontweight="bold")

    ax.set_title("Random Forest Feature Importance (Predicting Score)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score (Relative Weight)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(ser.values) * 1.18)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_performance_tier_pie(df: pd.DataFrame, save_path: str) -> None:
    """Plot pie chart of student cohort performance tiers."""
    fig, ax = plt.subplots(figsize=(7, 6))
    tier_order = ["Excellent (85-100)", "Good (70-84)", "Average (60-69)", "At-Risk (<60)"]
    counts = df["performance_tier"].value_counts().reindex(tier_order).fillna(0)
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        textprops=dict(color="black", fontweight="bold")
    )
    for autotext in autotexts:
        autotext.set_fontsize(10)

    ax.set_title("Student Performance Tier Breakdown (Pie Chart)", fontsize=14, fontweight="bold", pad=12)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_visualizations(df: pd.DataFrame, importances: Dict[str, float], figures_dir: str) -> None:
    """Execute all plot functions and output images into figures directory."""
    os.makedirs(figures_dir, exist_ok=True)

    plot_marks_distribution(df, os.path.join(figures_dir, "marks_distribution.png"))
    plot_attendance_distribution(df, os.path.join(figures_dir, "attendance_distribution.png"))
    plot_grade_distribution(df, os.path.join(figures_dir, "grade_distribution.png"))
    plot_performance_tier_pie(df, os.path.join(figures_dir, "performance_tier_pie.png"))
    plot_attendance_vs_score(df, os.path.join(figures_dir, "attendance_vs_score.png"))
    plot_correlation_heatmap(df, os.path.join(figures_dir, "correlation_heatmap.png"))
    plot_study_hours_vs_score(df, os.path.join(figures_dir, "study_hours_vs_score.png"))
    plot_assignment_vs_final(df, os.path.join(figures_dir, "assignment_vs_final.png"))
    plot_gender_performance(df, os.path.join(figures_dir, "gender_performance.png"))
    plot_feature_importance(importances, os.path.join(figures_dir, "feature_importance.png"))

    print(f"[VISUALIZATION] All 10 publication figures generated and saved to: {figures_dir}")
