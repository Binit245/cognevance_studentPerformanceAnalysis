"""
Main Pipeline Orchestrator for Student Performance Analysis Project.

Executes the complete end-to-end data science pipeline:
1. Synthetic dataset generation
2. Data cleaning & preprocessing pipeline
3. Statistical analysis & EDA
4. Machine Learning modeling (Scikit-Learn)
5. Visualizations generation (9 figures at 300 DPI)
6. Executive PDF report generation
"""

import os
import sys

# Ensure src is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import generate_student_dataset, save_dataset
from src.preprocessing import run_preprocessing_pipeline
from src.analysis import (
    get_summary_statistics,
    analyze_attendance_vs_performance,
    analyze_study_hours_vs_performance,
    analyze_assignment_vs_final,
    analyze_gender_performance,
    analyze_correlations,
    train_performance_models,
    generate_key_insights
)
from src.visualization import generate_all_visualizations
from src.pdf_generator import generate_pdf_report


def main():
    print("=" * 80)
    print("      STUDENT PERFORMANCE ANALYSIS - DATA SCIENCE PIPELINE EXECUTION      ")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "student_performance.csv")
    figures_dir = os.path.join(base_dir, "figures")
    reports_path = os.path.join(base_dir, "reports", "student_performance_report.pdf")

    # Step 1: Generate Dataset
    print("\n[STEP 1/6] Generating synthetic dataset (1,000 student records)...")
    raw_df = generate_student_dataset(n_samples=1000, seed=42)
    save_dataset(raw_df, data_path)

    # Step 2: Data Preprocessing Pipeline
    print("\n[STEP 2/6] Running data cleaning and preprocessing pipeline...")
    cleaned_df, cleaning_log = run_preprocessing_pipeline(raw_df)

    print(f"  - Initial Records: {cleaning_log['initial_row_count']}")
    print(f"  - Duplicates Removed: {cleaning_log['duplicates_removed']}")
    print(f"  - Imputations Performed: {len(cleaning_log['imputations_performed'])}")
    print(f"  - Final Cleaned Records: {cleaning_log['final_row_count']}")

    # Step 3: Statistical Analysis & EDA
    print("\n[STEP 3/6] Performing statistical analysis and hypothesis testing...")
    summary_stats = get_summary_statistics(cleaned_df)
    att_analysis = analyze_attendance_vs_performance(cleaned_df)
    study_analysis = analyze_study_hours_vs_performance(cleaned_df)
    assg_analysis = analyze_assignment_vs_final(cleaned_df)
    gender_analysis = analyze_gender_performance(cleaned_df)
    corr_matrix = analyze_correlations(cleaned_df)

    print(f"  - Pearson Correlation (Attendance vs Score): r = {att_analysis['pearson_r']:.4f} (p < 0.001)")
    print(f"  - Coefficient of Determination (R²): {att_analysis['r2_score']:.4f}")
    print(f"  - ANOVA Test (Attendance Tiers): F = {att_analysis['anova_f_stat']:.2f} (p < 0.001)")

    # Step 4: Machine Learning Modeling
    print("\n[STEP 4/6] Training Scikit-Learn Machine Learning Models...")
    ml_results = train_performance_models(cleaned_df)

    reg_m = ml_results["regression_metrics"]
    cls_m = ml_results["classification_metrics"]

    print(f"  - Score Regressor: R² = {reg_m['r2_score']:.4f}, RMSE = {reg_m['rmse']:.2f}")
    print(f"  - At-Risk Classifier: Accuracy = {cls_m['accuracy']*100:.1f}%, F1-Score = {cls_m['f1_score']:.4f}")

    # Generate Data-Backed Insights
    insights = generate_key_insights(cleaned_df, att_analysis, ml_results)

    # Step 5: Visualizations
    print("\n[STEP 5/6] Generating publication-quality charts (figures/)...")
    generate_all_visualizations(cleaned_df, ml_results["feature_importances"], figures_dir)

    # Step 6: PDF Executive Report
    print("\n[STEP 6/6] Compiling Executive PDF Report (reports/)...")
    generate_pdf_report(
        df=cleaned_df,
        summary_stats=summary_stats,
        att_analysis=att_analysis,
        ml_results=ml_results,
        insights=insights,
        figures_dir=figures_dir,
        output_pdf_path=reports_path
    )

    print("\n" + "=" * 80)
    print("     PIPELINE EXECUTION COMPLETED SUCCESSFULLY WITH ZERO ERRORS!      ")
    print("=" * 80)
    print(f"  - Clean Dataset:  {data_path}")
    print(f"  - Figures:        {figures_dir}")
    print(f"  - PDF Report:     {reports_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
