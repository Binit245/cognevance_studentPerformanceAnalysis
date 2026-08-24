"""
Preprocessing Module for Student Performance Analysis Project.

Implements a robust data cleaning pipeline:
- Missing value analysis & imputation (median for continuous, mode for categorical)
- Duplicate detection & removal
- Outlier & boundary range validation
- Recalculation of derived target variables
- Feature engineering (attendance categories, risk flags, performance tiers)
"""

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd


def detect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect missing values across all columns in the DataFrame.

    Returns:
        pd.DataFrame: Summary table of missing counts and percentages.
    """
    missing_count = df.isnull().sum()
    missing_percent = (df.isnull().sum() / len(df)) * 100
    summary = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percentage": missing_percent.round(2)
    })
    return summary[summary["Missing_Count"] > 0]


def handle_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Impute missing values using statistically sound rules:
    - Numerical features imputed using median
    - Categorical features imputed using mode

    Returns:
        Tuple[pd.DataFrame, Dict]: Imputed DataFrame and log of imputations.
    """
    cleaned_df = df.copy()
    imputation_log = {}

    numerical_cols = cleaned_df.select_dtypes(include=[np.number]).columns
    categorical_cols = cleaned_df.select_dtypes(include=["object", "category"]).columns

    for col in numerical_cols:
        if col in ["overall_score"]:
            continue  # Re-calculated after score imputations
        if cleaned_df[col].isnull().sum() > 0:
            median_val = cleaned_df[col].median()
            imputation_log[col] = f"Imputed {cleaned_df[col].isnull().sum()} missing values with median ({median_val:.2f})"
            cleaned_df[col] = cleaned_df[col].fillna(median_val)

    for col in categorical_cols:
        if col in ["student_id", "grade"]:
            continue  # Re-calculated or identifiers
        if cleaned_df[col].isnull().sum() > 0:
            mode_val = cleaned_df[col].mode()[0]
            imputation_log[col] = f"Imputed {cleaned_df[col].isnull().sum()} missing values with mode ('{mode_val}')"
            cleaned_df[col] = cleaned_df[col].fillna(mode_val)

    return cleaned_df, imputation_log


def detect_and_remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Detect and drop exact duplicate records in the DataFrame.

    Returns:
        Tuple[pd.DataFrame, int]: Cleaned DataFrame and count of removed duplicates.
    """
    duplicate_count = df.duplicated().sum()
    cleaned_df = df.drop_duplicates().reset_index(drop=True)
    return cleaned_df, duplicate_count


def validate_and_clean_ranges(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Validate numerical features against domain range boundaries and handle anomalies.

    Boundaries:
    - age: [15, 30]
    - attendance_percentage: [0.0, 100.0]
    - study_hours: [0.0, 60.0]
    - assignment_score, midterm_score, final_score, previous_score: [0.0, 100.0]
    """
    cleaned_df = df.copy()
    anomaly_log = {}

    # 1. Age validation
    invalid_age = (cleaned_df["age"] < 15) | (cleaned_df["age"] > 30)
    anomaly_log["invalid_age"] = int(invalid_age.sum())
    if invalid_age.sum() > 0:
        valid_median_age = cleaned_df.loc[~invalid_age, "age"].median()
        cleaned_df.loc[invalid_age, "age"] = valid_median_age

    # 2. Attendance percentage validation
    invalid_att = (cleaned_df["attendance_percentage"] < 0.0) | (cleaned_df["attendance_percentage"] > 100.0)
    anomaly_log["invalid_attendance"] = int(invalid_att.sum())
    if invalid_att.sum() > 0:
        cleaned_df["attendance_percentage"] = cleaned_df["attendance_percentage"].clip(0.0, 100.0)

    # 3. Study hours validation
    invalid_hours = (cleaned_df["study_hours"] < 0.0) | (cleaned_df["study_hours"] > 60.0)
    anomaly_log["invalid_study_hours"] = int(invalid_hours.sum())
    if invalid_hours.sum() > 0:
        valid_median_hours = cleaned_df.loc[~invalid_hours, "study_hours"].median()
        cleaned_df.loc[invalid_hours, "study_hours"] = valid_median_hours

    # 4. Exam scores validation
    score_cols = ["assignment_score", "midterm_score", "final_score", "previous_score"]
    for col in score_cols:
        invalid_scores = (cleaned_df[col] < 0.0) | (cleaned_df[col] > 100.0)
        if invalid_scores.sum() > 0:
            cleaned_df[col] = cleaned_df[col].clip(0.0, 100.0)

    return cleaned_df, anomaly_log


def recalculate_overall_score_and_grade(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recalculate overall_score and letter grade to ensure 100% data consistency
    after imputation or range modifications.
    """
    cleaned_df = df.copy()

    # Formula: 20% Assignment + 30% Midterm + 50% Final Exam
    cleaned_df["overall_score"] = (
        0.20 * cleaned_df["assignment_score"] +
        0.30 * cleaned_df["midterm_score"] +
        0.50 * cleaned_df["final_score"]
    ).round(2)

    def assign_grade(score: float) -> str:
        if score >= 90.0:
            return "A"
        elif score >= 80.0:
            return "B"
        elif score >= 70.0:
            return "C"
        elif score >= 60.0:
            return "D"
        else:
            return "F"

    cleaned_df["grade"] = cleaned_df["overall_score"].apply(assign_grade)
    return cleaned_df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create feature engineering columns for deeper analytical insights:
    - attendance_category: Poor (<70%), Moderate (70-85%), High (>85%)
    - study_intensity: Low (<10 hrs), Medium (10-20 hrs), High (>20 hrs)
    - performance_tier: Excellent (>=85), Good (70-84.9), Average (60-69.9), At-Risk (<60)
    - at_risk: Boolean flag (True if overall_score < 60)
    """
    cleaned_df = df.copy()

    # Attendance Categories
    att_bins = [-1.0, 69.99, 84.99, 100.0]
    att_labels = ["<70% (Poor)", "70-85% (Moderate)", ">85% (High)"]
    cleaned_df["attendance_category"] = pd.cut(
        cleaned_df["attendance_percentage"], bins=att_bins, labels=att_labels
    )

    # Study Intensity Bins
    study_bins = [-1.0, 9.99, 19.99, 100.0]
    study_labels = ["<10 hrs (Low)", "10-20 hrs (Medium)", ">20 hrs (High)"]
    cleaned_df["study_intensity"] = pd.cut(
        cleaned_df["study_hours"], bins=study_bins, labels=study_labels
    )

    # Performance Tier
    perf_bins = [-1.0, 59.99, 69.99, 84.99, 100.0]
    perf_labels = ["At-Risk (<60)", "Average (60-69)", "Good (70-84)", "Excellent (85-100)"]
    cleaned_df["performance_tier"] = pd.cut(
        cleaned_df["overall_score"], bins=perf_bins, labels=perf_labels
    )

    # At-Risk Flag
    cleaned_df["at_risk"] = cleaned_df["overall_score"] < 60.0

    return cleaned_df


def run_preprocessing_pipeline(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Execute the complete preprocessing pipeline on raw data.

    Returns:
        Tuple[pd.DataFrame, Dict]: Fully cleaned, feature-engineered DataFrame and audit report log.
    """
    report_log = {}

    report_log["initial_row_count"] = len(raw_df)
    report_log["initial_missing_summary"] = detect_missing_values(raw_df).to_dict(orient="index")

    # Step 1: Handle Duplicates
    df_dedup, duplicate_count = detect_and_remove_duplicates(raw_df)
    report_log["duplicates_removed"] = duplicate_count

    # Step 2: Validate and Clean Ranges / Outliers
    df_ranged, anomaly_log = validate_and_clean_ranges(df_dedup)
    report_log["anomalies_corrected"] = anomaly_log

    # Step 3: Handle Missing Values
    df_imputed, imputation_log = handle_missing_values(df_ranged)
    report_log["imputations_performed"] = imputation_log

    # Step 4: Recalculate Target Scores & Grades
    df_recalculated = recalculate_overall_score_and_grade(df_imputed)

    # Step 5: Add Feature Engineering Columns
    final_df = add_derived_features(df_recalculated)

    report_log["final_row_count"] = len(final_df)
    report_log["remaining_missing"] = int(final_df.isnull().sum().sum())

    print(f"[PREPROCESSING] Pipeline completed successfully. Processed {len(final_df)} records.")
    return final_df, report_log
