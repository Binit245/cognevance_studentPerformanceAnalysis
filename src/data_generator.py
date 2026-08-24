"""
Data Generator Module for Student Performance Analysis Project.

Creates a realistic synthetic dataset of 1,000 student records with controlled
statistical distributions, domain correlations, missing values, duplicates,
and outlier anomalies for pipeline testing.

NOTE: This dataset is synthetically generated for academic research and portfolio
demonstration purposes.
"""

import os
import numpy as np
import pandas as pd


def generate_student_dataset(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic student performance dataset.

    Args:
        n_samples (int): Number of student records to generate. Default is 1000.
        seed (int): Random seed for reproducibility. Default is 42.

    Returns:
        pd.DataFrame: Raw synthetic DataFrame with missing values and anomalies.
    """
    np.random.seed(seed)

    # 1. Student IDs
    student_ids = [f"STU{i:04d}" for i in range(1, n_samples + 1)]

    # 2. Demographics & Context
    genders = np.random.choice(["Female", "Male", "Non-Binary"], size=n_samples, p=[0.49, 0.48, 0.03])
    ages = np.random.choice(range(17, 24), size=n_samples, p=[0.10, 0.25, 0.30, 0.20, 0.10, 0.03, 0.02])

    # 3. Behavioral Features
    # Weekly study hours (clipped between 2 and 35)
    raw_study_hours = np.random.normal(loc=18, scale=6, size=n_samples)
    study_hours = np.clip(raw_study_hours, 2.0, 35.0).round(1)

    # Attendance percentage (clipped between 45% and 100%)
    raw_attendance = np.random.normal(loc=82, scale=12, size=n_samples)
    attendance = np.clip(raw_attendance, 45.0, 100.0).round(1)

    # Previous academic score (clipped between 40 and 100)
    raw_prev_score = np.random.normal(loc=72, scale=11, size=n_samples)
    previous_score = np.clip(raw_prev_score, 40.0, 100.0).round(1)

    extracurricular = np.random.choice(["Yes", "No"], size=n_samples, p=[0.42, 0.58])
    internet_access = np.random.choice(["Yes", "No"], size=n_samples, p=[0.88, 0.12])

    # 4. Academic Scores with domain-driven statistical relationships
    # Assignment score (influenced by study hours, attendance, and previous score)
    assignment_raw = (
        0.30 * (study_hours / 35.0 * 100.0) +
        0.35 * attendance +
        0.35 * previous_score +
        np.random.normal(0, 6, size=n_samples)
    )
    assignment_score = np.clip(assignment_raw, 0.0, 100.0).round(1)

    # Midterm score (influenced by study hours, attendance, and assignment score)
    midterm_raw = (
        0.25 * (study_hours / 35.0 * 100.0) +
        0.35 * attendance +
        0.40 * assignment_score +
        np.random.normal(0, 7, size=n_samples)
    )
    midterm_score = np.clip(midterm_raw, 0.0, 100.0).round(1)

    # Final exam score (influenced strongly by attendance, study hours, and midterm score)
    final_raw = (
        0.30 * attendance +
        0.30 * (study_hours / 35.0 * 100.0) +
        0.40 * midterm_score +
        np.random.normal(0, 6, size=n_samples)
    )
    final_score = np.clip(final_raw, 0.0, 100.0).round(1)

    # Weighted Overall Score: 20% Assignment, 30% Midterm, 50% Final
    overall_score = (
        0.20 * assignment_score +
        0.30 * midterm_score +
        0.50 * final_score
    ).round(2)

    # Letter Grade assignment based on overall_score
    grades = []
    for score in overall_score:
        if score >= 90.0:
            grades.append("A")
        elif score >= 80.0:
            grades.append("B")
        elif score >= 70.0:
            grades.append("C")
        elif score >= 60.0:
            grades.append("D")
        else:
            grades.append("F")

    # Build DataFrame
    df = pd.DataFrame({
        "student_id": student_ids,
        "gender": genders,
        "age": ages,
        "study_hours": study_hours,
        "attendance_percentage": attendance,
        "assignment_score": assignment_score,
        "midterm_score": midterm_score,
        "final_score": final_score,
        "previous_score": previous_score,
        "extracurricular_activity": extracurricular,
        "internet_access": internet_access,
        "overall_score": overall_score,
        "grade": grades
    })

    # 5. Inject realistic data quality flaws for Data Cleaning evaluation

    # Inject ~2% missing values (NaN) across select features
    missing_indices_study = np.random.choice(n_samples, size=20, replace=False)
    missing_indices_att = np.random.choice(n_samples, size=15, replace=False)
    missing_indices_assg = np.random.choice(n_samples, size=18, replace=False)
    missing_indices_net = np.random.choice(n_samples, size=12, replace=False)

    df.loc[missing_indices_study, "study_hours"] = np.nan
    df.loc[missing_indices_att, "attendance_percentage"] = np.nan
    df.loc[missing_indices_assg, "assignment_score"] = np.nan
    df.loc[missing_indices_net, "internet_access"] = np.nan

    # Inject 5 duplicate rows
    duplicate_rows = df.iloc[10:15].copy()
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    # Inject 3 outlier/invalid range boundary values to test data validation
    # An impossible age (99), an impossible negative study_hours (-5.0), attendance > 100% (108.5%)
    df.loc[25, "age"] = 99
    df.loc[50, "study_hours"] = -5.0
    df.loc[75, "attendance_percentage"] = 108.5

    return df


def save_dataset(df: pd.DataFrame, output_filepath: str) -> None:
    """Save dataset to CSV file, ensuring parent directories exist."""
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    df.to_csv(output_filepath, index=False)
    print(f"[DATA GENERATOR] Dataset successfully generated and saved to: {output_filepath}")


if __name__ == "__main__":
    filepath = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "student_performance.csv")
    df = generate_student_dataset(n_samples=1000, seed=42)
    save_dataset(df, filepath)
