# Student Performance Analysis

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.3.3-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.7.2-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen?style=for-the-badge)]()

An industry-oriented, production-ready Data Science & Analytics portfolio project investigating student academic performance, behavioral patterns, attendance correlation, and early-warning risk prediction.

---

## 📌 Project Overview

Understanding the key behavioral drivers of academic success is critical for educational institutions. This project evaluates a cohort dataset of **1,000 student records** to uncover statistical relationships between **class attendance**, **weekly study habits**, **continuous assignment scores**, **midterm exam performance**, and **overall final marks**.

The repository provides a complete end-to-end Python pipeline—from data generation and robust preprocessing to statistical hypothesis testing, machine learning modeling (Scikit-Learn), high-resolution chart generation, executable Jupyter notebook walkthroughs, and an executive PDF summary report.

---

## 🎯 Problem Statement & Core Objectives

### Focal Research Question:
> **"Is there a statistically significant relationship between student attendance percentage and overall academic performance?"**

### Primary Objectives:
1. **Data Preprocessing & Cleaning:** Build a production pipeline handling missing values (imputation), deduplication, outlier clipping, and feature engineering (`overall_score`, `grade`, `attendance_category`, `at_risk`).
2. **Exploratory Data Analysis (EDA):** Quantify distributions of marks, study hours, attendance, continuous assessments, and demographic interactions.
3. **Statistical Hypothesis Testing:** Conduct Pearson/Spearman correlation analysis, OLS linear regression fitting, and One-Way ANOVA testing across attendance brackets.
4. **Machine Learning Risk Modeling:** Train Random Forest regressors for feature importance scoring and Random Forest classifiers for automated early-warning detection of at-risk students (`overall_score < 60`).
5. **Actionable Recommendations:** Formulate empirical recommendations for students, teachers, and academic administrators.

---

## 📂 Project Structure

```
cognevance_studentPerformanceAnalysis/
│
├── data/
│   └── student_performance.csv             # Synthetic dataset (1,000 student records)
│
├── notebooks/
│   └── student_performance_analysis.ipynb  # Executable Jupyter Notebook (Fully annotated)
│
├── src/
│   ├── __init__.py                         # Package initializer
│   ├── data_generator.py                   # Reproducible dataset generator (seed=42)
│   ├── preprocessing.py                    # Preprocessing & cleaning pipeline
│   ├── analysis.py                         # Statistical analysis & Scikit-Learn modeling
│   ├── visualization.py                    # High-res chart generator (300 DPI)
│   └── pdf_generator.py                    # Executive PDF report generator (FPDF2)
│
├── figures/                                # Saved high-resolution visualizations
│   ├── marks_distribution.png
│   ├── attendance_distribution.png
│   ├── grade_distribution.png
│   ├── attendance_vs_score.png
│   ├── correlation_heatmap.png
│   ├── study_hours_vs_score.png
│   ├── assignment_vs_final.png
│   ├── gender_performance.png
│   └── feature_importance.png
│
├── reports/
│   └── student_performance_report.pdf     # 3-Page Executive PDF Summary Report
│
├── create_notebook.py                      # Programmatic notebook builder
├── main.py                                 # End-to-end CLI orchestrator script
├── requirements.txt                        # Pinned dependencies
├── README.md                               # Project documentation
└── .gitignore                              # Git exclusion configuration
```

---

## 💾 Dataset Information

- **Sample Size:** 1,000 student records
- **Features (13 attributes):** `student_id`, `gender`, `age`, `study_hours`, `attendance_percentage`, `assignment_score`, `midterm_score`, `final_score`, `previous_score`, `extracurricular_activity`, `internet_access`, `overall_score`, `grade`.
- **Synthetic Data Disclaimer:** *This dataset is synthetically generated using controlled statistical distributions for academic research and portfolio demonstration. Domain-specific correlations and intentional data quality flaws (~2% missing values, 5 duplicates, 3 range anomalies) were introduced to validate pipeline cleaning functionality.*

---

## 🛠️ Technologies Used

- **Python 3.11+**
- **Pandas (v2.3.3):** Data manipulation, aggregation, and structure cleaning.
- **NumPy (v2.3.5):** Numerical array operations and vector formulas.
- **Matplotlib & Seaborn (v0.13.2):** Publication-quality chart generation (300 DPI).
- **SciPy (v1.16.3):** Statistical testing (Pearson r, Spearman r, T-test, ANOVA).
- **Scikit-Learn (v1.7.2):** Random Forest regression, risk classification, and feature importances.
- **FPDF2 (v2.8.8):** Programmatic PDF executive summary generation.
- **Jupyter Notebook (v7.4.5):** Interactive analysis and documentation.

---

## 🚀 Installation & Usage Guide

### 1. Prerequisites
Ensure Python 3.9+ is installed on your system.

### 2. Clone Repository
```bash
git clone https://github.com/your-username/cognevance_studentPerformanceAnalysis.git
cd cognevance_studentPerformanceAnalysis
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Complete Pipeline (CLI)
Execute `main.py` to regenerate the dataset, run preprocessing, compute statistical models, export all 9 charts to `figures/`, and build the executive PDF report in `reports/`:
```bash
python main.py
```

### 5. Launch Jupyter Notebook
To explore the interactive step-by-step notebook:
```bash
jupyter notebook notebooks/student_performance_analysis.ipynb
```

---

## 📊 Important Analysis Results

| Metric / Statistical Test | Observed Value | Interpretation |
| :--- | :--- | :--- |
| **Pearson Correlation ($r$)** | `0.5315` | Strong positive linear correlation ($p < 0.001$) |
| **Coefficient of Determination ($R^2$)** | `0.2825` | Attendance accounts for **28.3%** of score variance |
| **One-Way ANOVA (Attendance Tiers)** | `F = 153.07` | Significant difference in scores across attendance categories ($p < 0.001$) |
| **Random Forest Regressor $R^2$** | `0.9086` | Model explains **90.9%** of final score variance |
| **Random Forest Regressor RMSE** | `3.34 points` | Low root-mean-squared prediction error |
| **Random Forest Regressor MAE** | `2.71 points` | Low mean absolute prediction error |
| **At-Risk Classifier Accuracy** | `93.5%` | High accuracy in identifying students scoring $<60$ |
| **At-Risk Classifier Precision** | `0.8919` | High precision in at-risk classification |
| **At-Risk Classifier Recall** | `0.7857` | High recall in capturing at-risk students |
| **At-Risk Classifier F1-Score** | `0.8354` | Robust harmonic mean of precision and recall |

---

## 💡 Key Data-Driven Insights

1. **Strong Attendance Correlation:** Attendance percentage exhibits a strong positive correlation ($r = 0.5315, p < 0.001$) with overall academic score, explaining **28.3%** of overall score variance.
2. **Attendance Tier Impact:** Students with $>85\%$ attendance achieved an average overall score of **73.5**, compared to **59.4** for students with $<70\%$ attendance—a mean score drop of **14.2 points** ($\text{ANOVA } F = 153.07, p < 0.001$).
3. **At-Risk Cohort Size:** 137 students (**13.7%** of cohort) are classified as "At-Risk" (`overall_score < 60`).
4. **Attendance Risk Multiplier:** Students with attendance $<70\%$ face an at-risk rate of **44.7%**, compared to only **1.2%** among students with high attendance ($>85\%$).
5. **Key Feature Importances:** Random Forest modeling identifies **Midterm Score (83.3%)**, **Assignment Score (7.1%)**, **Study Hours (4.4%)**, and **Attendance (2.9%)** as top non-final predictors.
6. **Study Intensity Benefit:** High-intensity learners ($>20$ hrs/week) achieved a mean score of **78.2**, whereas low-intensity learners ($<10$ hrs/week) averaged **65.5** (a +12.7 point advantage).
7. **Continuous Assessment Diagnostic:** Midterm exam performance correlates strongly ($r = 0.72$) with final exam performance.
8. **Gender Equity:** Statistical analysis reveals no significant performance difference across genders ($t = -0.90, p = 0.37$).
9. **Digital Infrastructure Advantage:** Students with home internet access averaged **73.2** overall points vs **69.0** for those without digital access (+4.2 point advantage).
10. **Early Warning Precision:** The At-Risk Random Forest Classifier achieved **93.5% accuracy**, **89.2% precision**, **78.6% recall**, and **0.8354 F1-Score**, enabling automated early intervention before final exams.

---

## 📈 Visual Highlights

| Visualization | Description |
| :---: | :--- |
| **`marks_distribution.png`** | Distribution of overall academic marks with mean & median indicators. |
| **`attendance_vs_score.png`** | Scatter plot with OLS regression line highlighting the positive correlation. |
| **`correlation_heatmap.png`** | Pairwise Pearson correlation heatmap across all numerical features. |
| **`grade_distribution.png`** | Categorical breakdown of letter grades (A, B, C, D, F) with percentages. |
| **`feature_importance.png`** | Random Forest feature importances for overall score prediction. |

---

## 📢 Practical Recommendations

### 🎓 For Students
- **Maintain Minimum 85% Attendance:** Attendance is the single most controllable baseline factor for academic success.
- **Commit to 15-20 Study Hours Weekly:** Consistent weekly self-study buffers against exam stress.

### 👩‍🏫 For Teachers & Educators
- **Implement Early Attendance Alerts:** Flag students dropping below 75% attendance by Week 4.
- **Targeted Midterm Interventions:** Conduct diagnostic review workshops for students scoring $<60$ on midterms.

### 🏛️ For Academic Administrators
- **Deploy Early Warning Systems (EWS):** Integrate machine learning risk models into student management portals.
- **Bridge Digital Divide:** Provide internet subsidies and laptop lending programs for disadvantaged students.

---

## ⚠️ Limitations & Future Scope

- **Limitations:** Data is synthetically generated; real-world institutional data may exhibit non-linear institutional noise or multi-term seasonal effects.
- **Future Improvements:** Incorporate longitudinal tracking across multiple semesters, natural language processing (NLP) on assignment feedback, and deep learning neural network regressors.

---

## 🐙 Steps for GitHub Submission

To upload this completed project directly to GitHub:

```bash
# 1. Initialize Git repository
git init

# 2. Add files
git add .

# 3. Commit changes
git commit -m "Initial commit: Student Performance Analysis portfolio project"

# 4. Set main branch and remote URL
git branch -M main
git remote add origin https://github.com/your-username/cognevance_studentPerformanceAnalysis.git

# 5. Push to GitHub
git push -u origin main
```

---

## 👤 Author & License

- **Project:** Student Performance Analysis
- **Submission Type:** Data Science & Analytics Technical Portfolio Submission
- **License:** Distributed under the [MIT License](LICENSE).
