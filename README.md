# Clinical Machine Learning on MIMIC-IV ICU Data: Early Prediction of Acute Kidney Injury

Predicting moderate-to-severe Acute Kidney Injury (AKI) 6–12 hours before clinical onset in ICU patients, using vital signs and lab data from the MIMIC-IV v3.1 database.

## Overview

Acute Kidney Injury affects over half of ICU patients and is linked to significantly higher mortality, longer stays, and greater costs. Standard detection criteria (KDIGO) are inherently backward-looking — they confirm AKI only after kidney damage has already occurred. This project builds and evaluates machine learning models that flag KDIGO Stage 2–3 AKI risk 6–12 hours in advance, using only data available in the first day of an ICU stay.

Two models are trained and compared:

- **Logistic Regression (LR)** — interpretable, linear baseline
- **Random Forest (RF)** — non-linear ensemble model

Both are evaluated under a nested cross-validation framework designed to avoid data leakage, with model behavior explained using SHAP feature importance.

## Data

Data is sourced directly from **MIMIC-IV v3.1** via BigQuery (`physionet-data`), using the following tables:

- `mimiciv_3_1_icu.icustays` — ICU admission/discharge timestamps
- `mimiciv_3_1_hosp.labevents` + `d_labitems` — serum creatinine measurements
- `mimiciv_3_1_derived.first_day_vitalsign` — first-24h vital sign summaries

> **Note:** MIMIC-IV requires a completed PhysioNet credentialing process and CITI training. This repo does not distribute any patient data, raw or derived, in line with the PhysioNet data use agreement.

### Cohort

- 64,424 eligible ICU stays after excluding stays without a valid baseline creatinine
- AKI prevalence: 5.13% (KDIGO Stage 2–3)

## Method

1. **Labeling** — Baseline creatinine is taken from a 0–6h observation window; AKI is labeled from creatinine trajectory in the following 6–18h prediction window, with strict temporal separation to prevent leakage.
2. **Feature engineering** — Per-stay summary statistics (mean, median, std, min, max, last value) for creatinine and vital signs, plus creatinine slope and last-to-baseline ratio. Computed independently per train/test fold.
3. **Modeling** — Nested cross-validation: 10-fold stratified outer loop, 3-fold stratified inner loop for hyperparameter search (`C` for LR, `max_depth` for RF). Each fold pipeline: median imputation → standard scaling → SMOTE oversampling.
4. **Evaluation** — Precision, recall, F1, ROC-AUC, AUPRC, Brier score, paired t-tests, and Cohen's d across folds.
5. **Interpretability** — SHAP (`LinearExplainer` for LR, `TreeExplainer` for RF) on an 80/20 held-out split.

## Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Precision | 0.501 | 0.670 |
| Recall | 0.943 | 0.871 |
| F1-Score | 0.654 | 0.757 |
| ROC-AUC | 0.960 | 0.974 |
| AUPRC | 0.703 | 0.716 |
| Brier Score | 0.043 | 0.025 |

Random Forest gives more precise, better-calibrated predictions overall, while Logistic Regression achieves higher sensitivity (recall), catching more true AKI cases at the cost of more false positives. SHAP analysis shows both models rely heavily on creatinine-derived features, with LR concentrating almost entirely on baseline creatinine and the creatinine-to-baseline ratio (mirroring KDIGO's own rule), while RF spreads importance across a broader set of creatinine and vital sign features.

## Repository Contents

- `COMP90089GroupAssignment.ipynb` — Full pipeline: BigQuery data extraction, labeling, feature engineering, nested CV training, evaluation, and SHAP analysis
- `MLH_Final_Report.pdf` — Full written report (introduction, methods, results, discussion, references)

## Requirements

```
google-cloud-bigquery
pandas
pyarrow
scikit-learn
imbalanced-learn
db-dtypes
scipy
joblib
tqdm
tqdm-joblib
shap
```

Running the notebook requires:
- A Google Cloud project with BigQuery access to the `physionet-data` MIMIC-IV dataset
- PhysioNet credentialed access to MIMIC-IV v3.1

## Limitations

- Single-center, retrospective data (MIMIC-IV); generalizability to other institutions is untested
- Labels rely solely on creatinine-based KDIGO criteria, which can miss early or transient injury
- Features are static summaries over fixed windows rather than full time-series/temporal models

## Authors

Ahmad Alzlfawi, Weiju Chien, Manav Gupta, Yujia Zhang — COMP90089, University of Melbourne

## License

Add a license of your choice (e.g. MIT) if you intend this repo to be reused.
