# SECOM Semiconductor Defect Prediction — Project Guide

> This file is the single source of truth for the team working on this project.
> All decisions, constraints, and task breakdowns are documented here.

---

## 1. Project Overview

**Goal:** Build a parsimonious binary classifier that predicts whether a semiconductor wafer
is **faulty (fail = 1)** or **good (pass = -1)** based on sensor readings from the SECOM
manufacturing process.

**Parsimonious** = highest possible predictive power using the fewest necessary features.
Avoid overfitting. Favor models that generalise well over models that memorise training data.

**Reference papers (in `/paper/`):**
- Munirathinam & Ramadoss (2016) — primary methodology guide
- Kerdprasop & Kerdprasop (2003) — supplementary methodology

**Instructor notes (in `/notes/SECOM Tilo Notes.pdf`):** Contain explicit constraints
that override general best practice where they conflict — treat them as hard requirements.

---

## 2. Dataset

| Property        | Value                                        |
| --------------- | -------------------------------------------- |
| File            | `data/secom.data` + `data/secom_labels.data` |
| Shape           | 1567 rows × 591 features                     |
| Label encoding  | `-1` = pass, `1` = fail                      |
| Class imbalance | ~6.6% failures (≈ 104 fail, 1463 pass)       |
| Missing values  | Yes — NaN, varying intensity per column      |
| Feature types   | All real-valued continuous sensor readings   |

The two files must be joined on row index. The labels file contains two columns:
`label` and `timestamp`.

---

## 3. Tech Stack

| Tool                  | Purpose                                              |
| --------------------- | ---------------------------------------------------- |
| **Python 3.11+**      | All data processing, modeling, evaluation            |
| **Git**               | Version control — commit after each completed phase  |
| **Jupyter Notebooks** | Exploratory analysis, step-by-step walkthroughs      |
| **Docker** (optional) | Reproducible environment if environment issues arise |
| **MySQL** (optional)  | Only if data persistence/querying becomes necessary  |

### Core Python Libraries

```
pandas, numpy          # data manipulation
matplotlib, seaborn    # visualisation
scikit-learn           # preprocessing, models, evaluation, cross-validation
imbalanced-learn       # ROSE / SMOTE for class imbalance
boruta                 # Boruta feature selection (pip install boruta)
miceforest             # MICE imputation (pip install miceforest)
```

---

## 4. CRISP-DM Workflow

### Phase 1 — Business Understanding

- **Problem type:** Binary classification (pass/fail)
- **Business cost asymmetry:** A missed defect (false negative) is far more expensive
  than a false alarm (false positive). Evaluation metrics must reflect this.
- **Success criterion:** Improve on the UCI baseline BER (~33–40%) using ≤ 20 features.
  Beat the best baseline: F-test BER = 33.5%.

---

### Phase 2 — Data Understanding

**Script:** `notebooks/01_data_understanding.ipynb`

Tasks:
- [ ] Load `secom.data` (space-delimited) and `secom_labels.data`
- [ ] Join on row index; add `label` and `timestamp` columns
- [ ] Report: shape, dtypes, class distribution, % missing per column and per row
- [ ] Visualise: class imbalance bar chart, missing-value heatmap, feature distributions (sample)
- [ ] Document any anomalies found

**Key facts to confirm:**
- 1567 rows, 591 features after load
- ~6.6% fail rate
- Some columns have near-100% missing values

---

### Phase 3 — Data Preparation

**Script:** `src/preprocessing.py` (importable functions) + `notebooks/02_preprocessing.ipynb`

This is the most critical phase. Follow the instructor's constraints exactly.

#### 3.1 Train / Test Split — DO THIS FIRST

- **Stratified** 80/20 split preserving the 6.6% failure ratio in both sets
- Use `sklearn.model_selection.train_test_split(..., stratify=y)`
- Set `random_state=42` for reproducibility
- Lock the test set away immediately — no preprocessing decisions should be informed
  by test set statistics

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
```

#### 3.2 Remove High-Missing-Value Features

- **Threshold: drop columns with ≥ 60% missing values** (instructor constraint)
- Compute on training set only; apply same column list to test set
- Expected result: ~50 columns dropped, ~470–520 columns remaining
- Log which columns were removed

#### 3.3 Remove Zero-Variance / Constant Features

- Drop any columns where all values are identical (no information content)
- Use `sklearn.feature_selection.VarianceThreshold(threshold=0.0)`

#### 3.4 Outlier Handling

- **Method: 3-Sigma (3S) boundary capping** — instructor's starting recommendation
- For each feature: cap values at `[mean - 3*std, mean + 3*std]`
- **DO NOT use IQR / interquartile range** — explicitly forbidden by instructor
- Implement as a configurable parameter so the sigma multiplier (default=3) can be
  changed without rewriting logic
- Fit sigma boundaries on training set; apply to test set

```python
SIGMA_MULTIPLIER = 3  # configurable
```

#### 3.5 Missing Value Imputation

- **DO NOT use simple mean imputation** — drives variance down, forbidden by instructor
- Preferred method: **KNN imputation** with `k=5` (also try k=3, k=7 — minimal difference)
  - Use `sklearn.impute.KNNImputer(n_neighbors=5)`
- Alternative: **MICE** (multiple imputation by chained equations) via `miceforest`
  - More computationally expensive; try if KNN results are poor
- Fit imputer on training set; transform both train and test

#### 3.6 Feature Correlation (Do NOT remove)

- High correlation between features is expected
- **Do not remove correlated features at this stage** — instructor constraint
- Rationale: you cannot know which of a correlated pair is causally meaningful;
  let feature selection (Boruta) handle this downstream

#### 3.7 Feature Scaling

- Apply **StandardScaler** (z-score normalisation) after imputation
- Push all variables to the same range before modeling
- Fit scaler on training set; transform both train and test

#### 3.8 Class Imbalance Handling

- Apply **ROSE** (Random Over-Sampling Examples) to training set only
- Use `imbalanced-learn` ROSE equivalent: `RandomOverSampler` or `SMOTE`
- Never apply resampling to the test set
- Goal: balanced class distribution in training data so the model learns what a
  faulty wafer looks like

---

### Phase 4 — Feature Selection

**Script:** `src/feature_selection.py` + `notebooks/03_feature_selection.ipynb`

#### Boruta Algorithm

- Use the `boruta` Python package (`BorutaPy`)
- Wrap a `RandomForestClassifier` as the estimator inside Boruta
- Run on the preprocessed, scaled, ROSE-balanced training set
- Features classified as **"confirmed"** or **"tentative"** should be kept
- Expected output: **15–20 features** selected
- Log all confirmed, tentative, and rejected features

```python
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_jobs=-1, class_weight='balanced', max_depth=5)
boruta = BorutaPy(rf, n_estimators='auto', random_state=42)
boruta.fit(X_train_scaled, y_train_resampled)
```

- Save the selected feature list to `artifacts/selected_features.json`
- Confirm selected feature count is in the 15–20 range; if far off, tune `max_depth`

---

### Phase 5 — Modeling

**Script:** `src/modeling.py` + `notebooks/04_modeling.ipynb`

#### Primary Model: Random Forest

- `sklearn.ensemble.RandomForestClassifier` — instructor's primary recommendation
- Train only on the Boruta-selected features
- Use the ROSE-resampled training set
- Tune with cross-validation (see below)

#### Cross-Validation Strategy

- **Stratified K-Fold, k=10** (10-fold CV) — matches UCI baseline methodology
- Always use `StratifiedKFold` to preserve class ratio in each fold
- Tune hyperparameters on training folds only

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
```

#### Hyperparameter Tuning

- Use `GridSearchCV` or `RandomizedSearchCV` over:
  - `n_estimators`: [100, 200, 500]
  - `max_depth`: [None, 5, 10, 20]
  - `min_samples_split`: [2, 5, 10]
  - `class_weight`: ['balanced', None]

#### Secondary Models (for comparison)

- Logistic Regression (baseline interpretable model)
- Gradient Boosting / XGBoost
- SVM with RBF kernel

---

### Phase 6 — Evaluation

**Script:** `notebooks/05_evaluation.ipynb`

#### Primary Metric: Balanced Error Rate (BER)

BER = 0.5 × (FNR + FPR) = 0.5 × (FN/(FN+TP) + FP/(FP+TN))

- Lower is better; 0 = perfect, 0.5 = random
- Must beat UCI baseline best of **33.5% BER**

#### Additional Metrics

| Metric             | Why                                                 |
| ------------------ | --------------------------------------------------- |
| BER                | Primary — matches UCI baseline for comparison       |
| F1-score (macro)   | Handles imbalance                                   |
| Precision / Recall | Business-relevant: recall on fail class is critical |
| Confusion Matrix   | Visualise FN vs FP trade-off                        |
| ROC-AUC            | Threshold-independent ranking quality               |

#### Evaluation Protocol

1. Report 10-fold CV BER on training set (with std deviation)
2. Apply final model to **locked test set** (one time only at the end)
3. Report test set BER, confusion matrix, classification report
4. Compare against UCI baselines:

| Method           | BER%           |
| ---------------- | -------------- |
| S2N              | 34.5 ± 2.6     |
| Ttest            | 33.7 ± 2.1     |
| Pearson          | 34.1 ± 2.0     |
| **Ftest (best)** | **33.5 ± 2.2** |
| Relief           | 40.1 ± 2.8     |

---

### Phase 7 — Documentation & Reporting

- [ ] Clean, commented notebooks for each phase (reproducible end-to-end)
- [ ] `README.md` with setup instructions and how to run
- [ ] `requirements.txt` pinned with exact versions
- [ ] Summary of feature selection results (which features were selected and why plausible)
- [ ] Model comparison table
- [ ] Final BER vs. baseline table

---

## 5. Project Structure

```
htw-mpmd-secom-project/
├── README.md                    # project guide + setup instructions
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── secom.data               # raw features (1567 × 591)
│   ├── secom_labels.data        # labels + timestamps
│   └── secom.names              # dataset description
│
├── paper/
│   ├── Paper_Munirathinam.pdf
│   └── Paper_Kerdprasop.pdf
│
├── notes/
│   └── SECOM Tilo Notes.pdf
│
├── artifacts/                   # saved outputs (create this)
│   ├── selected_features.json   # Boruta output
│   ├── scaler.pkl
│   ├── imputer.pkl
│   └── model_final.pkl
│
├── src/                         # importable Python modules (create this)
│   ├── preprocessing.py
│   ├── feature_selection.py
│   └── modeling.py
│
└── notebooks/                   # analysis notebooks (create this)
    ├── 01_data_understanding.ipynb
    ├── 02_preprocessing.ipynb
    ├── 03_feature_selection.ipynb
    ├── 04_modeling.ipynb
    └── 05_evaluation.ipynb
```

---

## 6. Hard Constraints (Instructor Rules)

These override general data science best practice:

| Rule                            | Detail                                              |
| ------------------------------- | --------------------------------------------------- |
| No IQR for outliers             | Use 3-sigma boundaries only                         |
| No mean imputation              | Use KNN (k=5) or MICE                               |
| No removing correlated features | Let Boruta decide                                   |
| Stratified split only           | Must preserve 6.6% fail rate in both sets           |
| Test set locked after split     | Zero data leakage; evaluate once at the very end    |
| No changing raw data files      | Never overwrite `secom.data` or `secom_labels.data` |
| 3S multiplier configurable      | Must be a named constant, not a hardcoded literal   |

---

## 7. Implementation Order

Execute phases strictly in this order to avoid data leakage:

```
1. Load & join data
2. Stratified train/test split  ← LOCK test set here
3. EDA on training set only
4. Drop high-missing columns (≥60% threshold)
5. Drop zero-variance columns
6. Outlier capping (3S, fit on train)
7. KNN imputation (fit on train)
8. Scaling (fit on train)
9. ROSE resampling (train only)
10. Boruta feature selection
11. Model training + 10-fold CV
12. Hyperparameter tuning
13. Final evaluation on test set  ← only once
14. Report
```

---

## 8. Git Workflow

- Commit after completing each numbered phase above
- Commit message format: `phase(N): <short description>`
  - e.g. `phase(3): implement stratified split and missing value removal`
- Never commit data files > 50MB; add `*.data` to `.gitignore` if needed
- Branch strategy: `main` for stable checkpoints, feature branches for experiments

---

## 9. Open Questions / Decisions to Make

- [ ] KNN vs MICE imputation: run both, compare downstream BER, pick better one
- [ ] Outlier sigma multiplier: start at 3, try 2.5 and 3.5 as sensitivity check
- [ ] ROSE vs SMOTE: test both for class balancing
- [ ] Whether to include "tentative" Boruta features or only "confirmed" ones
- [ ] Docker environment: set up only if reproducibility issues arise across machines

---

## 10. Key Numbers to Track

| Metric                            | Target   | Baseline to Beat        |
| --------------------------------- | -------- | ----------------------- |
| Features after missing-value drop | ~470–520 | 591 raw                 |
| Features after Boruta             | 15–20    | —                       |
| Train set fail rate               | ~6.6%    | —                       |
| Test set fail rate                | ~6.6%    | —                       |
| 10-fold CV BER                    | < 33.5%  | 33.5% (F-test baseline) |
| Test set BER                      | < 33.5%  | 33.5% (F-test baseline) |
