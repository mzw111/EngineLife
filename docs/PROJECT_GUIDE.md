# NASA C-MAPSS RUL Project — Complete Guide

This document explains **everything** in the project: what it does, why it exists, how each step works, what files are produced, and how to explain it to a client or reviewer.

Use this alongside:
- [`README.md`](../README.md) — short project overview
- [`DECISIONS.md`](DECISIONS.md) — why specific modeling choices were made

---

## Table of contents

1. [Purpose of the project](#1-purpose-of-the-project)
2. [What problem it solves](#2-what-problem-it-solves)
3. [Dataset (NASA C-MAPSS FD001)](#3-dataset-nasa-c-mapss-fd001)
4. [Client requirements covered](#4-client-requirements-covered)
5. [Project folder structure](#5-project-folder-structure)
6. [How to set up and run](#6-how-to-set-up-and-run)
7. [End-to-end pipeline — every step](#7-end-to-end-pipeline--every-step)
8. [Models used](#8-models-used)
9. [Evaluation metrics explained](#9-evaluation-metrics-explained)
10. [All outputs produced](#10-all-outputs-produced)
11. [Latest results (from this repo)](#11-latest-results-from-this-repo)
12. [Error analysis explained](#12-error-analysis-explained)
13. [Model interpretation explained](#13-model-interpretation-explained)
14. [Notebooks](#14-notebooks)
15. [Domain risks handled](#15-domain-risks-handled)
16. [How to explain this to the client](#16-how-to-explain-this-to-the-client)
17. [Verification / testing](#17-verification--testing)
18. [Limitations and possible extensions](#18-limitations-and-possible-extensions)

---

## 1. Purpose of the project

This is a **machine learning regression project** that predicts **Remaining Useful Life (RUL)** of turbofan jet engines using sensor readings collected over time.

**In plain language:**  
Given how an engine’s sensors have behaved over recent operational cycles, the model estimates **how many cycles are left before that engine is likely to fail**.

**Why this matters:**  
In predictive maintenance, companies want to schedule repairs **before failure** but **not too early** (wasted cost) and **not too late** (risky downtime). RUL prediction supports that decision.

**What makes this a solid ML portfolio project:**
- Uses a **real public NASA benchmark dataset** (not a toy CSV)
- Handles **time-series sensor data** correctly
- Avoids **data leakage** (a common mistake in this problem)
- Compares **multiple models**, not just one score
- Includes **EDA, error analysis, and interpretation**
- Is **reproducible** with scripts and documentation

---

## 2. What problem it solves

| Concept | Meaning |
|--------|---------|
| **Engine / unit** | One turbofan engine in the fleet (`unit_id`) |
| **Cycle** | One operational run of the engine (like one flight or one usage period) |
| **Sensor** | Measurements such as temperature, pressure, speed (21 sensors in the raw data) |
| **RUL** | Remaining Useful Life — cycles left before failure |
| **Regression** | Predicting a continuous number (RUL), not just “fail / no fail” |

**Task type:** Regression  
**Input:** Sensor + setting values (raw + engineered rolling features) at a given cycle  
**Output:** Predicted RUL in cycles  

**Example:**  
If true RUL is 63 cycles and the model predicts 113, that is a **late prediction** (too optimistic — thinks the engine is healthier than it is). That kind of error is especially costly in maintenance planning.

---

## 3. Dataset (NASA C-MAPSS FD001)

**Source:** [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

**Subset used:** **FD001**
- 1 operating condition (sea level)
- 1 fault mode (HPC degradation)
- 100 training engines
- 100 test engines

### Files downloaded into `data/raw/`

| File | Description |
|------|-------------|
| `train_FD001.txt` | Full run-to-failure trajectories for 100 engines |
| `test_FD001.txt` | Partial trajectories — engines stop **before** failure |
| `RUL_FD001.txt` | True remaining cycles at the **last observed cycle** of each test engine |

### What each row represents

Each row = **one cycle** for **one engine**.

| Column group | Columns | Meaning |
|--------------|---------|---------|
| Index | `unit_id`, `cycle` | Which engine, which cycle number |
| Settings | `setting_1`, `setting_2`, `setting_3` | Operating settings affecting performance |
| Sensors | `sensor_1` … `sensor_21` | Sensor measurements at that cycle |

**Important:** Rows are **not independent**. Many consecutive rows belong to the same engine. That is why we must split by **engine**, not by random rows.

### How RUL is defined

For training engines (run to failure):

```
RUL = max_cycle_for_that_engine - current_cycle
```

Example: if an engine fails at cycle 200 and we are at cycle 150, RUL = 50.

For test engines, we only know true RUL at the **final cycle** in `RUL_FD001.txt`.

---

## 4. Client requirements covered

This project was built to satisfy the client’s full ML pipeline brief (adapted from healthcare to RUL):

| Requirement | How it is done | Where |
|-------------|----------------|-------|
| Real dataset | NASA C-MAPSS FD001 | `scripts/download_data.py`, `src/cmapss/download.py` |
| Meaningful prediction problem | RUL regression | Entire pipeline |
| Understand sensor/time-series data | Written explanation + EDA | `notebooks/01_eda.ipynb`, README, this doc |
| EDA | Plots and observations | `notebooks/01_eda.ipynb` |
| Data cleaning | Drop constant sensors/settings | `src/cmapss/cleaning.py` |
| Train / validation / test split | Engine-wise val + official NASA test | `src/cmapss/split.py`, `scripts/train_eval.py` |
| Preprocessing | StandardScaler on train only (linear model) | `src/cmapss/preprocess.py`, `src/cmapss/models.py` |
| Feature engineering | Rolling mean/std/slope + RUL cap | `src/cmapss/features.py` |
| Baseline model | Linear Regression | `src/cmapss/models.py` |
| Several models | Random Forest, XGBoost | `src/cmapss/models.py` |
| Hyperparameter tuning | RandomizedSearchCV + GroupKFold | `src/cmapss/models.py` |
| Proper evaluation | MAE, RMSE, NASA score | `src/cmapss/metrics.py` |
| Model comparison | Side-by-side tables and plots | `reports/metrics.json`, `reports/figures/` |
| Error analysis | Residuals, per-engine errors, worst cases | `reports/`, `notebooks/02_*.ipynb` |
| Model interpretation | Feature importance | `src/cmapss/interpret.py`, CSV + PNG in `reports/` |
| Explain decisions | Decision notes | `docs/DECISIONS.md` |
| Clean GitHub repo | Modular layout | `src/`, `scripts/`, `notebooks/`, `docs/` |
| README structure | Problem → Data → Methodology → Results → Conclusions | `README.md` |

---

## 5. Project folder structure

```
ml-project/
├── README.md                          # Main project overview
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Ignores raw data, artifacts, caches
│
├── docs/
│   ├── PROJECT_GUIDE.md               # This file — full explanation
│   └── DECISIONS.md                   # Why each major choice was made
│
├── data/
│   ├── raw/                           # Downloaded FD001 files (gitignored)
│   └── processed/                     # Optional processed cache (gitignored)
│
├── notebooks/
│   ├── 01_eda.ipynb                   # Exploratory data analysis
│   └── 02_modeling_error_analysis.ipynb  # Results, errors, importance
│
├── scripts/
│   ├── download_data.py               # Download FD001 from NASA
│   ├── train_eval.py                  # Run full ML pipeline
│   └── verify_acceptance.py           # Check all requirements pass
│
├── src/cmapss/                        # Reusable pipeline package
│   ├── config.py                      # Paths, RUL cap, window size, seeds
│   ├── download.py                    # Data download logic
│   ├── load.py                        # Load and name columns
│   ├── cleaning.py                    # Drop constant / useless columns
│   ├── features.py                    # RUL labels + rolling features
│   ├── preprocess.py                  # Train-only scaling
│   ├── split.py                       # Engine-wise train/val/test logic
│   ├── models.py                      # LR, RF, XGB + tuning
│   ├── metrics.py                     # MAE, RMSE, NASA score
│   ├── evaluate.py                    # Plots and per-engine errors
│   └── interpret.py                   # Feature importance plots
│
└── reports/                           # Generated after running pipeline
    ├── metrics.json                   # All numeric results
    ├── per_engine_errors.csv          # Error per test engine
    ├── rf_feature_importance.csv
    ├── xgb_feature_importance.csv
    ├── figures/                       # All plots (PNG)
    └── artifacts/                     # Saved models (gitignored)
```

---

## 6. How to set up and run

### Requirements

- **Python 3.10 or 3.11** recommended (`xgboost` may not install on very new Python versions)
- Internet connection (first run only — to download data and install packages)
- ~2–5 minutes CPU time for full training

### Step 1 — Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Packages installed:**

| Package | Role |
|---------|------|
| numpy, pandas | Data handling |
| scikit-learn | Models, scaling, CV, metrics |
| xgboost | Gradient boosting model |
| matplotlib, seaborn | Plots |
| jupyter | Notebooks |
| joblib | Save/load models |
| tqdm | Progress (if used) |

### Step 2 — Download data

```bash
python scripts/download_data.py
```

Downloads from NASA’s official CMAPSS zip (with mirror fallback) into `data/raw/`.

### Step 3 — Run full pipeline

```bash
python scripts/train_eval.py
```

This runs everything: cleaning → features → training → evaluation → plots → saved reports.

### Step 4 — (Optional) Verify everything passed

```bash
python scripts/verify_acceptance.py
```

Prints `[PASS]` / `[FAIL]` for every client requirement check.

### Step 5 — (Optional) Open notebooks

```bash
jupyter notebook notebooks/
```

Notebooks are already executed with saved outputs; you can re-run them if needed.

---

## 7. End-to-end pipeline — every step

Below is **exactly** what happens when you run `python scripts/train_eval.py`, in order.

---

### Step 1: Print data schema

**Code:** `src/cmapss/load.py` → `describe_schema()`

Explains that each row is one cycle, lists settings and sensors, and clarifies train vs test structure.

---

### Step 2: Download data (if missing)

**Code:** `src/cmapss/download.py` → `download_fd001()`

- Tries NASA official zip: `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
- Extracts `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`
- Falls back to public mirrors if NASA URL fails
- Saves files to `data/raw/`

---

### Step 3: Load data

**Code:** `src/cmapss/load.py` → `load_fd001()`

- Reads space-separated text files
- Assigns column names: `unit_id`, `cycle`, `setting_1–3`, `sensor_1–21`
- Returns three objects:
  - `train_raw` — ~20,631 rows (all cycles of 100 training engines)
  - `test_raw` — ~13,096 rows (partial cycles of 100 test engines)
  - `test_rul` — 100 true RUL values (one per test engine)

---

### Step 4: Data cleaning diagnostics

**Code:** `src/cmapss/cleaning.py` → `cleaning_diagnostics()`

Checks the **training** data and identifies:

| Check | Result on FD001 |
|-------|-----------------|
| Missing values | 0 |
| Constant sensors | `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19` |
| Constant settings | `setting_3` |
| Kept sensors | 15 sensors |
| Kept settings | `setting_1`, `setting_2` |

**Why drop them?** On FD001, these columns do not change. They add no information and can add noise.

---

### Step 5: Apply cleaning + build features (training data)

**Code:** `src/cmapss/features.py` → `prepare_frame(..., add_rul=True)`

Sub-steps:

#### 5a. Drop useless columns
Uses cleaning report from Step 4.

#### 5b. Create RUL target (training only)

```
RUL_uncapped = max_cycle(unit) - cycle
RUL = min(RUL_uncapped, 125)   # cap at 125 for training
```

**Why cap at 125?**  
Early in an engine’s life, RUL is very high and flat. Capping stops the model from over-focusing on “healthy” cycles. Test evaluation still uses **uncapped** true RUL.

#### 5c. Rolling / window features

For each kept sensor and setting, compute over the **last 5 cycles** (causal — no future data):

| Feature suffix | Meaning |
|----------------|---------|
| `_roll_mean` | Average over window |
| `_roll_std` | Standard deviation over window |
| `_roll_slope` | Trend (increasing/decreasing) over window |

**Example:** `sensor_4_roll_mean` = rolling average of sensor 4 over past 5 cycles.

**Total features:** 68  
(17 base signals × 4: raw + mean + std + slope)

#### 5d. Remove invalid rows
Drop rows with NaN or infinite values in features or target.

---

### Step 6: Apply cleaning + features (test data)

**Code:** `prepare_frame(..., add_rul=False)`

Same cleaning and rolling features as training, but **no RUL label** is added (true RUL comes from `RUL_FD001.txt` separately).

---

### Step 7: Engine-wise train / validation split

**Code:** `src/cmapss/split.py` → `engine_train_val_split()`

- Uses `GroupShuffleSplit` grouped by `unit_id`
- **80% of engines → train** (80 engines)
- **20% of engines → validation** (20 engines)
- **No engine appears in both** train and validation

**Why?** Rows from the same engine are correlated. Random row splits would leak information and make validation scores look artificially good.

---

### Step 8: Prepare feature matrices

Extract:
- `X_train`, `y_train` — training engine rows
- `X_val`, `y_val` — validation engine rows
- `X_all`, `y_all` — all training-file rows (for final refit before test)

Target column: `RUL` (capped at 125 for training).

---

### Step 9: Train baseline — Linear Regression

**Code:** `src/cmapss/models.py` → `baseline_linear()`

- Pipeline: `StandardScaler` → `LinearRegression`
- Scaler is **fit on training engines only**
- Trained on `X_train`, `y_train`
- Evaluated on validation engines (`X_val`, `y_val`)

**Role:** Simple baseline every stronger model should beat.

---

### Step 10: Tune and train Random Forest

**Code:** `src/cmapss/models.py` → `tune_random_forest()`

- Uses `RandomizedSearchCV` with **GroupKFold** (3 folds, grouped by engine)
- Search runs on **training engines only** (validation engines held out)
- 12 random hyperparameter combinations tried
- Best params saved and model evaluated on validation

**Best params found (this run):**
```json
{
  "n_estimators": 200,
  "min_samples_leaf": 2,
  "max_features": "sqrt",
  "max_depth": 8
}
```

---

### Step 11: Tune and train XGBoost

**Code:** `src/cmapss/models.py` → `tune_xgboost()`

Same group-aware tuning approach as Random Forest.

**Best params found (this run):**
```json
{
  "subsample": 0.7,
  "n_estimators": 200,
  "min_child_weight": 1,
  "max_depth": 4,
  "learning_rate": 0.05,
  "colsample_bytree": 0.7
}
```

---

### Step 12: Refit all models on full training file

After tuning, all three models are **retrained on all 100 training engines** (train + val combined) using the chosen hyperparameters, before official test evaluation.

This uses maximum training data for the final test prediction.

---

### Step 13: Official NASA test evaluation

**Code:** `src/cmapss/split.py` → `last_cycle_per_engine()`

For each of the 100 test engines:
1. Take only the **last observed cycle** row
2. Predict RUL from that row’s features
3. Compare prediction to true RUL from `RUL_FD001.txt`

This matches the standard C-MAPSS benchmark evaluation protocol.

---

### Step 14: Compute metrics for all models

**Code:** `src/cmapss/metrics.py`

For each model on validation and test:
- **MAE** — mean absolute error (cycles)
- **RMSE** — root mean squared error (cycles)
- **NASA_score** — asymmetric penalty (lower is better)

---

### Step 15: Generate plots

**Code:** `src/cmapss/evaluate.py`

For each model (Linear Regression, Random Forest, XGBoost):

| Plot file | What it shows |
|-----------|---------------|
| `{model}_pred_vs_actual.png` | Predicted RUL vs true RUL scatter |
| `{model}_residuals.png` | Histogram of prediction errors |
| `{model}_error_vs_rul.png` | Error vs true RUL (where model fails) |

Plus:
- `model_comparison.png` — bar chart comparing all 3 models on test

---

### Step 16: Error analysis

**Code:** `per_engine_errors()` in `evaluate.py`

For the **best model by test RMSE** (Random Forest in this run):

- Saves `reports/per_engine_errors.csv` with columns:
  - `unit_id`, `true_RUL`, `pred_RUL`, `error`, `abs_error`
- Computes:
  - Mean signed error (bias: late vs early)
  - % late predictions (pred > true)
  - % early predictions (pred < true)
  - Worst 5 engines by absolute error

---

### Step 17: Model interpretation

**Code:** `src/cmapss/interpret.py`

- Extracts feature importance from Random Forest and XGBoost
- Saves top-20 features to CSV
- Saves importance bar charts to PNG

Shows **which sensors / rolling features** drive predictions most.

---

### Step 18: Save artifacts

**Location:** `reports/artifacts/` (gitignored)

| File | Contents |
|------|----------|
| `linear_regression.joblib` | Trained LR pipeline |
| `random_forest.joblib` | Trained RF model |
| `xgboost.joblib` | Trained XGB model |
| `feature_cols.joblib` | List of 68 feature names |
| `cleaning_report.joblib` | Which columns were dropped |
| `train_scaler.joblib` | Scaler fit on train engines only |

---

### Step 19: Write summary JSON

**File:** `reports/metrics.json`

Contains:
- Cleaning summary
- Validation metrics (all 3 models)
- Test metrics (all 3 models)
- Best hyperparameters
- Error analysis summary
- Top 10 features per tree model

---

## 8. Models used

| Model | Type | Why used |
|-------|------|----------|
| **Linear Regression** | Linear baseline | Simple, interpretable reference point |
| **Random Forest** | Ensemble of decision trees | Handles non-linear sensor interactions |
| **XGBoost** | Gradient boosted trees | Strong tabular model, common in industry |

**Not used (out of scope):** LSTM, deep learning, FD002–FD004 subsets, API deployment.

### Preprocessing per model

| Model | Scaling |
|-------|---------|
| Linear Regression | Yes — `StandardScaler` inside Pipeline |
| Random Forest | No — trees are scale-invariant |
| XGBoost | No |

---

## 9. Evaluation metrics explained

### MAE (Mean Absolute Error)

```
Average of |predicted RUL - true RUL|
```

**Unit:** cycles  
**Lower is better**  
**Example:** MAE = 13.38 means predictions are off by ~13 cycles on average.

---

### RMSE (Root Mean Squared Error)

Like MAE but **punishes large errors more heavily**.

**Unit:** cycles  
**Lower is better**

---

### NASA asymmetric score

Used in the PHM 2008 competition. Penalizes **late predictions** (thinking engine is healthier than it is) more than **early predictions**.

```
error = predicted - true

If error < 0 (early):  penalty = exp(-error/13) - 1
If error >= 0 (late):  penalty = exp(error/10) - 1

NASA score = sum of penalties across all test engines
```

**Lower is better.**

**Why it matters:** In maintenance, predicting failure too late is often more dangerous than predicting too early.

---

### Validation vs test metrics

| Split | Purpose |
|-------|---------|
| **Validation** | Held-out engines from training file — used during development/tuning |
| **Test** | Official NASA test set — final honest score, used once |

Note: Validation NASA scores look very large because they sum over **many rows per engine**. Test NASA score sums over **100 engines** (one prediction each).

---

## 10. All outputs produced

After running `python scripts/train_eval.py`:

### JSON / CSV reports

| File | Description |
|------|-------------|
| `reports/metrics.json` | Complete numeric summary — cleaning, val metrics, test metrics, tuning params, error analysis, top features |
| `reports/per_engine_errors.csv` | One row per test engine: true RUL, predicted RUL, error |
| `reports/rf_feature_importance.csv` | Top 20 features for Random Forest |
| `reports/xgb_feature_importance.csv` | Top 20 features for XGBoost |

### Plot files (`reports/figures/`)

| File | Description |
|------|-------------|
| `model_comparison.png` | Bar chart: MAE, RMSE, NASA score for all 3 models |
| `linearregression_pred_vs_actual.png` | LR: predicted vs true RUL |
| `linearregression_residuals.png` | LR: error distribution |
| `linearregression_error_vs_rul.png` | LR: error vs true RUL |
| `randomforest_pred_vs_actual.png` | RF: predicted vs true RUL |
| `randomforest_residuals.png` | RF: error distribution |
| `randomforest_error_vs_rul.png` | RF: error vs true RUL |
| `xgboost_pred_vs_actual.png` | XGB: predicted vs true RUL |
| `xgboost_residuals.png` | XGB: error distribution |
| `xgboost_error_vs_rul.png` | XGB: error vs true RUL |
| `rf_importance.png` | Random Forest feature importance chart |
| `xgb_importance.png` | XGBoost feature importance chart |

### Model artifacts (`reports/artifacts/` — not in git)

Saved trained models for reuse or deployment experiments.

### Console output

When you run `train_eval.py`, the terminal prints:
- Cleaning report
- Engine split sizes
- Validation metrics per model
- Best hyperparameters
- Test metrics per model
- Worst 5 engines by error
- Path to `metrics.json`

---

## 11. Latest results (from this repo)

### Validation (20 held-out training engines)

| Model | MAE | RMSE | NASA score |
|-------|-----|------|------------|
| Linear Regression | 15.86 | 19.77 | 26387 |
| Random Forest | 11.89 | 16.33 | 28845 |
| XGBoost | 11.44 | 16.04 | 29334 |

On validation rows, XGBoost had the best MAE/RMSE.

### Official test (100 NASA test engines — final report)

| Model | MAE | RMSE | NASA score |
|-------|-----|------|------------|
| Linear Regression | 17.64 | 22.01 | 1414 |
| **Random Forest** | **13.38** | **18.13** | **797** |
| XGBoost | 13.43 | 18.46 | 881 |

**Best model on test:** Random Forest (lowest RMSE and NASA score)

**Key takeaway:** Tree models clearly beat the linear baseline. Random Forest and XGBoost are close; RF wins slightly on the official test set in this run.

---

## 12. Error analysis explained

Best model: **Random Forest**

| Metric | Value | Meaning |
|--------|-------|---------|
| Mean signed error | +3.58 cycles | Model is slightly **late** on average (predicts higher RUL than true) |
| Late predictions | 65% | Predicted RUL > true RUL |
| Early predictions | 35% | Predicted RUL < true RUL |

### Worst 5 test engines

| Engine | True RUL | Predicted RUL | Error |
|--------|----------|---------------|-------|
| 79 | 63 | 113.6 | +50.6 (very late) |
| 27 | 66 | 113.0 | +47.0 (very late) |
| 18 | 28 | 72.5 | +44.5 (very late) |
| 93 | 85 | 41.8 | -43.2 (early) |
| 37 | 21 | 62.7 | +41.7 (very late) |

**Interpretation:** Most big errors are **late predictions** — the model thought engines had more life left than they did. Errors are often harder when the degradation signal is weak or the engine degrades unusually.

Full details: `reports/per_engine_errors.csv`

---

## 13. Model interpretation explained

Feature importance shows which inputs the tree models rely on most.

### Top features — Random Forest

| Feature | Importance |
|---------|------------|
| sensor_4_roll_mean | 0.127 |
| sensor_15_roll_mean | 0.100 |
| sensor_11_roll_mean | 0.094 |
| sensor_20_roll_mean | 0.070 |
| sensor_7_roll_mean | 0.068 |

### Top features — XGBoost

| Feature | Importance |
|---------|------------|
| sensor_4_roll_mean | 0.367 |
| sensor_11_roll_mean | 0.167 |
| sensor_15_roll_mean | 0.130 |

**Pattern:** Rolling **means** of a few sensors dominate — especially sensors 4, 11, and 15. That fits the idea that **recent average sensor behavior** is a strong signal of degradation.

See charts: `reports/figures/rf_importance.png`, `reports/figures/xgb_importance.png`

---

## 14. Notebooks

### `notebooks/01_eda.ipynb`

**Purpose:** Exploratory Data Analysis

**What it covers:**
1. Load and describe FD001 schema
2. Train vs test cycle length distributions
3. Cleaning diagnostics (constant sensors)
4. RUL distribution (capped vs uncapped)
5. Sample sensor trajectories over cycles
6. Correlation heatmap of kept sensors
7. Written takeaways

**Status:** Pre-executed with saved plot outputs.

---

### `notebooks/02_modeling_error_analysis.ipynb`

**Purpose:** Review modeling results after running the pipeline

**What it covers:**
1. Load `reports/metrics.json`
2. Display validation and test comparison tables
3. Show model comparison chart
4. Show best model’s pred vs actual, residuals, error vs RUL plots
5. Per-engine error table and late/early stats
6. Feature importance charts
7. Written notes on findings

**Status:** Pre-executed with saved outputs. Requires `train_eval.py` to have been run first.

---

## 15. Domain risks handled

The client originally asked about healthcare risks (class imbalance, false negatives). For RUL regression, the equivalent risks are:

| Risk | How this project handles it |
|------|----------------------------|
| **Data leakage** | Engine-wise splits; causal rolling windows; scaler fit on train only; test labels used only at final eval |
| **Wrong metrics** | MAE + RMSE + NASA asymmetric score (not accuracy) |
| **Late vs early errors** | NASA score penalizes late predictions; error analysis shows % late vs early |
| **Hard RUL regions** | Error vs true RUL plots; RUL cap during training |
| **Class imbalance** | Not applicable to regression — noted in README; RUL-specific risks used instead |

---

## 16. How to explain this to the client

### One-line summary

> “I built an end-to-end ML pipeline on NASA’s C-MAPSS dataset that predicts engine remaining useful life from sensor time-series data, compares Linear Regression, Random Forest, and XGBoost with proper engine-wise validation, and evaluates using MAE, RMSE, and NASA’s RUL-specific scoring — with full EDA, error analysis, and documentation.”

### Short version (30 seconds)

> “The project predicts how many cycles a jet engine has left before failure, using NASA’s public sensor dataset. I cleaned the data, built rolling features from sensor trends, split by engine to avoid leakage, trained three models, tuned Random Forest and XGBoost, and compared them properly. Random Forest performed best on the official test set with about 13 cycles average error.”

### If they ask “what did you deliver?”

1. Full working code (`src/`, `scripts/`)
2. EDA and analysis notebooks (with outputs)
3. Trained models and all result files
4. README + this guide + decision notes
5. Reproducible run commands
6. Verification script that checks everything

### If they ask “can I run it?”

Yes — on any machine with Python 3.10/3.11:

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/train_eval.py
```

### If they ask “why Random Forest over XGBoost?”

On the official NASA test set, RF had slightly better RMSE (18.13 vs 18.46) and NASA score (797 vs 881). Both beat linear regression clearly. The difference between RF and XGB is small — either would be a reasonable choice.

---

## 17. Verification / testing

Run:

```bash
python scripts/verify_acceptance.py
```

This automatically checks:

- All required files exist
- README has required sections
- All 3 models present in test metrics
- MAE, RMSE, NASA score present for each model
- Error analysis and feature importance present
- Engine-wise split has no overlap
- Rolling features are causal
- NASA score penalizes late more than early
- Preprocessing works train-only
- Notebooks have executed outputs

Expected result: **All acceptance checks passed.**

---

## 18. Limitations and possible extensions

### Current limitations

| Limitation | Detail |
|------------|--------|
| Single subset | FD001 only (1 condition, 1 fault mode) |
| Classical ML only | No LSTM / deep learning |
| Fixed window | Rolling window = 5 cycles |
| CPU training | No GPU required or used |

### Possible next steps (not in this repo)

- Extend to FD002, FD003, FD004 (multi-condition / multi-fault)
- Try LSTM or sequence models on raw time series
- Add uncertainty estimates (prediction intervals)
- Build a simple API or dashboard for live inference
- Cost-sensitive maintenance threshold optimization

---

## Quick reference — commands

```bash
# Setup
pip install -r requirements.txt

# Download NASA data
python scripts/download_data.py

# Run full pipeline (training + evaluation + plots)
python scripts/train_eval.py

# Verify all client requirements
python scripts/verify_acceptance.py

# Open notebooks
jupyter notebook notebooks/
```

---

## Quick reference — key config values

| Setting | Value | Location |
|---------|-------|----------|
| Dataset | FD001 | `src/cmapss/config.py` |
| RUL cap (training) | 125 cycles | `src/cmapss/config.py` |
| Rolling window | 5 cycles | `src/cmapss/config.py` |
| Validation fraction | 20% of engines | `src/cmapss/config.py` |
| Random seed | 42 | `src/cmapss/config.py` |
| Tuning iterations | 12 per model | `src/cmapss/config.py` |
| CV folds (tuning) | 3 (GroupKFold) | `src/cmapss/config.py` |
| Feature count | 68 | Output in `metrics.json` |

---

*Document version: matches pipeline run recorded in `reports/metrics.json`. Re-run `train_eval.py` to refresh numbers if you change config or code.*
