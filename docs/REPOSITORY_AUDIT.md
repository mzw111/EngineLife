# Repository Audit

## Audit scope

This document records the baseline state inspected before implementation changes begin.
The audit is limited to repository structure, source code, documentation, notebooks,
and existing reports. It does not claim that a pipeline run succeeded in this session
because the raw FD001 files are not currently present.

## Repository architecture

```text
nasa-cmapss-rul-prediction/
├── README.md
├── requirements.txt
├── docs/
│   ├── DECISIONS.md
│   └── PROJECT_GUIDE.md
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling_error_analysis.ipynb
├── scripts/
│   ├── download_data.py
│   ├── train_eval.py
│   └── verify_acceptance.py
├── src/cmapss/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── config.py
│   ├── download.py
│   ├── evaluate.py
│   ├── features.py
│   ├── interpret.py
│   ├── load.py
│   ├── metrics.py
│   ├── models.py
│   ├── preprocess.py
│   └── split.py
├── data/
│   ├── raw/.gitkeep
│   └── processed/.gitkeep
└── reports/
    ├── metrics.json
    ├── per_engine_errors.csv
    ├── rf_feature_importance.csv
    ├── xgb_feature_importance.csv
    └── figures/
```

The implementation is modular: configuration and I/O are separated from cleaning,
feature engineering, splitting, model tuning, evaluation, and interpretation.
The main orchestration script is `scripts/train_eval.py`.

## End-to-end implementation

### Download

`scripts/download_data.py` calls `download_fd001()` in `src/cmapss/download.py`.
The downloader first checks for `train_FD001.txt`, `test_FD001.txt`, and
`RUL_FD001.txt` in `data/raw/`. It then tries the official CMAPSS ZIP and public
mirrors. The data is not committed to Git.

### Load and schema

`src/cmapss/load.py` reads whitespace-separated text files into:

- `unit_id`
- `cycle`
- `setting_1` through `setting_3`
- `sensor_1` through `sensor_21`

The loader removes all-empty trailing columns. It loads the test RUL vector and
casts engine and cycle identifiers to integers.

### Cleaning

`src/cmapss/cleaning.py` reports missing values and identifies constant or
near-constant sensors/settings from the training data. Existing reports show that
seven columns are dropped:

- `setting_3`
- `sensor_1`
- `sensor_5`
- `sensor_10`
- `sensor_16`
- `sensor_18`
- `sensor_19`

The implementation keeps 15 sensors and 2 settings. It does not currently report
duplicate rows or duplicate engine/cycle pairs.

### RUL labeling

`src/cmapss/features.py` computes:

```text
RUL_uncapped = max_cycle_for_engine - current_cycle
RUL = min(RUL_uncapped, 125)
```

The training labels are capped at 125 cycles. Test RUL is loaded directly from
`RUL_FD001.txt` and remains uncapped. The final test value is evaluated only at
the last observed cycle of each test engine.

### Feature engineering

For each retained setting and sensor, `prepare_frame()` creates a causal 5-cycle
rolling mean, rolling standard deviation, and rolling slope. The raw retained
values are also included. This produces 68 input features:

```text
17 base columns * (raw + mean + std + slope) = 68
```

The rolling operations are grouped by `unit_id`, sorted by cycle, use
`min_periods=1`, and never shift in future observations. First-cycle rolling
standard deviation and slope are filled to zero.

### Validation split

`src/cmapss/split.py` uses `GroupShuffleSplit` to hold out 20% of engines.
The split uses `unit_id` as the group, so rows from one engine cannot appear in
both train and validation.

Inside `src/cmapss/models.py`, RF and XGBoost tuning use `GroupKFold` with three
splits on the 80% training-engine subset. Tuning is not performed on the held-out
validation subset or official NASA test set.

### Scaling

Linear regression is implemented as a pipeline containing `StandardScaler` and
`LinearRegression`, so scaling is fit inside the grouped train-side workflow.
The standalone `fit_scaler()` helper is also available and is used by the pipeline
only to persist a training-only scaler artifact.

### Models

The baseline is scaled linear regression. Random Forest and XGBoost receive
randomized GroupKFold tuning with 12 iterations. XGBoost is trained for squared
error; RF and XGB use RMSE as their tuning objective.

The implementation does not currently compare raw sensor features against a
separate engineered feature matrix.

### Evaluation

`src/cmapss/metrics.py` reports:

- MAE: average absolute cycle error.
- RMSE: error magnitude, with extra weight on large mistakes.
- NASA score: asymmetric sum that penalizes late predictions more heavily.

The NASA score defines `d = predicted RUL - true RUL`. A late prediction
(`d >= 0`) is penalized exponentially with scale 10; an early prediction
(`d < 0`) is penalized with scale 13.

### Reports and interpretation

The pipeline writes metrics, per-engine errors, RF/XGB impurity-based feature
importance, model comparison plots, prediction plots, residual plots, error-vs-RUL
plots, and model artifacts. The existing artifact files indicate a previous run,
but raw data are currently absent.

The RF/XGB feature importance is impurity-based. It is useful for a basic ranking,
but it does not demonstrate causality and does not quantify sign or local prediction
effects.

## Existing results in reports

The saved `reports/metrics.json` contains these previously generated values:

| Split | Linear Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Validation MAE | 15.86 | 11.89 | 11.44 |
| Validation RMSE | 19.77 | 16.33 | 16.04 |
| Validation NASA score | 26386.78 | 28844.73 | 29333.73 |
| Test MAE | 17.64 | 13.38 | 13.43 |
| Test RMSE | 22.01 | 18.13 | 18.46 |
| Test NASA score | 1414.08 | 797.07 | 881.42 |

The saved report identifies Random Forest as the test RMSE winner and records a
mean signed error of +3.58 cycles, meaning RF was on average late by 3.58 cycles.
It also reports 65% late predictions and 35% early predictions.

These are audit observations for existing generated files. They are not confirmed
from a new pipeline run in this session.

## Notebook review

`01_eda.ipynb` has 13 cells: 6 code cells and 7 markdown cells. All code cells have
stored outputs. It covers target distribution and example engine degradation
trajectories, but a complete audit should verify that it covers dimensions,
lifetimes, distributions, constant features, correlations, and all required plots.

`02_modeling_error_analysis.ipynb` has 11 cells: 5 code cells and 6 markdown cells.
All code cells have stored outputs. It loads existing metrics and plots, presents
worst-engine examples, and displays feature importance. It does not appear to
implement SHAP or the proposed business prioritisation analysis.

## Potential bugs and implementation risks

1. **Raw data absent:** `data/raw/` contains only `.gitkeep`. The pipeline cannot
   load data or reproduce reports until `scripts/download_data.py` succeeds.
2. **No duplicate-row audit:** missing values are counted, but duplicate rows and
   duplicate `(unit_id, cycle)` keys are not checked.
3. **Near-constant logic is a relative heuristic:** it compares `std/range` to
   `1e-3` and does not provide a threshold in configuration.
4. **No raw-versus-engineered experiment:** the current 68-feature matrix is used
   for all models, so the requested A/B comparison is missing.
5. **Test protocol could hide scaling/label mistakes:** test RUL is loaded before
   model selection in the script, and test labels are present in memory. The code
   does not use them for tuning or feature engineering, but stronger separation in
   a dedicated test function would make the boundary more explicit.
6. **One holdout split only:** validation is one random engine-wise split. Repeated
   split or nested validation would provide a more robust result.
7. **Model-selection metric mismatch:** tuning optimizes RMSE, while final model
   choice in the report can use test RMSE. Validation NASA score is reported but not
   used for model selection.
8. **Refit behaviour:** after tuning, RF/XGB are reset with best parameters and
   refit on all training-file engines, including the validation holdout. This is
   appropriate only after final model selection and must remain separate from
   test evaluation.
9. **Documentation inconsistencies:** README and guide say the pipeline uses scaling
   for linear regression, which is implemented correctly; `fit_scaler()` itself is
   not used to train or predict the baseline.
10. **No SHAP dependency or implementation:** SHAP is not required by `requirements.txt`
    and is absent from source/notebooks.
11. **No business simulation:** priority groups, configurable thresholds, maintenance
    costs, and budget scenarios do not exist yet.
12. **Model persistence:** the saved standalone scaler belongs to the train-only
    80% subset, while each persisted linear pipeline is self-scaling and already
    fitted on all training-file engines after final refit.
13. **Acceptance check limitations:** the acceptance script checks structure, basic
    metrics, rolling causality, and stored outputs, but it is not a full unit test
    suite and it currently cannot pass without raw data.

## Missing experiments and deliverables

- Raw-sensor vs rolling-engineered feature comparison.
- Robust repeated validation or nested tuning.
- Separate test protocol module with explicit test immutability checks.
- SHAP global and individual explanations.
- Deep error analysis beyond worst engines and residual plots.
- Maintenance priority framework and budget simulation.
- Validation/leakage report.
- Error analysis report.
- Project presentation and interview question guide.
- Code walkthrough.
- Business case exercises.
- Updated README based on newly verified results.

## Recommended Phase 2 changes

1. Download and verify the official FD001 files.
2. Add a thorough, reproducible EDA notebook and/or scripts.
3. Add duplicate and engine-length diagnostics.
4. Centralise constant/near-constant thresholds and report their evidence.
5. Add explicit raw-feature and engineered-feature experiment paths.
6. Add assertions that train and validation engine IDs are disjoint.
7. Add a final test-only evaluation function and run it only after model selection.
8. Preserve all existing outputs unless a rerun creates verified replacements.
