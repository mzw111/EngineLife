# Code Walkthrough

## 1. Execution map

For the full feature comparison and final evaluation, run:

```bash
python scripts/download_data.py
python scripts/eda.py
python scripts/run_experiment.py
python scripts/explain_model.py
python scripts/maintenance_scenarios.py
python scripts/verify_acceptance.py
```

The order matters: the explainer and maintenance simulation consume artifacts
produced by the final experiment. The acceptance script checks those outputs.

## 2. Data and configuration modules

### `src/cmapss/config.py`

Centralizes repository paths, FD001 schema names, `RUL_CAP=125`,
`ROLLING_WINDOW=5`, random seed 42, validation fraction 0.20, GroupKFold count 3,
and randomized-search budget 12. Keeping these values together avoids slightly
different settings across scripts. Change a setting only when the methodology
and documentation are updated with it.

### `src/cmapss/download.py` and `scripts/download_data.py`

The script calls `download_fd001()`. The function skips downloading if all three
expected files already exist and are non-empty, otherwise tries the NASA ZIP
followed by listed mirrors. It writes the train, test, and official RUL text
files into `data/raw/`. The public data files are not tracked in Git.

### `src/cmapss/load.py`

`load_fd001(raw_dir=None)` parses whitespace-delimited rows with the shared
column schema and returns `(train_dataframe, test_dataframe, test_rul_series)`.
The train/test frames contain IDs, cycles, settings, and sensors. The separate
RUL series is the true remaining life at each test engine's last observed
cycle. `describe_schema()` returns a readable description.

### `scripts/eda.py`

The EDA entry point loads FD001, checks missing/duplicate records, records
descriptive statistics, detects constant columns, calculates training sensor
correlations, computes training RUL labels, and writes tables plus six focused
figures. It never uses test RUL labels to select features or models.

The plots use:

- all retained sensor histograms to inspect marginal distributions;
- Pearson correlation on retained training sensors;
- one lifetime observation per training engine;
- deterministic sample trajectories;
- selected sensor averages grouped by uncapped remaining-life bins;
- both uncapped and capped training-label distributions.

Pooled sensor rows are not independent; figures are descriptive, not confidence
intervals or causal claims.

## 3. Cleaning and features

### `src/cmapss/cleaning.py`

- `find_constant_columns(df, cols)` identifies columns with standard deviation
  at or below `1e-9`.
- `cleaning_diagnostics(train)` records missing-value count, constant and
  near-constant sensor, dropped columns, and retained input columns. The
  existing near-constant loop checks sensors; settings are checked for exact
  constancy. The FD001 EDA script independently computes the same relative
  near-constant heuristic across settings and sensors, finding no additional
  columns in this dataset.
- `apply_cleaning(df, report)` applies the training-derived drop list to a
  separate frame.

The full experiment splits engines before calling diagnostics, so the filtering
rule sees only development-training measurements. It uses no target values.

### `src/cmapss/features.py`

- `add_rul_labels(df, cap)` computes each engine's own `max(cycle) - cycle`.
  The uncapped value is retained in `RUL_uncapped`; model target `RUL` is clipped
  to 125 by default.
- `_rolling_slope(values)` computes least-squares slope against within-window
  position. Fewer than two valid points produce zero because no trend is
  estimable.
- `add_rolling_features(df, feature_cols, window)` sorts by engine/cycle, groups
  on engine, and calculates right-aligned rolling mean/std/slope. It includes the
  current cycle and does not include future cycles.
- `feature_column_list(report)` enumerates 17 original columns and, when needed,
  their 51 rolling summaries.
- `prepare_frame(...)` applies cleaning, optional target labeling, and rolling
  feature generation in that order.

At the first row, the partial rolling mean equals the observation. The standard
deviation and slope are zero-filled. Short trajectories use all available prior
rows. Grouping prevents values from a previous engine contaminating a new one.

## 4. Split and model functions

### `src/cmapss/split.py`

- `engine_train_val_split()` uses `GroupShuffleSplit` with `unit_id`.
- `group_kfold_indices()` exposes GroupKFold index pairs.
- `last_cycle_per_engine()` uses `idxmax(cycle)` to retain exactly one final
  observed row per engine.

The test label series is aligned by sorted engine ID only after the final model
and feature family have been chosen.

### `src/cmapss/models.py`

- `baseline_linear()` returns an sklearn pipeline with `StandardScaler` then
  `LinearRegression`. The pipeline ensures scaling is fitted on each training
  fold, rather than preprocessing all rows before cross-validation.
- `random_forest()` and `xgboost_regressor()` create tree regressors with
  reproducible defaults.
- `tune_random_forest()` and `tune_xgboost()` run `RandomizedSearchCV` with
  three-fold `GroupKFold`, explicit engine groups, 12 sampled configurations,
  and negative RMSE as the within-model search score.

Search optimizes RMSE within each model family. The cross-family comparison is
made afterward on the untouched engine-wise validation set using four reported
validation metrics; see the experiment runner.

## 5. Full comparison: `scripts/run_experiment.py`

This script is the core reproducible flow:

1. Load FD001 tables and split complete training engines into development train
   and validation groups.
2. Assert engine IDs do not overlap.
3. Fit cleaning diagnostics on development-training input rows only.
4. Build training and validation frames independently, deriving RUL per engine.
5. Define `raw_sensors` as 17 retained current values and
   `rolling_engineered` as 68 values (raw plus rolling statistics).
6. Reuse exactly the same engine split for both feature families and all three
   regressors.
7. Fit the LR pipeline; run grouped randomized searches for RF and XGBoost.
8. Compute validation MAE, RMSE, NASA score, signed bias, and late/early
   prediction percentages for each of the six candidates.
9. Rank each candidate across NASA score, late-error percentage, MAE, and RMSE.
   The lowest mean rank wins; deterministic tie-breaks favor lower NASA score,
   late-error percentage, MAE, then RMSE.
10. Refit the preselected candidate on all 100 run-to-failure training engines.
11. Only now build test features and predict one final observed cycle per engine.
12. Compare those 100 predictions with the official test RUL labels once for the
    selected candidate.
13. Write metrics JSON, per-engine errors, model artifacts, plots, and tree
    feature-importance diagnostics.

The selection method deliberately uses validation only. The official test result
is a final estimate for the frozen selection, not a way to choose the next
candidate. The equal-rank rule is a transparent baseline when no client-approved
cost ratio exists; it is not the final word on operational risk.

## 6. Metrics and plots

### `src/cmapss/metrics.py`

- `regression_metrics()` returns MAE, RMSE, and summed NASA score.
- `nasa_score()` computes asymmetric exponential penalties from
  `d = predicted - true`. Positive `d` (late/optimistic RUL) receives scale 10;
  negative `d` (early/conservative) receives scale 13.

MAE summarizes typical absolute cycles of error. RMSE gives large errors extra
weight. NASA score explicitly encodes unequal directions of error, but its sum
depends on the number of cases; compare it only across models evaluated on the
same set.

### `src/cmapss/evaluate.py`

`evaluate_predictions()` reports error metrics plus signed bias and fractions of
late/early predictions. Plot helpers save predicted-vs-actual, residual, and
error-vs-true-RUL charts. `per_engine_errors()` pairs IDs with actual/predicted
RUL and signed/absolute errors. `save_comparison_bar()` plots validation
candidate comparisons.

## 7. Explainability and business extensions

### `src/cmapss/interpret.py` and `scripts/explain_model.py`

The existing helper extracts impurity importance from RF/XGBoost. This is a
split-usage summary, not an explanation of how a feature moves a particular
prediction. `explain_model.py` applies SHAP to the frozen selected model, writes
global/per-family importance, plots a deterministic single-engine explanation,
and compares with native tree importance where possible. See
`docs/PROJECT_PRESENTATION.md` and the generated `reports/shap_report.json` after
the script runs.

### `src/cmapss/business.py` and `scripts/maintenance_scenarios.py`

`MaintenanceAssumptions` validates configurable thresholds, service cost,
near-term risk horizon, and service capacity. `prioritize_engines()` assigns
priority groups using predicted RUL only. `simulate_budgets()` estimates how many
engines fit in a budget and measures retrospective near-term-risk capture using
test ground truth after dispatch order is fixed. It does not claim prevented
failures or savings.

## 8. Output map

| Output | Meaning |
|---|---|
| `reports/eda_summary.json` | Dataset dimensions and integrity statistics |
| `reports/eda_feature_summary.csv` | Per-column descriptive statistics |
| `reports/feature_experiment_metrics.json` | Six validation candidates, selection, and one selected test evaluation |
| `reports/selected_per_engine_errors.csv` | Per-test-engine final-model predictions and errors |
| `reports/artifacts/selected_model.joblib` | Frozen selected model refit on all training-file engines |
| `reports/shap_*.csv/json` | SHAP global and example attribution outputs |
| `reports/maintenance_*.csv/json` | Ranked scenarios and configurable budget allocation |

## 9. Alternatives and common mistakes

- **Random row split instead of engine groups:** leaks engine-specific history.
- **Centered rolling windows:** use future cycles and make historical forecasts
  unrealistically easy.
- **Scaler before split:** lets held-out feature distributions influence
  transformations; use an sklearn pipeline.
- **Using official test score to pick a model:** turns the test set into
  validation; select on validation first.
- **Assuming the cap is physical truth:** 125 is a target transformation, not a
  failure threshold.
- **Interpreting feature importance causally:** sensor importance is not proof
  of a physical mechanism.
- **Reporting savings from maintenance simulation:** no failure cost or
  intervention-effect data exist in this benchmark.

## Interview prompt

Explain why the rolling mean and slope for the first cycle are zero/partial-window
values rather than fabricated prior measurements. Then describe how you would
change the policy if test-time sensor readings can arrive out of order or be
missing.
