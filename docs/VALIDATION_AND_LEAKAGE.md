# Validation and Data Leakage Audit

## Why the split unit is an engine

Rows are repeated observations from the same physical engine. A random row split
would put an engine's adjacent cycles and characteristic sensor levels in both
training and validation. That tests interpolation on familiar engines rather than
generalization to unseen engines. Validation and cross-validation therefore group
by `unit_id`.

## Current experiment protocol

`python scripts/run_experiment.py` is the strict feature-comparison protocol.

1. Split complete training-file engines into development-training and validation
   groups with `GroupShuffleSplit` (80/20, random seed 42).
2. Assert that the sets of engine IDs are disjoint.
3. Fit constant/near-constant diagnostics using only the development-training
   trajectories. Apply those same retained columns to validation and test.
4. Construct labels and causal features separately within each engine.
5. Compare 17 original inputs with 68 rolling-engineered inputs on the same
   engine split.
6. Fit each tree model's randomized hyperparameter search with three-fold
   `GroupKFold` on development-training engines only. The held-out validation
   engines and official test engines are not passed to `fit()` or `RandomizedSearchCV`.
7. Rank candidate configurations by the mean rank across validation NASA score,
   late-prediction percentage, MAE, and RMSE. A lower mean rank is preferred;
   ties use NASA score, late-error rate, MAE, and RMSE in that order. This avoids
   choosing on a single reported metric and gives asymmetric late errors explicit
   weight. Equal metric ranks are a transparent starting point, not a learned
   business cost ratio.
8. Fix the selected candidate, refit it on all 100 run-to-failure training
   engines, then build test features and evaluate the final observed cycle per
   test engine against the official RUL labels.

The official test files are loaded together by the existing loader, but the
experiment does not construct test features, call `predict()`, or read the test
RUL values for a metric until the candidate and feature representation have been
selected. Test data are not used in hyperparameter search or model selection.

## Leakage checklist

| Potential leakage | Evidence / prevention |
|---|---|
| Same engine appears in train and validation | `engine_train_val_split()` groups on `unit_id`; the experiment asserts disjoint IDs before fitting. |
| Same engine appears in different CV folds | RF/XGBoost use `GroupKFold` with `groups_train`; every fold is engine-grouped. |
| Test engines tune hyperparameters | Search calls receive only development-training `X`, `y`, and group IDs. Test features are built after model selection. |
| Test labels select the model | Selection uses validation metrics only. Official labels are used only for the final selected model's metrics and error report. |
| Scaler sees validation/test data | Linear Regression contains `StandardScaler` inside an sklearn `Pipeline`; each fit learns scaling parameters from that fit's training rows. Tree models do not require scaling. |
| Feature selection sees validation/test labels | Constant/near-constant filtering uses only the development-training input rows and does not use any target. Its results are frozen and applied to validation/test. |
| A label uses future information | RUL is an offline supervised target (`engine max cycle - current cycle`) for complete training trajectories; no target column is included in `feature_column_list()`. Test labels come from NASA's final-cycle RUL file and are not a feature. |
| Rolling feature sees a future reading | Data are sorted by engine/cycle; pandas rolling is right-aligned, includes current and preceding cycles, and is grouped per engine. No centered window or negative shift is used. |
| Rolling window crosses engine boundary | Each rolling operation is applied after `groupby("unit_id")`. Test trajectories use the same per-engine grouping. |
| Validation labels use other engines' failure cycles | `add_rul_labels()` groups by `unit_id`; each target uses that engine's own observed last cycle. |
| Test row is not the benchmark prediction point | `last_cycle_per_engine()` chooses the row at `idxmax(cycle)`, sorts by engine ID, and the experiment asserts one prediction row per RUL label. |
| Test is repeatedly consulted during iteration | The new experiment evaluates only the validation candidates before selecting one. It writes one official-test metric row for the preselected final model. Do not iterate model decisions using that test result. |

## Preprocessing and edge cases

- The FD001 download contains zero missing values and exact duplicate records or
  `(unit_id, cycle)` keys in both splits. The EDA script checks these properties.
- Since this dataset has no missing sensor values, no imputation is fitted. If a
  production feed has missing readings, imputation must be causal and fitted
  without future observations; the current pipeline intentionally does not invent
  such policy.
- A training-only cleaner drops constant columns. Near-constant filtering uses a
  fixed relative spread heuristic, not target association. The removed columns
  are recorded in output metrics.
- The target is capped at 125 only for training/validation model fitting. The
  official NASA test RUL labels remain uncapped.
- The first rolling mean uses the current observation; first-cycle standard
  deviation and slope are zero because they are not estimable with one value.
  Windows shorter than five use the available per-engine history.
- No engine ID is a feature. Cycle is used for ordering and target construction,
  but is not included in the model's predictor list.

## Existing `train_eval.py` vs strict experiment runner

`scripts/train_eval.py` retains the earlier rolling-feature-only benchmark
pipeline and now selects its error-analysis model using validation metrics rather
than test RMSE. For a strict raw-versus-engineered comparison and final one-model
test evaluation, use `scripts/run_experiment.py`. Avoid using test metrics from
either run to change the model, thresholds, or features and then reporting the
same test set as an untouched final estimate.

## Reproducibility and residual risk

The split seed, feature counts, CV split count, selection metrics, selected
candidate, and parameters are written to `reports/feature_experiment_metrics.json`.
Randomized searches and models use seed 42. The official test set is one fixed
benchmark of 100 engines, so its score has uncertainty and may not represent
future fleets. A stronger estimate would use repeated grouped validation or
additional C-MAPSS subsets, while preserving FD001 test as a final benchmark.

The leakage checks establish temporal and entity boundaries in this offline
benchmark. They do not prove that the simulator, NASA train/test process, or
future operational data match real-world maintenance conditions.
