# Project Progress

## Status

Phases 2–10 are implemented with generated FD001 results and documentation.
Final repository checks passed.

## Delivered

- Data-backed EDA, integrity checks, plots, and sensor/trajectory interpretation.
- Feature engineering with per-engine causal rolling mean, standard deviation,
  and slope; capped training RUL.
- Engine-grouped raw-versus-engineered comparison of Linear Regression, Random
  Forest, and XGBoost, including GroupKFold tuning.
- Validation-only model selection followed by one official test evaluation on
  each engine's final observed cycle.
- Per-engine error analysis and SHAP global/local explanations.
- Configurable maintenance priorities and budget simulation, with assumptions
  separated from model outputs and no unsupported savings claims.
- Presentation, interview questions, code walkthrough, five business cases,
  leakage documentation, and updated README/project guide.

## Verified dataset and model results

- FD001 train has 20,631 rows across 100 run-to-failure engines; official test
  has 13,096 rows across 100 partial engines and 100 RUL labels.
- No missing values, exact duplicate rows, or duplicate `(unit_id, cycle)` keys
  were observed. Seven columns are constant and excluded.
- Selected validation candidate: Random Forest with 68 rolling-engineered
  features. Validation MAE 11.48, RMSE 16.04, NASA score 28,003.01.
- Official test: MAE 12.98, RMSE 18.15, NASA score 927.89. Mean signed error is
  +3.18 cycles, with 61% late predictions. These test results are final
  evaluation, not tuning inputs.
- Eleven official test engines have RUL above the 125-cycle training cap; this
  limits how well capped-target tree regressors can extrapolate high RUL.

## Final checks passed

- `python scripts/verify_acceptance.py`: all acceptance checks passed, including
  engine separation, last-cycle test protocol, causal rolling edge cases,
  SHAP/business outputs, and notebook outputs.
- `python -m compileall -q scripts src`: passed.
- `git diff --check`: passed.
- Refreshed the validation comparison chart and residual quantiles from existing
  generated results without repeating hyperparameter searches.
