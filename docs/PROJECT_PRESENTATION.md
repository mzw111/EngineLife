# Predictive Maintenance from NASA C-MAPSS FD001

## Executive summary

This project predicts remaining useful life (RUL) for a turbofan engine from
cycle-level sensor readings. It compares a linear baseline, Random Forest, and
XGBoost using both 17 original settings/sensor inputs and 68 inputs that add
causal rolling features. Validation holds out whole engines; the official NASA
test set is evaluated only after model/feature selection.

The validation rank rule selected Random Forest with rolling features. On the
100-engine official test set, it achieved MAE 12.98 cycles, RMSE 18.15 cycles,
and NASA asymmetric score 927.89. Its mean signed error was +3.18 cycles and
61% of predictions were late, so this is not ready to be treated as an
autonomous maintenance policy.

## Business problem

Unplanned equipment failure can disrupt service and create safety, downtime, and
replacement costs. Servicing too early also consumes maintenance capacity and
useful asset life. An RUL estimate can support prioritization, but a point
prediction is not a failure guarantee and does not itself specify the action.

## Dataset and scope

NASA C-MAPSS FD001 is a simulated run-to-failure turbofan dataset:

- Training: 20,631 rows, 100 engines, 26 columns.
- Official test: 13,096 partial-trajectory rows, 100 engines.
- Test RUL: 100 labels for the final observed cycle per engine.
- Each row contains an engine ID, cycle, operating settings, and 21 sensor values.

Training lifetime ranges from 128 to 362 cycles, with median 199 and mean 206.31.
There are no missing values, exact duplicate rows, or duplicate engine/cycle
keys in the downloaded files. The seven constant training columns are
`setting_3`, sensors 1, 5, 10, 16, 18, and 19; no additional feature met the
near-constant ratio threshold.

## EDA findings

1. Sensor distributions vary in spread and measurement scale. Scaling is
   important for the linear baseline; tree models do not require standardization.
2. Sensor 9 and sensor 14 have the strongest retained absolute correlation
   (`r = 0.963`). This suggests overlapping information, not causality.
3. Selected sensor averages rise toward end of life: for example sensor 4's
   mean is 1,403.14 in the training region with RUL >125 and 1,424.74 at RUL
   0–20. Pooled averages hide per-engine variation.
4. The engine lifetime distribution is broad, so fixed-life assumptions are
   inappropriate.
5. Training RUL is capped at 125 for fitting. This changes the target above 125;
   it is not a physical lifetime limit.

![Engine life distribution](../reports/figures/eda_engine_lifetimes.png)

![Sensor degradation patterns](../reports/figures/eda_degradation_patterns.png)

## Methodology

### Target and features

For each training engine, uncapped RUL equals its own last cycle minus the
current cycle. Training labels are clipped above 125. Test labels are the NASA
uncapped final-cycle truth.

Retained predictors include 15 sensors and 2 settings. The original matrix has
17 columns. The engineered matrix adds a 5-cycle, per-engine rolling mean,
standard deviation, and least-squares slope for each input, for 68 total
features. Windows are right-aligned, include current data, and use only earlier
cycles; initial/short windows use available history.

### Validation and model selection

`GroupShuffleSplit` holds out 20 of the 100 training engines for validation.
Three-fold `GroupKFold` tunes RF and XGBoost on the remaining 80 engines only.
Constant filtering is learned on those development-training inputs. The linear
model's scaler is part of its sklearn pipeline.

The six candidates are ranked on validation NASA score, late-prediction
percentage, MAE, and RMSE; the lowest unweighted mean rank wins. This gives
multiple measures a role without pretending to know a client's cost ratio.
The selected configuration is refitted on all 100 run-to-failure engines before
the single official-test evaluation.

## Validation results

All rows use the same 20-engine validation holdout. Lower is better for each
metric. NASA score is a sum, comparable here because every candidate is scored
on the same validation rows.

| Candidate | Features | MAE | RMSE | NASA score | Late predictions | Mean rank |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | Original (17) | 16.48 | 20.41 | 28,907.44 | 55.1% | 5.25 |
| Random Forest | Original (17) | 12.34 | 16.83 | 29,911.95 | 40.3% | 4.00 |
| XGBoost | Original (17) | 12.11 | 16.76 | 31,363.64 | 40.5% | 4.00 |
| Linear Regression | Rolling (68) | 15.86 | 19.77 | 26,386.78 | 54.0% | 4.00 |
| **Random Forest** | **Rolling (68)** | **11.48** | **16.04** | **28,003.01** | **38.5%** | **1.25** |
| XGBoost | Rolling (68) | 11.61 | 16.19 | 29,581.20 | 38.8% | 2.50 |

Rolling features improved validation MAE and RMSE for all three model families
on this split. The engineered Random Forest ranks best overall by the declared
multi-metric rule. Linear Regression has the lowest validation NASA score, so
the final choice is not best on every single measure; the multiple metrics and
rank rule make that trade-off visible.

## Official test result

| Selected candidate | MAE | RMSE | NASA score | Mean signed error | Late predictions |
|---|---:|---:|---:|---:|---:|
| Random Forest, rolling engineered | 12.98 | 18.15 | 927.89 | +3.18 cycles | 61% |

This test result is for the frozen selection. Its score should not be used to
choose new features or thresholds and then described as an untouched final
estimate.

![Official test predicted vs actual](../reports/figures/selected_pred_vs_actual.png)

## Error analysis

Test MAE is 4.80 cycles in true RUL 0–20, 13.11 in 21–50, 16.56 in 51–100, and
13.18 over 100. Late predictions occur for 76.5% of the 21–50 group and 88.2%
of the 51–100 group. The average error is +3.18 cycles, but this hides large
individual misses: engine 79 is +56.70 cycles late; engine 93 is -43.56 cycles
early.

Eleven test engines have true RUL above the training cap of 125. The model
predicts 94.68–123.11 for those engines, consistent with the training target
cap and tree-model non-extrapolation. See [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md)
for residual quantiles, ranges, best/worst cases, and a difficult-case
explanation.

## Explainability

SHAP's top global features are `sensor_4_roll_mean`, `sensor_11_roll_mean`,
`sensor_9_roll_mean`, `sensor_15_roll_mean`, and `sensor_14_roll_mean`. Summed
mean absolute SHAP contribution is largest for rolling means (29.54 in model
output units across features), then raw inputs (8.98), rolling standard
deviations (1.27), and rolling slopes (1.05). This describes this fitted model
and selected test distribution, not causal sensor effects.

For difficult engine 79, sensor 9 and sensor 14 rolling means contribute
positively to predicted RUL (about +5.55 and +4.35 cycles in the SHAP
decomposition). These sensors are highly correlated, so separate contributions
can be unstable. Native RF importance emphasizes sensor 4, 15, and 11 rolling
means; the two importance methods broadly support the relevance of recent sensor
levels while disagreeing on exact order.

## Business experiment

With illustrative thresholds of 20/50/100 cycles and assumed $1,000 per service,
the model places 13 engines in urgent, 15 high, 27 planned, and 45 monitor.
Budget scenarios service 1, 3, 5, and 10 engines for budgets of $1,000, $3,000,
$5,000, and $10,000. Against official test labels, these allocations include 1,
3, 5, and 10 of the 16 engines with true RUL <=20 cycles, respectively.

This is near-term risk capture under assumed costs, not a financial savings
estimate or proof of failures prevented. Intervention success, downtime and
failure costs, capacity, and operational constraints are absent. See
[BUSINESS_ANALYSIS.md](BUSINESS_ANALYSIS.md).

## Recommendations

1. Use predictions for analyst-reviewed prioritization, not autonomous
   maintenance decisions.
2. Investigate late errors in the 21–100-cycle test ranges and assess more
   conservative thresholds using grouped validation and explicit cost trade-offs.
3. Evaluate target caps/uncapped training and prediction uncertainty before
   proposing a live policy.
4. Validate on FD002–FD004 and operational failure/maintenance data before
   generalizing beyond FD001.
5. Pilot with safety review and compare against existing maintenance policy.

## Limitations and future work

- FD001 is simulated, single-condition, and single-fault; real fleets vary more.
- There are only 100 independent training engines and 100 official test engines.
- Point estimates lack calibrated uncertainty.
- The target cap limits distinctions above 125 and tree models do not extrapolate.
- SHAP and native feature importance are not causal evidence.
- The budget experiment has illustrative parameters and no intervention-outcome
  or cost data.
- Future work: repeated grouped validation, cap sensitivity, uncertainty
  calibration, additional subsets, real maintenance-history linkage, and
  prospective evaluation.

## Reproducibility

Install `requirements.txt`, then follow the commands in [README.md](../README.md).
The machine-readable current results are in
[`feature_experiment_metrics.json`](../reports/feature_experiment_metrics.json);
EDA and SHAP outputs are also retained under `reports/`.
