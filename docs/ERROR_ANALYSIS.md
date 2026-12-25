# Selected Model Error Analysis

## Scope and frozen model

The analysis uses the validation-selected Random Forest with 68 rolling-engineered
features. Its configuration was selected without official test labels, then
refitted on all 100 run-to-failure training engines. The 100 official test
engines were evaluated at their final observed cycle. The test outcomes below
are post-selection diagnostics; they must not be used to adjust the same model
and then continue calling this test result an untouched estimate.

Outputs:

- Per-engine errors: [`selected_per_engine_errors.csv`](../reports/selected_per_engine_errors.csv)
- Predicted versus actual: [`selected_pred_vs_actual.png`](../reports/figures/selected_pred_vs_actual.png)
- Residuals: [`selected_residuals.png`](../reports/figures/selected_residuals.png)
- Error by true RUL: [`selected_error_vs_rul.png`](../reports/figures/selected_error_vs_rul.png)
- Detailed SHAP report: [`shap_report.json`](../reports/shap_report.json)

## Overall test performance

| Metric | Value | Reading |
|---|---:|---|
| MAE | 12.98 cycles | Typical absolute deviation is about 13 cycles |
| RMSE | 18.15 cycles | Larger errors raise this above MAE |
| NASA score | 927.89 | Sum of asymmetric penalties over the 100 test engines |
| Mean signed error (`pred - true`) | +3.18 cycles | Average prediction is late/optimistic |
| Late predictions | 61 / 100 (61%) | Prediction exceeds true RUL |
| Early predictions | 39 / 100 (39%) | Prediction is below true RUL |
| Within 5 cycles | 38% | Close point estimates |
| Within 10 cycles | 56% | Close point estimates |

The signed residual quantiles are: 5th percentile -26.47, 25th percentile -3.56,
median +3.33, 75th percentile +11.65, and 95th percentile +32.07 cycles. The
smallest and largest residuals are -43.56 and +56.70. Mean absolute error among
late predictions is 13.24 cycles; among early predictions it is 12.56 cycles.

These are engine-level test values from a 100-engine benchmark. They do not
provide a confidence interval or establish performance on a real fleet.

## Error by true RUL range

| True RUL band | Engines | MAE | Mean signed error | Late predictions |
|---|---:|---:|---:|---:|
| 0–20 cycles | 16 | 4.80 | +4.10 | 62.5% |
| 21–50 cycles | 17 | 13.11 | +10.50 | 76.5% |
| 51–100 cycles | 34 | 16.56 | +12.08 | 88.2% |
| Over 100 cycles | 33 | 13.18 | -10.20 | 24.2% |

The largest systematic concern is the mid-life region: among test engines whose
true RUL is 21–100 cycles, errors are mostly late, especially in the 51–100
range. That creates optimistic maintenance lead times. The model performs
better on the near-failure group by MAE, but still predicts late for 10 of those
16 engines.

The model was trained with a target cap of 125 cycles. Eleven test engines have
true RUL above 125 (maximum 145); the selected Random Forest predictions for
those engines range from 94.68 to 123.11. The cap compresses high-RUL training
targets, and a tree ensemble does not extrapolate beyond its training target
range. The resulting conservative errors for some long-RUL test engines are an
expected limitation of this setup, not evidence that the underlying engines are
already degraded.

## Best and worst engine examples

The five largest absolute errors are:

| Engine | True RUL | Predicted RUL | Signed error |
|---:|---:|---:|---:|
| 79 | 63 | 119.70 | +56.70 |
| 27 | 66 | 116.08 | +50.08 |
| 93 | 85 | 41.44 | -43.56 |
| 18 | 28 | 71.23 | +43.23 |
| 45 | 114 | 71.30 | -42.70 |

The best five are engines 76 (absolute error 0.006), 34 (0.195), 9 (0.239), 63
(0.344), and 75 (0.493) cycles. Near-zero errors for a few engines do not imply
that prediction uncertainty is low for the fleet.

The predicted-versus-actual plot shows a general association but considerable
scatter. For larger true RUL, many predictions cluster around 100–123, consistent
with the 125-cycle target cap. The residual histogram has a positive mean and a
wide tail on both sides; a single average error would hide the severe misses.

## Sensor attribution for a difficult prediction

Post-selection SHAP analysis of engine 79 identifies these largest absolute
contributions to its predicted RUL:

- `sensor_9_roll_mean`: +5.55 cycles
- `sensor_14_roll_mean`: +4.35 cycles
- `sensor_9`: +3.32 cycles
- `sensor_14`: +2.65 cycles
- `sensor_4_roll_mean`: +2.02 cycles

The model's background prediction is about 90.42 cycles; the final prediction is
about 119.70 while true test RUL is 63. These positive SHAP contributions mean
the features moved this model's output upward relative to the background. They
do not establish why engine 79 failed earlier or prove a physical causal sensor
mechanism. Sensor 9 and sensor 14 have a training-set Pearson correlation of
about 0.963, so their separate attribution may be shared or unstable.

The feature-level native RF importance also emphasizes rolling means, especially
sensors 4, 15, and 11. SHAP places sensor 9 and sensor 14 rolling means high in
the global ranking. Different importance methods answer different questions:
tree importance counts split utility; SHAP measures prediction contributions
against a chosen background.

## Recommendations and limitations

1. Do not treat this point estimate as an automatic maintenance instruction.
   The late errors in the 21–100 true-RUL groups warrant conservative review.
2. Evaluate lower training caps, an uncapped target, and calibrated uncertainty
   on grouped validation; keep the official test frozen for one final comparison.
3. If the safety/business objective prioritizes avoiding late estimates, agree
   the cost ratio or a safety constraint before tuning a cost-sensitive decision
   policy. Do not tune from this test set.
4. Inspect the sensor traces and equipment records for the largest misses in a
   real application. This simulator has no maintenance logs or physical root
   cause evidence.
5. Add repeated group validation or engine-level bootstrap intervals to quantify
   uncertainty. One test set of 100 engines is a limited estimate.

## Teaching notes

**Why does RMSE exceed MAE?** A few large residuals receive squared penalties,
which increases RMSE relative to the average absolute error.

**Why can an engine be an outlier even when top features look normal?** RUL may
depend on interactions, unobserved degradation state, or simulator variation.
Feature attributions explain the fitted model's response, not the complete
physical system.

**What does positive residual mean?** Here residual is `predicted - actual`.
Positive is late/optimistic and can cause maintenance to be scheduled too late;
negative is early/conservative and can lead to unnecessary service.
