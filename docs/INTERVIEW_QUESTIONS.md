# C-MAPSS RUL Interview Questions and Answers

Use the short answers as a starting point. In an interview, state the assumption,
explain the choice, and mention a limitation rather than presenting a benchmark
result as a universal guarantee.

## Dataset and problem framing

### 1. What is Remaining Useful Life?
RUL is the number of usage cycles remaining until an asset reaches its defined
failure point. In FD001, each training engine runs to failure, so its label at
cycle `t` is its final observed cycle minus `t`.

### 2. What does one row of C-MAPSS represent?
One engine's operating settings and sensor readings during one cycle. Rows from
the same engine are sequential and statistically related.

### 3. How do training and test files differ?
Training trajectories end at failure and support cycle-level labels. Test
trajectories stop early; the separate RUL file gives remaining life only at each
test engine's final observed cycle.

### 4. Why start with FD001?
FD001 has one operating condition and one simulated fault mode, reducing
heterogeneity while making the pipeline easier to reason about. It does not show
that a model will generalize to other subsets or real aircraft fleets.

### 5. What are the main data dimensions?
The downloaded training table has 20,631 rows across 100 engines and 26 columns;
test has 13,096 rows across 100 engines. Columns include two identifiers, three
settings, and 21 sensors.

### 6. Why is engine ID not a model feature?
It is a dataset identity, not a sensor measurement or causal indicator of wear.
Using it can let a model memorize identities and may not transfer to unseen
engines.

## Statistics and EDA

### 7. Why inspect distributions before modeling?
They reveal scale, skew, outliers, limited variation, and potential data-quality
issues. Those facts inform transformations and feature selection.

### 8. What does a constant feature mean?
It has no observed variation in the training data, so a model cannot use it to
separate training examples. The FD001 cleaner drops seven constant settings or
sensors.

### 9. Does a near-constant feature always need to be removed?
No. The threshold is a heuristic. A small but reliable change could still be
predictive; compare models or use domain knowledge and validate feature removal.

### 10. What did the correlation heatmap show?
The strongest retained pair was sensor 9/sensor 14 at absolute Pearson `r` about
0.963. Correlated inputs can be redundant, especially for linear regression,
and can share importance, but correlation does not establish a causal mechanism.

### 11. Why can pooled sensor histograms be misleading?
They discard time order and pool repeated measurements from engines. A
multimodal or wide distribution might reflect engine stage or trajectory
variation, not a single population distribution.

### 12. What is the observed lifetime range?
Training lifetimes span 128 to 362 cycles, with median 199 and mean 206.31. This
shows substantial variation and argues against assuming one fixed life for all
engines.

### 13. How do you compare healthy and degrading data?
Use the training-derived RUL labels to define explicit intervals, then compare
sensor distributions or trends across those intervals. Keep in mind these are
observational group differences, not causal effects.

## Regression and targets

### 14. Why is this a regression task?
The target is a numeric number of cycles remaining. A classification task such as
"fail within 20 cycles" can be useful for actioning, but it changes the target
and loses some ranking information.

### 15. How is RUL calculated?
For each engine independently, `RUL = max(cycle for that engine) - current
cycle`. Grouping is essential: using a global maximum would create incorrect
labels.

### 16. Why cap training RUL at 125?
The cap is a common benchmark assumption that treats very early life as a
healthy plateau and focuses the learner on more actionable degradation. It
reduces distinctions among values above 125 and is not a physical failure limit.

### 17. Why not cap official test RUL?
The benchmark supplies uncapped final-cycle truth. Capping test labels would
change the evaluation target and make results incomparable with the official
protocol.

### 18. What is MAE?
Mean absolute error is the average magnitude of the prediction error in cycles.
It is easy to interpret but gives each absolute error linearly.

### 19. What is RMSE?
Root mean squared error is the square root of the average squared error. Large
misses count more heavily than under MAE, which is useful when large deviations
are particularly concerning.

### 20. What is the NASA asymmetric score?
It sums an exponential penalty based on `d = predicted - actual`. Positive `d`
means overpredicting remaining life (late/optimistic); its penalty grows faster
than the penalty for an equal-magnitude underprediction.

### 21. Why report multiple metrics?
MAE summarizes typical error, RMSE highlights large errors, and NASA score
encodes direction-dependent risk. A model can rank differently under each, so a
decision should consider all plus operational consequences.

### 22. Why can NASA score values not be compared across differently sized sets?
It is a sum. More observations typically produce a larger total; compare models
on the same rows, or report a per-case normalization if comparing different
sample counts.

## Feature engineering and time series

### 23. What does a rolling mean contribute?
It smooths short-term noise and describes recent sensor level using recent
observations.

### 24. What does rolling standard deviation contribute?
It measures recent variability. A change in instability may provide information
not captured by the mean alone.

### 25. What does rolling slope contribute?
It estimates the direction and rate of recent change. A positive or negative
slope can encode early degradation trends; meaning depends on sensor behavior.

### 26. Why is the window causal?
At a prediction time, future readings are unavailable. A right-aligned window
includes current and earlier cycles only, matching the information available at
inference.

### 27. What happens at the first engine cycle?
Only the current value is available, so rolling mean equals that value. Standard
deviation and slope are set to zero because they cannot be estimated from one
observation.

### 28. Can rolling windows cross engine boundaries?
Not here: the data are grouped by `unit_id` before rolling. Without grouping, the
last values from one engine could contaminate the next engine's features.

### 29. Why keep raw values alongside rolling summaries?
Raw values preserve the current reading; rolling summaries add temporal context.
The feature experiment tests whether this additional context helps on identical
engine splits.

### 30. What is the trade-off of 68 features versus 17?
Rolling features add level/trend/variance information but quadruple the columns,
increase correlation and computation, and may overfit. Only grouped validation
can establish whether they help.

## Leakage and validation

### 31. Why split by engine rather than row?
Rows from one engine share trajectory and characteristics. A random row split
leaks related observations across train and validation, overstating
generalization to new engines.

### 32. Why use GroupKFold during hyperparameter tuning?
It ensures every validation fold contains engines absent from its corresponding
training fold. This aligns tuning with the new-engine generalization goal.

### 33. Is it okay to refit on train plus validation after model selection?
Yes, once model and features are fixed using validation, refitting on all
development training data uses more labeled examples before final test scoring.
Do not then reuse the same validation score as an unbiased estimate of that
refitted model.

### 34. How is scaler leakage prevented?
The scaler is inside the Linear Regression sklearn pipeline. Each fold fits it
only on that fold's training rows, then transforms held-out rows.

### 35. Can feature selection leak?
Yes, if it uses labels or statistics computed with validation/test data before
splitting. Here the strict experiment fits constant/near-constant filtering on
development-training features only and does not use targets.

### 36. How is test leakage prevented?
The six candidates are ranked on validation. The feature family and model are
then fixed and refit on all run-to-failure training engines. Only afterward are
test predictions and test metrics produced.

### 37. Why predict only the final observed test cycle?
The official RUL file labels remaining life at the final cycle of each partial
test trajectory. Earlier test cycles do not have corresponding official labels
in that file.

### 38. Does splitting by engine solve all temporal leakage?
No. Rolling feature construction must also be causal, labels must be grouped per
engine, and transformations must be fit only on training data. Those controls
are separate checks.

## Models and tuning

### 39. Why use Linear Regression as a baseline?
It is simple, fast, and provides a useful benchmark for whether nonlinear models
and feature engineering add value. Its linearity may underfit nonlinear
degradation behavior.

### 40. How does Random Forest work?
It averages predictions from many decision trees trained on bootstrapped data
and feature subsets. Averaging reduces variance but the ensemble can be less
extrapolative outside the training target range.

### 41. How does XGBoost differ from Random Forest?
XGBoost builds trees sequentially, with each new tree correcting residual
structure from previous trees and using regularization. It can fit complex
patterns but requires careful tuning and can overfit.

### 42. What parameters were tuned?
The existing randomized searches vary tree count, depth, learning rate for
boosting, subsampling, column subsampling, and leaf/child constraints. GroupKFold
validation uses RMSE within each family.

### 43. Why not use an LSTM?
The dataset has only 100 training engines in FD001, while rolling summaries and
tree models provide a simpler, more interpretable baseline. Deep learning could
be explored later with careful grouped validation and sufficient data.

## Explainability and business

### 44. What does a SHAP value mean?
It attributes the difference between a model prediction and a background
reference prediction among features under a specific feature-dependence
assumption. It explains model behavior, not physical causality.

### 45. Why can SHAP values be unstable for correlated sensors?
Several correlated features can provide overlapping information. Depending on
the explainer and background, attribution may be shared differently among them.

### 46. How does SHAP differ from impurity-based importance?
Impurity importance counts how much tree splits reduce an objective across the
forest/boosted model. SHAP assigns contributions to observations and can show
direction; both are model-dependent and neither proves causation.

### 47. How does the priority framework use RUL?
It maps predicted RUL into configurable urgency bands, ranks lower predicted RUL
first within tiers, and allocates whole engines to configurable budgets.

### 48. Are budget outputs financial savings?
No. The code counts service capacity and retrospective near-term-risk capture
under stated assumptions. It lacks service effectiveness, failure costs, and
downtime economics, so it makes no savings claim.

### 49. What data would a client need for an ROI model?
Actual maintenance labor and parts costs, failure/downtime consequences,
intervention effectiveness, lead times, fleet capacity, and operational
constraints, linked to historical decisions and outcomes.

### 50. What is your most important modeling limitation?
FD001 is a small simulated single-condition/single-fault benchmark. Results may
not transfer to multiple operating regimes, fault modes, censoring patterns, or
real maintenance records.

## Difficult follow-ups

### 51. Your cap is 125 cycles. How would you defend that threshold?
I would call it a benchmark modeling choice, not a discovered fact. I would
compare multiple caps and uncapped targets on the same grouped validation splits,
examine metrics by RUL range, and select based on an agreed operational loss.

### 52. The mean-rank rule gives equal weight to all metrics. Why is that right?
It is not universally right; it is a transparent neutral baseline when no
business cost ratio is known. A client should set an explicit cost matrix or
minimum safety constraint, then rerun the model-selection rule on validation.

### 53. If late predictions are more dangerous, why not always choose the lowest
NASA score?
That may be defensible if the score accurately represents the client's costs,
but it can trade off typical error and over-trigger maintenance. I report late
error, MAE, and RMSE alongside NASA and would agree a cost-sensitive threshold
with safety and operations stakeholders.

### 54. Why is your test score not a confidence interval?
It is one fixed sample of 100 engines, and errors can vary by engine. I would
report uncertainty using engine-level bootstrap intervals or repeated grouped
validation, while preserving the official test for a single frozen evaluation.

### 55. Does a rising sensor average prove that sensor is a degradation indicator?
No. It is an association in this simulated dataset. It may be influenced by
operating settings, engine heterogeneity, or the way the simulator generates
trajectories. It needs domain validation.

### 56. How do you handle a test engine with only one cycle?
The partial rolling features fall back to the current reading for the mean and
zero for unestimable standard deviation/slope. A production model should also
consider a minimum-history confidence flag or an explicit short-history
fallback policy.

### 57. Could the validation split be unrepresentative?
Yes. Only 100 engines are available. I would report repeated group splits or
nested grouped CV for model comparison and reserve the official test for one
final result.

### 58. Your search tunes RMSE but compares NASA score. Is that inconsistent?
It is a deliberate two-level process: RMSE gives a stable within-family tuning
objective; the held-out validation comparison evaluates the actual asymmetric
metric plus error rate and magnitude. A future study could tune directly against
a differentiable/appropriate asymmetric objective or custom scorer.

### 59. What if predicted RUL is negative or above plausible life?
The current point model can produce such outputs. The business tier clips
negative RUL to zero only for urgency. Before deployment I would validate
calibration and constraints, document any output clipping, and evaluate its
effect rather than silently altering predictions.

### 60. How would you handle operating-condition shifts in FD002-FD004?
First assess condition distributions and sensor dependence, then consider
condition-aware normalization or models, ensuring transformations are fitted on
training engines and evaluated by held-out engines. Do not assume FD001's
constant-sensor rules transfer.
