# FD001 Exploratory Data Analysis and Feature Engineering

## Reproduce the analysis

With dependencies installed and FD001 files in `data/raw/`, run:

```bash
python scripts/eda.py
```

The script writes machine-readable summaries to `reports/eda_summary.json`,
`reports/eda_feature_summary.csv`, and `reports/eda_degradation_by_rul.csv`. It
generates the plots listed in the summary under `reports/figures/`. Statistics in
this document come from running that script against the downloaded FD001 data.

## Dataset shape and meaning

Each row is one engine's measurement at one cycle. The files contain 26 columns:
engine ID, cycle, three operating settings, and 21 sensor readings.

| Split | Rows | Engines | Columns |
|---|---:|---:|---:|
| Train, run to failure | 20,631 | 100 | 26 |
| Test, partial trajectories | 13,096 | 100 | 26 |
| Test RUL labels | 100 values | 100 | — |

Training cycle values run from 1 through 362 across engines. Training-engine
lifetimes range from 128 to 362 cycles; median lifetime is 199 and mean lifetime
is 206.31 cycles. The test trajectories average 130.96 observed cycles, but their
different stopping points do not mean the underlying engines have shorter lives:
those sequences are intentionally truncated.

`unit_id` is an entity identifier, not a sensor or a usable progression signal.
`cycle` gives elapsed cycles for that engine. Operating settings can influence
readings independently of wear, so treating raw sensor movement as degradation
without context can be misleading. FD001 is a single operating-condition,
single-fault benchmark, which makes these confounders less complex than in the
other C-MAPSS subsets, but does not make sensor correlations causal.

## Data integrity and descriptive statistics

The run found zero missing values, exact duplicate rows, or duplicate
`(unit_id, cycle)` keys in either train or test. These are checks on this copy of
FD001, not guarantees about future incoming data.

Among the 21 sensors and 3 settings, the following seven columns are constant in
the training file: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`,
`sensor_18`, and `sensor_19`. They cannot distinguish one training observation
from another and therefore provide no variation for a fitted model. The current
relative near-constant rule (`std / range < 0.001`) found no additional columns.
`sensor_6` has only two distinct values, but is not constant under that rule; it
is retained rather than dropped based on an undocumented judgment.

The retained signals have different units and ranges. This matters for
distance-based and linear methods: scaling must be fitted on training data and
applied consistently. Tree splits do not generally require standardization.

## Distributions, lifetimes, and target

![Engine lifetime distribution](../reports/figures/eda_engine_lifetimes.png)

The lifetime distribution is not a single fixed duration. A model should not
assume every engine fails at one cycle count. Each training engine's labels are
computed from that engine's own observed final cycle:

```text
RUL_uncapped(unit, cycle) = max_cycle(unit) - cycle
RUL_capped = min(RUL_uncapped, 125)
```

The uncapped training label ranges from 0 to 361 cycles, with a row-level median
of 103. After capping, healthy observations above 125 all share a target of 125.
The cap is a modeling convention intended to reduce emphasis on early-life
differences that may not be distinguishable from wear. It discards information
above the threshold; it is not an observed physical boundary. Test scoring uses
the official uncapped final-cycle labels and must not cap them.

![Training RUL distributions](../reports/figures/eda_rul_distribution.png)

This plot is a row-level distribution, not an engine-level distribution: longer
training runs contribute more rows. The number of observations in early-life
bins and near failure should therefore not be interpreted as a fleet-level
failure probability.

## Sensor distributions and correlation

![Retained sensor distributions](../reports/figures/eda_sensor_distributions.png)

Each panel has its own measurement scale; visual spread should not be compared
between panels by height alone. A narrow distribution can still be predictive
when the difference is systematic. Distributions are pooled over cycles and
engines, so a pooled histogram conceals time order.

![Sensor correlation heatmap](../reports/figures/eda_sensor_correlation.png)

The strongest retained absolute Pearson correlations are sensor 9 with sensor 14
(`r = 0.963`), sensor 11 with sensor 12 (`r = 0.847`), and sensor 4 with sensor 11
(`r = 0.830`). Highly correlated inputs can be redundant for a linear model and
can divide or redistribute tree importance. Correlation is not evidence that one
sensor causes another or that either causes failure. These coefficients pool
repeated time observations from engines, so the usual independent-observation
interpretation of a correlation p-value would not apply here.

## Trajectories and degradation

![Selected engine sensor trajectories](../reports/figures/eda_selected_sensor_trajectories.png)

The trajectory plot shows four retained signals for five deterministic sample
engines. The lines show that noise and per-engine lifetime coexist with gradual
drift; an individual trace should not be mistaken for a universal degradation
curve.

![Sensor averages by remaining life](../reports/figures/eda_degradation_patterns.png)

For a compact comparison, training observations are grouped into five-cycle
uncapped-RUL bins, then averaged. Across all observations, the mean of four
selected sensors differs between observations with RUL above 125 ("early/healthy
region") and observations with RUL at most 20 ("late-life region"):

| Sensor | Mean at RUL >125 | Mean at RUL 0-20 | Change |
|---|---:|---:|---:|
| sensor_2 | 642.398 | 643.473 | +1.075 |
| sensor_4 | 1403.142 | 1424.739 | +21.597 |
| sensor_11 | 47.365 | 48.024 | +0.658 |
| sensor_15 | 8.420 | 8.506 | +0.086 |

The figures show a stronger, nonlinear rise toward end of life for these signals.
This supports testing recent level and trend as features. It does not show that
the four sensors alone identify failure or that their pooled mean is a causal
wear measure. The counts in the compared regions are 8,031 and 2,100 rows,
respectively, so the mean estimates have different sample counts and remain
correlated within engine.

**Business meaning:** sensing patterns can give maintenance teams an earlier
warning than a calendar-only schedule. But the observed signal is imperfect and
varies by engine. Predictions should be treated as decision support, combined
with inspection, safety rules, and operational constraints—not as a guarantee
of the failure date.

## Preprocessing and feature engineering audit

### Missing and duplicate data

There are no missing or duplicate values in the downloaded FD001 train or test
files. `scripts/eda.py` checks these before modeling. Since the current dataset
has no missing values, no imputation method is justified by these data. If a
production stream can have gaps, a separate policy is needed (for example,
causal forward fill with a maximum age plus missingness indicators). Filling
across engines or using future measurements would be invalid.

### Sensor selection

The existing cleaner identifies columns with zero standard deviation and the
documented low `std / range` near-constant heuristic, using the training
trajectory table. The seven constant columns above are excluded from model
inputs. This is target-independent feature filtering. It should be rerun only on
the training partition in a stricter deployment experiment; validation/test
targets are not involved.

### Scaling

The linear baseline wraps `StandardScaler` and `LinearRegression` in an sklearn
pipeline. The scaler is fitted when the model is fitted, and transformed inside
each cross-validation fold. Random Forest and XGBoost use tree splits and do not
need standardization. Do not fit a scaler to the combined train, validation, and
test matrices.

### Raw and engineered feature comparison

After constant-column removal, there are 17 base measurements: 15 sensors and
2 settings.

| Feature representation | Inputs | Count | What it contains |
|---|---|---:|---|
| Original | Retained settings and sensors | 17 | Current cycle's observed values |
| Rolling-engineered | Original plus three rolling summaries per base input | 68 | Raw value, 5-cycle mean, 5-cycle standard deviation, 5-cycle slope |

The table describes feature construction; comparative model scores must be
generated on the same engine-wise validation split before concluding whether
the extra features help. That comparison is run separately from the EDA script.

### Rolling features: intuition and equations

Imagine the last five measurements of one sensor are `[10, 11, 12, 12, 15]`.
The mean gives its recent level; standard deviation summarizes short-term
variability; slope estimates whether the signal is rising or falling. A slope
near zero is stable, positive is increasing, and negative is decreasing. Which
direction signals risk depends on the sensor and should be learned rather than
assumed globally.

For measurement `x_t`, window size `w=5`, and only observations at or before
time `t`, the code computes:

```text
mean_t  = mean(x[max(1, t-w+1) ... t])
std_t   = sample standard deviation over the same observed window
slope_t = least-squares slope of value against within-window cycle index
```

The implementation sorts by `unit_id, cycle`, groups by `unit_id`, and uses a
right-aligned rolling window that includes the current cycle. No `shift(-1)`,
centered window, or future row is used.

At the first cycle, the mean is the current reading; the standard deviation is
filled with 0 because one value has no spread; the slope is filled with 0 because
one point has no direction. For a sequence shorter than five cycles, the
available history is used (`min_periods=1` for mean/std and 2 for slope). These
are intentional edge policies; zeros mean "not estimable yet" and can also be
confused with a genuine zero statistic. A future alternative is to add a
history-count feature or a slope-valid indicator, after validation.

Because the group-by happens before rolling, an engine's first cycle never
borrows the previous engine's final measurements. The same transform is applied
independently to each partial test trajectory. A test engine's last observation
is consequently described by its past and current rows only.

### Why the feature families may help

- **Raw values:** retain current operating state and absolute sensor levels.
- **Rolling mean:** smooths cycle-to-cycle noise and emphasizes a recent level.
- **Rolling standard deviation:** can capture instability or changing variance.
- **Rolling slope:** encodes short-term direction, which a model would otherwise
  have to infer from several separate columns.

The cost is 4x as many inputs, more correlated columns, and a higher risk of
overfitting with only 100 independent engines. The effective independent
validation units are engines, not the 20,631 rows.

## Interview-ready explanation

**Why use an engine-wise split?** Repeated rows from one physical engine share
history and characteristics. If its rows land in both train and validation, the
validation score partly tests whether the model recognizes that engine rather
than generalizes to a new one.

**Why is the feature window causal?** At a maintenance decision made at cycle
`t`, future cycles have not happened yet. Using them would make offline
validation unrealistically optimistic and would be impossible to reproduce in
deployment.

**Why keep sensor 6 with only two values?** Two distinct values mean it varies;
low cardinality alone does not establish that it is useless. We exclude
demonstrably constant columns and evaluate useful variable signals empirically.

**What does a 125-cycle cap say?** It encodes a modeling assumption that exact
RUL distinctions far from failure are less actionable. It changes the training
target, not the physical life or official test labels, and its influence should
be evaluated against uncapped and alternative-cap experiments.
