# Decision notes

Quick reasons behind the main choices. Not a full design doc.

**FD001 only**  
I wanted one clean subset first. FD001 has a single condition and fault mode, so the story stays readable. Multi-condition subsets can come later.

**Regression, not classification**  
The official task is remaining cycles. Turning it into “fail soon / not soon” would change the problem.

**Dropped constant columns**  
On FD001 some sensors and `setting_3` barely move. Keeping them doesn’t help and just adds noise.

**RUL cap = 125**  
Pretty standard for this dataset. Early life looks flat; capping stops the model from sweating those cycles. Test evaluation still uses uncapped RUL.

**Rolling window = 5**  
Short enough for truncated test trajectories, long enough to catch local trend. Mean / std / slope, and only using past+current cycles.

**Engine-wise split**  
Same engine in train and val = leakage. I held out 20% of engines for validation and left the NASA test set alone until the end.

**Scaler only for linear model**  
Trees don’t need it. Scaler is fit on train engines only.

**LR → RF → XGB**  
Linear baseline first, then two models that can handle non-linear sensor behavior without jumping straight to deep learning.

**GroupKFold tuning**  
Randomized search for RF/XGB, grouped by engine, on the training engines only. Val engines stay out of the search.

**Last-cycle test predictions**  
That’s how the benchmark is scored against `RUL_FD001.txt`.

**MAE + RMSE + NASA score**  
NASA score hits late predictions harder. Useful when “being optimistic” is expensive.

**No LSTM / API in this version**  
Kept the scope to a solid classical pipeline I could finish and explain properly.

**Compare raw and engineered features on the same engines**
The current experiment compares 17 retained settings/sensors with the same 17
plus rolling summaries (68 total) on one fixed engine-wise split. This isolates
the feature-family effect better than comparing unrelated train/validation
splits.

**Select before official test evaluation**
Candidates are ranked using validation NASA score, late-prediction percentage,
MAE, and RMSE. The unweighted mean of metric ranks avoids choosing only one
measure when no business cost ratio is known. The selected candidate is refit on
all run-to-failure training engines and only that candidate is scored against
the official test labels.

**SHAP describes this model, not physics**
SHAP is used on the frozen selected model with a deterministic training
background sample. Correlated sensor attributions can be shared or unstable;
the output is model explanation, not causal inference.

**Maintenance thresholds and costs are assumptions**
Priority cutoffs, uniform per-engine service cost, and budgets are configurable.
The benchmark simulation measures retrospective near-term-risk capture only; it
does not infer intervention success, avoided failures, or financial savings.
