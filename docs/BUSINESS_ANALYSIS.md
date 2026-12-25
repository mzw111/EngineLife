# Maintenance Prioritisation: Business Analysis

## Decision framing

An RUL model estimates cycles remaining; it does not decide which engine to
service. This extension turns the selected model's prediction for each engine
into an explicit urgency band and then asks how many engines fit into a set of
illustrative budgets.

Run it after the model comparison:

```bash
python scripts/run_experiment.py
python scripts/maintenance_scenarios.py --service-cost 1000 --budgets 1000 3000 5000 10000
```

Thresholds, service cost, near-term evaluation horizon, maximum service capacity,
and budgets can be changed through command-line options. The defaults are
scenario parameters, not empirical maintenance policy.

## Priority rules

The default action categories use predicted RUL (in cycles):

| Group | Rule | Suggested interpretation |
|---|---|---|
| Urgent | predicted RUL <= 20 | Escalate for immediate inspection and scheduling review |
| High | 20 < predicted RUL <= 50 | Prioritize a near-term maintenance slot |
| Planned | 50 < predicted RUL <= 100 | Include in planned maintenance capacity |
| Monitor | predicted RUL > 100 | Continue monitoring; do not infer "no risk" |

Negative predictions are treated as zero only for priority assignment: a negative
RUL should be read as an urgent model warning, not a physically meaningful
negative lifetime. The original prediction remains in the output.

**Code path:** `MaintenanceAssumptions` defines editable assumptions and validates
them; `prioritize_engines()` checks one prediction per engine, clips only for
priority grouping, assigns tiers, and sorts by tier then predicted RUL and engine
ID; `simulate_budgets()` allocates whole engines in this stable order.

## Budget simulation

The example assumes one uniform service cost per engine. With a budget `B` and
cost `C`, the number affordable is `floor(B / C)`, capped by the optional
maximum-services limit. Any remainder below the cost of another whole service
stays unspent.

For each budget scenario the script reports:

- engines allocated for service and assumed budget spend;
- observed engines with true test RUL within the configured near-term horizon;
- how many of those near-term engines the predicted-priority allocation includes;
- precision and recall for that near-term-risk capture task.

The actual RUL labels are used only to score the already-fixed dispatch order on
the benchmark. They do not determine the urgency band or ranking. In live use,
true RUL is unavailable; only predicted RUL and operational data can guide
allocation.

With the default thresholds, the 100 test engines fall into 13 urgent, 15 high,
27 planned, and 45 monitor groups. The default budget simulation produced:

| Budget | Engines serviced | Actual <=20-cycle engines serviced | Actual <=20-cycle engines not serviced | Near-term precision / recall |
|---:|---:|---:|---:|---:|
| $1,000 | 1 | 1 | 15 | 100% / 6.25% |
| $3,000 | 3 | 3 | 13 | 100% / 18.75% |
| $5,000 | 5 | 5 | 11 | 100% / 31.25% |
| $10,000 | 10 | 10 | 6 | 100% / 62.5% |

There are 16 test engines with official true RUL at or below 20 cycles. These
precision/recall values are retrospective sample outcomes for the default
ranking and the chosen 20-cycle label horizon. They depend on only 100 test
engines and do not predict the same precision in deployment.

## Example interpretation (not a financial claim)

Suppose a maintenance planner has capacity for `k` services this period. Sorting
by predicted RUL provides a transparent rule for choosing the first `k` engines.
Comparing a small budget scenario with a larger one shows the marginal count of
engines serviced and the additional observed near-term risks captured on the
benchmark. It does **not** show failures prevented: the benchmark has no record
of intervention outcomes.

The script deliberately does not calculate financial savings, return on
investment, avoided downtime, or avoided failures. To estimate those, a business
would need validated failure costs, service labor/parts costs, intervention
effectiveness, lead time, maintenance capacity, and operational consequences.
Those quantities are not in C-MAPSS.

## Preventive maintenance versus unexpected failure

- **Preventive service:** can use a planned slot and may reduce exposure, but
  service too early consumes cost and capacity while useful engine life remains.
- **Late or missed service:** can leave an engine in the near-term risk group
  without a planned slot. In aviation-like settings, this has safety and
  disruption implications far beyond the model score.
- **Model uncertainty:** a point estimate does not describe uncertainty. An
  operational policy should add confidence intervals or calibrated risk bands,
  safety constraints, engineer review, and escalation paths before action.
- **Capacity constraints:** even a high-risk engine may not be immediately
  serviceable. The simulation includes an optional cap but does not model labor
  calendars, parts availability, engine compatibility, or downtime.

## Limitations and next evidence needed

1. The default thresholds and uniform service cost are illustrative and configurable.
2. The benchmark has only 100 test engines; scenario proportions are uncertain.
3. Test RUL is a benchmark truth label, not a live operational field.
4. The example uses one final observation per engine and does not model repeated
   decisions, remaining fleet dynamics, or future cycles.
5. No intervention success probability or remaining-life extension is estimated.
6. Near-term classification depends on the selected horizon; report sensitivity
   across several horizons before recommending a policy.
7. A real decision needs a cost matrix, failure consequences, service efficacy,
   forecast uncertainty, and human safety review.

## Interview explanation

**Why separate predicted outputs from business assumptions?** The model estimates
RUL from sensor data. A maintenance threshold, service cost, and capacity are
policy choices. Keeping them separate makes it possible to review the model and
the decision policy independently.

**Why does the simulation use true RUL at all?** Only for retrospective
benchmark scoring: to count whether an allocation included engines that were
actually near the end of life. A deployed prioritization cannot use those labels.

**What would change for a real client?** Estimate intervention and failure costs
from operational history, validate service effectiveness, model uncertainty,
include resource constraints, and compare the policy against current maintenance
practice in a prospective or carefully designed historical evaluation.
