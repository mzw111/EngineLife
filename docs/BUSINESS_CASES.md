# Five Data Science Business Case Exercises

These are interview practice cases, not claims about the NASA dataset. For each,
start by clarifying the decision and the unit of analysis, then establish a
baseline, validate without leakage, quantify uncertainty, and translate evidence
into an operational recommendation.

## Case 1: Predictive maintenance for a turbofan fleet

### Prompt
An airline wants to reduce unplanned engine removals without increasing
unnecessary maintenance. How would you build a data-driven program?

### Structure
1. Clarify the action: inspect, schedule maintenance, replace a component, or
   merely alert. Clarify planning horizon and safety constraints.
2. Define outcomes: failure within a horizon, RUL estimate, unplanned removal,
   downtime, and maintenance cost.
3. Inventory time-stamped engine-cycle sensor data, engine configuration,
   operating conditions, maintenance logs, failure definitions, and service
   outcomes.
4. Build an engine-level time split, use causal rolling features, compare a
   simple baseline to tree models, and test calibration/uncertainty.
5. Evaluate MAE/RMSE plus a cost-sensitive late/early loss and operational
   measures such as missed near-term events and alert volume.
6. Pilot recommendations with engineering review; monitor drift and outcomes.

### Recommendation
Do not automate a safety-critical action from point RUL alone. Start with a
decision-support alert and evaluate a prospective pilot against existing
maintenance practice.

### Follow-up
If the model's MAE improves but it misses more engines near failure, would you
deploy it? Only if a documented cost/safety analysis supports that trade-off.

## Case 2: Prioritizing limited maintenance slots

### Prompt
There are more engines needing attention than available service bays. Which ones
should be scheduled this week?

### Structure
1. Confirm service capacity, lead time, parts constraints, urgency categories,
   and whether a late RUL estimate has asymmetric consequences.
2. Inputs: latest predictions, prediction uncertainty, current inspection status,
   service duration, location, parts/labor, and engine compatibility.
3. Define a dispatch policy: prioritize risk subject to constraints, rather than
   merely sorting predictions when jobs consume different resources.
4. Backtest using historical snapshots and decisions; compare risk captured,
   service utilization, delay, and fairness to the current process.
5. Stress-test thresholds and uncertain predictions; require human overrides.

### Recommendation
Use a transparent constrained ranking, with urgent safety cases escalated
separately. The repository's simple budget simulation is a starting point only:
it assumes one uniform cost and does not model scheduling optimization.

### Follow-up
If two engines have the same predicted RUL but one has a much wider uncertainty
interval, how should they be ordered? Define the risk preference with operations;
one conservative option is to use a lower confidence bound, after validating
calibration.

## Case 3: Customer churn intervention under a fixed budget

### Prompt
A subscription business can offer retention incentives to only a fraction of
customers. How would you select whom to contact?

### Structure
1. Clarify churn definition, prediction date, contact capacity, incentive cost,
   margin, and how long retention should last.
2. Collect customer activity, plan, billing, support contacts, campaign history,
   and time-stamped churn outcomes.
3. Split by time to simulate future decisions; avoid using post-contact or
   post-churn features.
4. Compare a simple propensity model with uplift/causal methods if randomized
   treatment data exist.
5. Evaluate ranking precision and incremental retained margin in a controlled
   experiment, not only AUC.

### Recommendation
A churn-risk score predicts who may leave, not who will be persuaded by an offer.
Use randomized holdouts to measure treatment effect and avoid spending on
customers who would stay anyway.

### Follow-up
Why might a high-risk customer be a bad offer target? They may be unresponsive,
already leaving for structural reasons, or have low future value.

## Case 4: Improving a hospital appointment no-show program

### Prompt
A clinic wants to reduce missed appointments without overbooking patients who
need care.

### Structure
1. Clarify whether the action is a reminder, transport assistance, or a waitlist
   offer, and identify access/fairness constraints.
2. Assemble appointment time, lead time, prior attendance, reminder exposure,
   location, visit type, and appropriately governed demographic/access variables.
3. Define a leakage-safe point-in-time dataset; each appointment is one
   prediction unit, and patients may have repeated appointments.
4. Evaluate calibration, precision at intervention capacity, subgroup impacts,
   and the effects of outreach in a randomized pilot.
5. Include operational costs and the harm from denying a needed appointment.

### Recommendation
Prioritize supportive reminders rather than punitive policies. Do not equate
predicted no-show risk with intentional nonattendance.

### Follow-up
What leakage could arise from a reminder log? If recorded after the target
appointment time or updated from attendance status, it reveals future outcome
information.

## Case 5: Retail demand forecasting and inventory

### Prompt
A retailer has stockouts in some products and excess inventory in others. How
would you improve replenishment?

### Structure
1. Clarify forecast horizon, service-level target, replenishment lead time,
   substitution, spoilage, and stockout cost.
2. Gather sales, prices, promotions, inventory availability, supplier lead
   times, calendar, product hierarchy, and store attributes.
3. Build point-in-time features and rolling-origin temporal validation. Treat
   sales during stockout as censored demand, not true zero demand.
4. Compare seasonal-naive baselines with statistical and ML forecasting; assess
   MAE/WMAPE and quantile forecast coverage.
5. Convert predictive distributions into order quantities using inventory
   economics, then pilot and monitor.

### Recommendation
Forecast demand, not observed sales when availability is constrained. Optimize
inventory decisions against shortage and holding costs, and retain forecast
uncertainty.

### Follow-up
Why may a lower average forecast error not reduce stockouts? The chosen error
metric may not weight errors by item value or shortage consequence, and average
accuracy may hide tail demand.

## Common consulting answer framework

1. **Decision:** What action will change based on the analysis?
2. **Outcome and unit:** What exactly is predicted, for whom, and at what time?
3. **Data:** What is available before that decision, how reliable is it, and what
   is missing?
4. **Baseline:** What simple rule or process is the comparison?
5. **Method:** Why is the method suitable and what assumptions does it make?
6. **Validation:** Does the split imitate deployment and avoid leakage?
7. **Metric:** Does evaluation reflect the business cost of each error?
8. **Implementation:** Can the organization act on outputs with its capacity?
9. **Risk:** Where is the model uncertain, unfair, unsafe, or likely to drift?
10. **Recommendation:** What should be piloted, what evidence is needed, and what
    would make you stop or expand?
