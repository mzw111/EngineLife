#!/usr/bin/env python3
"""Simulate maintenance priority and budget allocations from final test predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cmapss.business import MaintenanceAssumptions, prioritize_engines, simulate_budgets
from cmapss.config import REPORTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urgent-threshold", type=float, default=20.0)
    parser.add_argument("--high-threshold", type=float, default=50.0)
    parser.add_argument("--planned-threshold", type=float, default=100.0)
    parser.add_argument("--service-cost", type=float, default=1000.0)
    parser.add_argument("--near-term-horizon", type=float, default=20.0)
    parser.add_argument("--max-services", type=int, default=None)
    parser.add_argument("--budgets", type=float, nargs="+", default=[1000, 3000, 5000, 10000])
    args = parser.parse_args()

    assumptions = MaintenanceAssumptions(
        urgent_threshold=args.urgent_threshold,
        high_threshold=args.high_threshold,
        planned_threshold=args.planned_threshold,
        service_cost=args.service_cost,
        near_term_horizon=args.near_term_horizon,
        max_services=args.max_services,
    )
    source = REPORTS_DIR / "selected_per_engine_errors.csv"
    if not source.exists():
        raise FileNotFoundError(
            f"{source} is missing; run scripts/run_experiment.py before the simulation."
        )
    test_predictions = pd.read_csv(source)
    ranked = prioritize_engines(test_predictions, assumptions)
    scenario_results = simulate_budgets(ranked, args.budgets, assumptions)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(REPORTS_DIR / "maintenance_priority_ranking.csv", index=False)
    scenario_results.to_csv(REPORTS_DIR / "maintenance_budget_scenarios.csv", index=False)
    result = {
        "source": "official FD001 test predictions from the validation-selected model",
        "input_fields": ["unit_id", "pred_RUL"],
        "actual_rul_use": (
            "true_RUL is used only after dispatch order is fixed to audit how many "
            "observed near-term test risks were serviced"
        ),
        "assumptions": {
            "urgent_threshold_cycles": assumptions.urgent_threshold,
            "high_threshold_cycles": assumptions.high_threshold,
            "planned_threshold_cycles": assumptions.planned_threshold,
            "service_cost_per_engine": assumptions.service_cost,
            "near_term_outcome_horizon_cycles": assumptions.near_term_horizon,
            "maximum_services_per_scenario": assumptions.max_services,
            "budgets": args.budgets,
        },
        "priority_group_counts": ranked["priority_group"].value_counts().to_dict(),
        "scenarios": scenario_results.to_dict(orient="records"),
        "limitations": [
            "All costs and thresholds are configurable illustrative assumptions, not observed business data.",
            "The simulation assumes an intervention can be scheduled for each allocated engine; it does not estimate intervention effectiveness.",
            "Near-term risk capture is measured against official test RUL labels, unavailable at live deployment.",
            "No failure cost, downtime cost, service duration, or financial savings are estimated.",
        ],
    }
    (REPORTS_DIR / "maintenance_business_simulation.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
