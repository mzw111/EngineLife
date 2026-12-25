"""Transparent, assumption-driven maintenance prioritisation simulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MaintenanceAssumptions:
    urgent_threshold: float = 20.0
    high_threshold: float = 50.0
    planned_threshold: float = 100.0
    service_cost: float = 1000.0
    near_term_horizon: float = 20.0
    max_services: int | None = None

    def validate(self) -> None:
        if not (0 <= self.urgent_threshold < self.high_threshold < self.planned_threshold):
            raise ValueError("Priority thresholds must satisfy 0 <= urgent < high < planned.")
        if self.service_cost <= 0:
            raise ValueError("service_cost must be greater than zero.")
        if self.near_term_horizon < 0:
            raise ValueError("near_term_horizon cannot be negative.")
        if self.max_services is not None and self.max_services < 0:
            raise ValueError("max_services cannot be negative.")


def prioritize_engines(
    predictions: pd.DataFrame,
    assumptions: MaintenanceAssumptions,
) -> pd.DataFrame:
    """Assign urgency from predicted RUL and return deterministic dispatch order."""
    assumptions.validate()
    required = {"unit_id", "pred_RUL"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if predictions["unit_id"].duplicated().any():
        raise ValueError("Expected one prediction row per engine.")
    if not np.isfinite(predictions["pred_RUL"].to_numpy(dtype=float)).all():
        raise ValueError("pred_RUL must contain only finite values.")

    result = predictions.copy()
    result["priority_rul"] = result["pred_RUL"].clip(lower=0)
    result["priority_group"] = pd.cut(
        result["priority_rul"],
        bins=[
            float("-inf"),
            assumptions.urgent_threshold,
            assumptions.high_threshold,
            assumptions.planned_threshold,
            float("inf"),
        ],
        labels=["urgent", "high", "planned", "monitor"],
        right=True,
    )
    priority_order = {"urgent": 0, "high": 1, "planned": 2, "monitor": 3}
    result["priority_order"] = result["priority_group"].map(priority_order).astype(int)
    result = result.sort_values(
        ["priority_order", "priority_rul", "unit_id"], kind="stable"
    ).reset_index(drop=True)
    result["dispatch_rank"] = result.index + 1
    return result


def simulate_budgets(
    prioritized: pd.DataFrame,
    budgets: list[float],
    assumptions: MaintenanceAssumptions,
) -> pd.DataFrame:
    """Simulate whole-engine service allocations; no monetary benefit is inferred."""
    assumptions.validate()
    if "true_RUL" not in prioritized.columns:
        raise ValueError("true_RUL is required only to score this offline test simulation.")
    if not budgets or any(not np.isfinite(budget) or budget < 0 for budget in budgets):
        raise ValueError("Provide one or more finite, non-negative maintenance budgets.")
    if not np.isfinite(prioritized["true_RUL"].to_numpy(dtype=float)).all():
        raise ValueError("true_RUL must contain only finite values for simulation scoring.")

    rows = []
    ordered = prioritized.sort_values("dispatch_rank")
    actual_near_term = ordered["true_RUL"] <= assumptions.near_term_horizon
    for budget in budgets:
        affordable = int(budget // assumptions.service_cost)
        if assumptions.max_services is not None:
            affordable = min(affordable, assumptions.max_services)
        selected = ordered.head(affordable)
        selected_near_term = selected["true_RUL"] <= assumptions.near_term_horizon
        rows.append(
            {
                "budget": float(budget),
                "assumed_cost_per_service": assumptions.service_cost,
                "service_capacity_assumption": assumptions.max_services,
                "engines_serviced": int(len(selected)),
                "budget_spent": float(len(selected) * assumptions.service_cost),
                "budget_unspent": float(budget - len(selected) * assumptions.service_cost),
                "actual_near_term_engines_in_test": int(actual_near_term.sum()),
                "actual_near_term_engines_serviced": int(selected_near_term.sum()),
                "actual_near_term_engines_not_serviced": int(
                    actual_near_term.sum() - selected_near_term.sum()
                ),
                "precision_for_near_term_risk": (
                    float(selected_near_term.mean()) if len(selected) else None
                ),
                "near_term_risk_recall": (
                    float(selected_near_term.sum() / actual_near_term.sum())
                    if actual_near_term.sum()
                    else None
                ),
                "near_term_horizon_cycles": assumptions.near_term_horizon,
                "predictions_define_dispatch_order": True,
                "financial_savings_estimated": False,
            }
        )
    return pd.DataFrame(rows)
