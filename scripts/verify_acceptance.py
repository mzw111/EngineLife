#!/usr/bin/env python3
"""Acceptance checks for client requirements (local, no GitHub)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAILS: list[str] = []


def ok(cond: bool, msg: str) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {msg}")
    if not cond:
        FAILS.append(msg)


def main() -> int:
    # Structure
    required_paths = [
        "README.md",
        "docs/DECISIONS.md",
        "docs/REPOSITORY_AUDIT.md",
        "docs/EDA_AND_FEATURES.md",
        "docs/VALIDATION_AND_LEAKAGE.md",
        "docs/ERROR_ANALYSIS.md",
        "docs/BUSINESS_ANALYSIS.md",
        "docs/PROJECT_PRESENTATION.md",
        "docs/INTERVIEW_QUESTIONS.md",
        "docs/CODE_WALKTHROUGH.md",
        "docs/BUSINESS_CASES.md",
        "requirements.txt",
        "scripts/download_data.py",
        "scripts/eda.py",
        "scripts/run_experiment.py",
        "scripts/explain_model.py",
        "scripts/maintenance_scenarios.py",
        "scripts/train_eval.py",
        "notebooks/01_eda.ipynb",
        "notebooks/02_modeling_error_analysis.ipynb",
        "src/cmapss/cleaning.py",
        "src/cmapss/features.py",
        "src/cmapss/preprocess.py",
        "src/cmapss/split.py",
        "src/cmapss/models.py",
        "src/cmapss/metrics.py",
        "src/cmapss/evaluate.py",
        "src/cmapss/interpret.py",
        "src/cmapss/business.py",
        "reports/eda_summary.json",
        "reports/feature_experiment_metrics.json",
        "reports/selected_per_engine_errors.csv",
        "reports/shap_report.json",
        "reports/shap_global_importance.csv",
        "reports/shap_difficult_example.json",
        "reports/maintenance_business_simulation.json",
        "reports/maintenance_budget_scenarios.csv",
        "reports/figures/eda_sensor_distributions.png",
        "reports/figures/eda_sensor_correlation.png",
        "reports/figures/eda_engine_lifetimes.png",
        "reports/figures/eda_selected_sensor_trajectories.png",
        "reports/figures/eda_degradation_patterns.png",
        "reports/figures/eda_rul_distribution.png",
        "reports/figures/selected_pred_vs_actual.png",
        "reports/figures/selected_residuals.png",
        "reports/figures/selected_error_vs_rul.png",
        "reports/figures/shap_global_summary.png",
        "reports/figures/shap_example_waterfall.png",
        "reports/figures/shap_difficult_example_waterfall.png",
        "data/raw/train_FD001.txt",
        "data/raw/test_FD001.txt",
        "data/raw/RUL_FD001.txt",
    ]
    for rel in required_paths:
        p = ROOT / rel
        ok(p.exists() and p.stat().st_size > 0, f"exists: {rel}")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for section in [
        "## Problem",
        "## Dataset",
        "## Methodology",
        "## Results",
        "## Business extension",
        "## Limitations",
    ]:
        ok(section in readme, f"README section {section}")
    ok("leakage" in readme.lower(), "README mentions leakage")
    ok(
        "NASA" in readme and "MAE" in readme and "RMSE" in readme and "asymmetric" in readme.lower(),
        "README has MAE/RMSE/NASA asymmetric metric context",
    )

    # Functional checks
    from cmapss.cleaning import cleaning_diagnostics
    from cmapss.business import MaintenanceAssumptions, prioritize_engines, simulate_budgets
    from cmapss.features import add_rolling_features, add_rul_labels, prepare_frame
    from cmapss.load import load_fd001
    from cmapss.metrics import nasa_score, regression_metrics
    from cmapss.models import baseline_linear
    from cmapss.preprocess import fit_scaler, transform
    from cmapss.split import engine_train_val_split, last_cycle_per_engine

    train, test, rul = load_fd001()
    ok(len(rul) == 100 and train["unit_id"].nunique() == 100, "FD001 sizes")
    ok(
        int(train.isna().sum().sum()) == 0
        and int(test.isna().sum().sum()) == 0,
        "FD001 has no missing values",
    )
    ok(
        int(train.duplicated().sum()) == 0
        and int(test.duplicated().sum()) == 0
        and int(train.duplicated(["unit_id", "cycle"]).sum()) == 0
        and int(test.duplicated(["unit_id", "cycle"]).sum()) == 0,
        "FD001 has no duplicate rows or engine-cycle keys",
    )
    report = cleaning_diagnostics(train)
    train_f = prepare_frame(train, report, add_rul=True)
    tr, va = engine_train_val_split(train_f)
    ok(set(tr["unit_id"]).isdisjoint(set(va["unit_id"])), "engine-wise split no overlap")
    last = last_cycle_per_engine(test)
    ok(len(last) == 100, "last-cycle test protocol")
    ok(
        np.array_equal(
            last["cycle"].to_numpy(),
            test.groupby("unit_id")["cycle"].max().sort_index().to_numpy(),
        ),
        "test inference rows are each engine's final observed cycle",
    )

    eda = json.loads((ROOT / "reports/eda_summary.json").read_text(encoding="utf-8"))
    ok(eda["train"]["rows"] == len(train), "EDA summary reflects loaded training dimensions")
    ok(eda["duplicate_unit_cycle_keys_train"] == 0, "EDA reports duplicate-key audit")

    experiment = json.loads(
        (ROOT / "reports/feature_experiment_metrics.json").read_text(encoding="utf-8")
    )
    ok(len(experiment["validation"]) == 6, "feature comparison has six validation candidates")
    ok(
        {row["feature_set"] for row in experiment["validation"]}
        == {"raw_sensors", "rolling_engineered"},
        "feature comparison includes raw and engineered sets",
    )
    ok(
        {row["feature_count"] for row in experiment["validation"]}
        == {17, 68},
        "feature comparison has expected feature dimensions",
    )
    ok(
        len(experiment["test"]) == 1
        and experiment["selection"]["test_metrics_not_used_for_selection"],
        "one validation-selected candidate scored on the official test",
    )
    ok(
        experiment["split"]["engine_sets_disjoint"]
        and experiment["test"][0]["test_rows_are_final_observed_cycle"],
        "experiment records grouped split and final-cycle test protocol",
    )
    ok(
        all(
            all(metric in row for metric in ("MAE", "RMSE", "NASA_score"))
            for row in experiment["validation"] + experiment["test"]
        ),
        "all experiment candidates have MAE, RMSE, and NASA score",
    )
    ok(
        len(experiment["error_analysis"]["by_true_rul_band"]) > 0
        and len(experiment["error_analysis"]["worst_5_engines"]) == 5,
        "test error analysis includes RUL bands and worst engines",
    )
    shap_report = json.loads((ROOT / "reports/shap_report.json").read_text(encoding="utf-8"))
    ok(
        shap_report["explained_test_engines"] == 100
        and bool(shap_report["global_top_10"]),
        "SHAP report contains global and individual explanation artifacts",
    )
    business_report = json.loads(
        (ROOT / "reports/maintenance_business_simulation.json").read_text(encoding="utf-8")
    )
    ok(
        bool(business_report["scenarios"])
        and all(not row["financial_savings_estimated"] for row in business_report["scenarios"]),
        "business simulation reports budget scenarios without savings claims",
    )
    policy_assumptions = MaintenanceAssumptions(
        urgent_threshold=20,
        high_threshold=50,
        planned_threshold=100,
        service_cost=100,
        near_term_horizon=20,
        max_services=2,
    )
    policy = prioritize_engines(
        pd.DataFrame(
            {
                "unit_id": [1, 2, 3],
                "pred_RUL": [80.0, -2.0, 40.0],
                "true_RUL": [90.0, 8.0, 35.0],
            }
        ),
        policy_assumptions,
    )
    budget_rows = simulate_budgets(policy, [0, 100, 500], policy_assumptions)
    ok(
        policy.iloc[0]["unit_id"] == 2
        and policy.iloc[0]["priority_group"] == "urgent",
        "maintenance ranks predicted urgent RUL first, including negative outputs",
    )
    ok(
        budget_rows["engines_serviced"].tolist() == [0, 1, 2],
        "budget allocation respects whole services and configured capacity",
    )

    # Causal rolling: first row of an engine should equal raw for mean with min_periods=1
    sample = train[train["unit_id"] == 1].head(5).copy()
    rolled = add_rolling_features(sample, ["sensor_2"], window=5)
    ok(
        abs(float(rolled.iloc[0]["sensor_2_roll_mean"]) - float(rolled.iloc[0]["sensor_2"])) < 1e-9,
        "rolling is causal at first cycle",
    )
    changed_future = sample.copy()
    changed_future.loc[changed_future.index[-1], "sensor_2"] += 10000
    rolled_original = add_rolling_features(sample, ["sensor_2"], window=5)
    rolled_changed = add_rolling_features(changed_future, ["sensor_2"], window=5)
    ok(
        np.allclose(
            rolled_original.iloc[:-1][
                ["sensor_2_roll_mean", "sensor_2_roll_std", "sensor_2_roll_slope"]
            ],
            rolled_changed.iloc[:-1][
                ["sensor_2_roll_mean", "sensor_2_roll_std", "sensor_2_roll_slope"]
            ],
        ),
        "future sensor change leaves earlier rolling features unchanged",
    )
    boundary = pd.DataFrame(
        {"unit_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 2], "sensor_2": [1.0, 2.0, 100.0, 101.0]}
    )
    boundary_roll = add_rolling_features(boundary, ["sensor_2"], window=5)
    ok(
        float(boundary_roll.loc[boundary_roll["unit_id"] == 2, "sensor_2_roll_mean"].iloc[0]) == 100.0,
        "rolling windows do not cross engine boundaries",
    )
    second_engine_first = boundary_roll.loc[boundary_roll["unit_id"] == 2].iloc[0]
    ok(
        float(second_engine_first["sensor_2_roll_std"]) == 0.0
        and float(second_engine_first["sensor_2_roll_slope"]) == 0.0,
        "short-sequence first-cycle std and slope use explicit zero edge behavior",
    )

    # NASA score asymmetry: late worse than early for same |d|
    early = nasa_score([10], [5])
    late = nasa_score([10], [15])
    ok(late > early, "NASA score penalizes late more than early")

    # Preprocess train-only
    # use a small feature set present after prepare
    feat_cols = [c for c in train_f.columns if "_roll_" in c][:10]
    Xtr = tr[feat_cols].to_numpy()
    Xva = va[feat_cols].to_numpy()
    scaler = fit_scaler(Xtr)
    transform(scaler, Xva)
    ok(True, "preprocess fit on train / transform val")

    lr = baseline_linear()
    y = tr["RUL"].to_numpy()
    lr.fit(Xtr, y)
    m = regression_metrics(va["RUL"].to_numpy(), lr.predict(Xva))
    ok(m["MAE"] > 0 and m["RMSE"] > 0, "baseline trains and scores")

    # Notebooks executed (have outputs)
    for nb_name in ("01_eda.ipynb", "02_modeling_error_analysis.ipynb"):
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        with_out = sum(1 for c in code_cells if c.get("outputs"))
        ok(with_out >= max(1, len(code_cells) // 2), f"{nb_name} has executed outputs ({with_out}/{len(code_cells)})")

    if FAILS:
        print(f"\n{len(FAILS)} check(s) failed.")
        return 1
    print("\nAll acceptance checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
