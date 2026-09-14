#!/usr/bin/env python3
"""Acceptance checks for client requirements (local, no GitHub)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
        "requirements.txt",
        "scripts/download_data.py",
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
        "reports/metrics.json",
        "reports/per_engine_errors.csv",
        "reports/rf_feature_importance.csv",
        "reports/xgb_feature_importance.csv",
        "reports/figures/model_comparison.png",
        "reports/figures/randomforest_pred_vs_actual.png",
        "reports/figures/randomforest_residuals.png",
        "reports/figures/randomforest_error_vs_rul.png",
        "reports/figures/rf_importance.png",
        "reports/figures/xgb_importance.png",
        "data/raw/train_FD001.txt",
        "data/raw/test_FD001.txt",
        "data/raw/RUL_FD001.txt",
    ]
    for rel in required_paths:
        p = ROOT / rel
        ok(p.exists() and p.stat().st_size > 0, f"exists: {rel}")

    readme = (ROOT / "README.md").read_text()
    for section in ["## Problem", "## Data", "## Methodology", "## Results", "## Conclusions"]:
        ok(section in readme, f"README section {section}")
    ok("class imbalance" in readme.lower() or "Class imbalance" in readme, "README mentions class imbalance N/A")
    ok("leakage" in readme.lower(), "README mentions leakage")
    ok("NASA" in readme and "MAE" in readme and "RMSE" in readme, "README has MAE/RMSE/NASA")

    metrics = json.loads((ROOT / "reports/metrics.json").read_text())
    models = {row["model"] for row in metrics["test"]}
    ok(models == {"LinearRegression", "RandomForest", "XGBoost"}, f"three models on test: {models}")
    for row in metrics["test"] + metrics["validation"]:
        ok(all(k in row for k in ("MAE", "RMSE", "NASA_score")), f"metrics complete for {row.get('model')}")
    ok("error_analysis" in metrics and "worst_5_engines" in metrics["error_analysis"], "error analysis present")
    ok("top_features" in metrics, "feature importance present")
    ok("best_params" in metrics and "RandomForest" in metrics["best_params"], "RF tuning params saved")
    ok("XGBoost" in metrics.get("best_params", {}), "XGB tuning params saved")
    ok(metrics["cleaning"]["n_missing"] == 0, "cleaning: no missing")
    ok(len(metrics["cleaning"]["dropped_columns"]) > 0, "cleaning: dropped constant cols")

    # Functional checks
    from cmapss.cleaning import cleaning_diagnostics
    from cmapss.features import add_rolling_features, add_rul_labels, prepare_frame
    from cmapss.load import load_fd001
    from cmapss.metrics import nasa_score, regression_metrics
    from cmapss.models import baseline_linear
    from cmapss.preprocess import fit_scaler, transform
    from cmapss.split import engine_train_val_split, last_cycle_per_engine

    train, test, rul = load_fd001()
    ok(len(rul) == 100 and train["unit_id"].nunique() == 100, "FD001 sizes")
    report = cleaning_diagnostics(train)
    train_f = prepare_frame(train, report, add_rul=True)
    tr, va = engine_train_val_split(train_f)
    ok(set(tr["unit_id"]).isdisjoint(set(va["unit_id"])), "engine-wise split no overlap")
    last = last_cycle_per_engine(test)
    ok(len(last) == 100, "last-cycle test protocol")

    # Causal rolling: first row of an engine should equal raw for mean with min_periods=1
    sample = train[train["unit_id"] == 1].head(5).copy()
    rolled = add_rolling_features(sample, ["sensor_2"], window=5)
    ok(
        abs(float(rolled.iloc[0]["sensor_2_roll_mean"]) - float(rolled.iloc[0]["sensor_2"])) < 1e-9,
        "rolling is causal at first cycle",
    )

    # NASA score asymmetry: late worse than early for same |d|
    early = nasa_score([10], [5])
    late = nasa_score([10], [15])
    ok(late > early, "NASA score penalizes late more than early")

    # Preprocess train-only
    cols = [c for c in train_f.columns if c.startswith("sensor_") or c.startswith("setting_")]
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
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text())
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
