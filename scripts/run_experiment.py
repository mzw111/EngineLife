#!/usr/bin/env python3
"""Compare raw and rolling features, select on validation, then score official test."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cmapss.cleaning import cleaning_diagnostics
from cmapss.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR, ROLLING_WINDOW, RUL_CAP
from cmapss.evaluate import (
    evaluate_predictions,
    per_engine_errors,
    plot_error_vs_rul,
    plot_pred_vs_actual,
    plot_residuals,
    save_comparison_bar,
)
from cmapss.features import feature_column_list, prepare_frame
from cmapss.interpret import plot_feature_importance, tree_feature_importance
from cmapss.load import load_fd001
from cmapss.metrics import regression_metrics
from cmapss.models import baseline_linear, tune_random_forest, tune_xgboost
from cmapss.split import engine_train_val_split, last_cycle_per_engine


def _xy(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        frame[columns].to_numpy(dtype=float),
        frame["RUL"].to_numpy(dtype=float),
        frame["unit_id"].to_numpy(),
    )


def _candidate_name(feature_set: str, model_name: str) -> str:
    return f"{model_name} | {feature_set.replace('_', ' ')}"


def main() -> None:
    train_raw, test_raw, test_rul = load_fd001()

    # Split engines before fitting data-dependent cleaning rules.
    train_raw_part, validation_raw = engine_train_val_split(train_raw)
    if not set(train_raw_part["unit_id"]).isdisjoint(validation_raw["unit_id"]):
        raise AssertionError("Training and validation engine IDs overlap.")

    cleaning = cleaning_diagnostics(train_raw_part)
    train_features = prepare_frame(
        train_raw_part, cleaning, add_rul=True, rul_cap=RUL_CAP, window=ROLLING_WINDOW
    )
    validation_features = prepare_frame(
        validation_raw, cleaning, add_rul=True, rul_cap=RUL_CAP, window=ROLLING_WINDOW
    )

    raw_columns = list(cleaning.kept_settings) + list(cleaning.kept_sensors)
    engineered_columns = feature_column_list(cleaning, include_raw=True)
    feature_sets = {
        "raw_sensors": raw_columns,
        "rolling_engineered": engineered_columns,
    }

    X_train_by_set: dict[str, np.ndarray] = {}
    X_val_by_set: dict[str, np.ndarray] = {}
    y_train = train_features["RUL"].to_numpy(dtype=float)
    y_val = validation_features["RUL"].to_numpy(dtype=float)
    groups_train = train_features["unit_id"].to_numpy()
    candidates: list[dict[str, Any]] = []
    fitted: dict[tuple[str, str], Any] = {}
    best_params: dict[str, dict[str, dict[str, Any]]] = {}

    for feature_set, columns in feature_sets.items():
        X_train_by_set[feature_set] = train_features[columns].to_numpy(dtype=float)
        X_val_by_set[feature_set] = validation_features[columns].to_numpy(dtype=float)
        X_train = X_train_by_set[feature_set]
        X_val = X_val_by_set[feature_set]
        best_params[feature_set] = {}

        model_candidates = [
            ("LinearRegression", baseline_linear(), None),
            ("RandomForest", None, tune_random_forest),
            ("XGBoost", None, tune_xgboost),
        ]
        for model_name, model, tuner in model_candidates:
            if tuner is not None:
                search = tuner(X_train, y_train, groups_train)
                model = search.best_estimator_
                best_params[feature_set][model_name] = search.best_params_
            else:
                best_params[feature_set][model_name] = {}
                model.fit(X_train, y_train)

            prediction = model.predict(X_val)
            row = evaluate_predictions(y_val, prediction, model_name)
            row.update(
                {
                    "feature_set": feature_set,
                    "candidate": _candidate_name(feature_set, model_name),
                    "feature_count": len(columns),
                    "validation_engines": int(validation_features["unit_id"].nunique()),
                    "mean_signed_error": float(np.mean(prediction - y_val)),
                    "late_prediction_pct": float(np.mean(prediction > y_val) * 100.0),
                    "early_prediction_pct": float(np.mean(prediction < y_val) * 100.0),
                }
            )
            candidates.append(row)
            fitted[(feature_set, model_name)] = model
            print(f"Validation {row['candidate']}: {row}")

    ranked_metrics = ["NASA_score", "late_prediction_pct", "MAE", "RMSE"]
    for metric in ranked_metrics:
        ordered = sorted(range(len(candidates)), key=lambda idx: candidates[idx][metric])
        for rank, idx in enumerate(ordered, start=1):
            candidates[idx].setdefault("validation_metric_ranks", {})[metric] = rank
    for row in candidates:
        row["validation_mean_metric_rank"] = float(
            np.mean(list(row["validation_metric_ranks"].values()))
        )
    selected = min(
        candidates,
        key=lambda row: (
            row["validation_mean_metric_rank"],
            row["NASA_score"],
            row["late_prediction_pct"],
            row["MAE"],
            row["RMSE"],
        ),
    )
    selected_key = (selected["feature_set"], selected["model"])
    selected_model = fitted[selected_key]
    selected_columns = feature_sets[selected["feature_set"]]
    print(f"\nSelected using validation-only ranking: {selected['candidate']}")

    # Final refit uses all run-to-failure training engines. Test labels are not
    # consulted until after this model and feature representation are fixed.
    all_train_features = prepare_frame(
        train_raw, cleaning, add_rul=True, rul_cap=RUL_CAP, window=ROLLING_WINDOW
    )
    selected_model.fit(
        all_train_features[selected_columns].to_numpy(dtype=float),
        all_train_features["RUL"].to_numpy(dtype=float),
    )
    test_features = prepare_frame(
        test_raw, cleaning, add_rul=False, window=ROLLING_WINDOW
    )
    test_last = last_cycle_per_engine(test_features).sort_values("unit_id").reset_index(drop=True)
    if len(test_last) != len(test_rul):
        raise AssertionError("Official test RUL count does not match test engine count.")
    if test_last["unit_id"].duplicated().any():
        raise AssertionError("Test predictions must contain exactly one row per engine.")

    test_prediction = selected_model.predict(test_last[selected_columns].to_numpy(dtype=float))
    y_test = test_rul.to_numpy(dtype=float)
    test_metrics = evaluate_predictions(y_test, test_prediction, selected["model"])
    test_metrics.update(
        {
            "feature_set": selected["feature_set"],
            "candidate": selected["candidate"],
            "feature_count": len(selected_columns),
            "mean_signed_error": float(np.mean(test_prediction - y_test)),
            "late_prediction_pct": float(np.mean(test_prediction > y_test) * 100.0),
            "early_prediction_pct": float(np.mean(test_prediction < y_test) * 100.0),
            "prediction_engine_count": int(len(test_last)),
            "test_rows_are_final_observed_cycle": True,
        }
    )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_pred_vs_actual(
        y_test,
        test_prediction,
        f"Selected model: {selected['candidate']} (official test)",
        FIGURES_DIR / "selected_pred_vs_actual.png",
    )
    plot_residuals(
        y_test,
        test_prediction,
        f"Selected model residuals: {selected['candidate']}",
        FIGURES_DIR / "selected_residuals.png",
    )
    plot_error_vs_rul(
        y_test,
        test_prediction,
        f"Selected model error vs RUL: {selected['candidate']}",
        FIGURES_DIR / "selected_error_vs_rul.png",
    )

    errors = per_engine_errors(test_last["unit_id"], y_test, test_prediction)
    errors["model"] = selected["model"]
    errors["feature_set"] = selected["feature_set"]
    errors.to_csv(REPORTS_DIR / "selected_per_engine_errors.csv", index=False)

    errors["rul_band"] = pd.cut(
        errors["true_RUL"],
        bins=[-np.inf, 20, 50, 100, np.inf],
        labels=["0-20", "21-50", "51-100", "over-100"],
    )
    error_by_band = (
        errors.groupby("rul_band", observed=True)
        .agg(
            engines=("unit_id", "count"),
            MAE=("abs_error", "mean"),
            mean_signed_error=("error", "mean"),
            late_prediction_pct=("error", lambda values: float((values > 0).mean() * 100.0)),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    signed_errors = errors["error"]
    residual_quantiles = signed_errors.quantile([0.05, 0.25, 0.5, 0.75, 0.95])

    # Impurity importances are an additional model diagnostic, not causal effects.
    tree_importance: dict[str, list[dict[str, Any]]] = {}
    for feature_set, model_name in [
        ("rolling_engineered", "RandomForest"),
        ("rolling_engineered", "XGBoost"),
        ("raw_sensors", "RandomForest"),
        ("raw_sensors", "XGBoost"),
    ]:
        model = fitted[(feature_set, model_name)]
        importance = tree_feature_importance(model, feature_sets[feature_set], top_k=20)
        key = f"{feature_set}_{model_name.lower()}"
        importance.to_csv(REPORTS_DIR / f"{key}_feature_importance.csv", index=False)
        plot_feature_importance(
            importance,
            f"{model_name} importance ({feature_set.replace('_', ' ')})",
            FIGURES_DIR / f"{key}_importance.png",
        )
        tree_importance[key] = importance.head(10).to_dict(orient="records")

    artifacts = REPORTS_DIR / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, artifacts / "selected_model.joblib")
    joblib.dump(selected_columns, artifacts / "selected_feature_cols.joblib")
    joblib.dump(cleaning, artifacts / "cleaning_report.joblib")

    comparison = candidates
    save_comparison_bar(comparison, FIGURES_DIR / "validation_feature_model_comparison.png")
    results = {
        "dataset": "NASA C-MAPSS FD001",
        "cleaning": {
            "missing_values_in_training_partition": int(train_raw_part.isna().sum().sum()),
            "duplicate_rows_in_training_partition": int(train_raw_part.duplicated().sum()),
            "dropped_columns": cleaning.dropped_columns,
            "near_constant_sensors": cleaning.near_constant_sensors,
            "feature_counts": {name: len(cols) for name, cols in feature_sets.items()},
            "rul_cap": RUL_CAP,
            "rolling_window": ROLLING_WINDOW,
        },
        "split": {
            "train_engines_for_validation_and_cv": int(train_features["unit_id"].nunique()),
            "validation_engines": int(validation_features["unit_id"].nunique()),
            "engine_sets_disjoint": True,
            "group_kfold_splits_for_tuned_models": 3,
            "random_state": RANDOM_STATE,
        },
        "validation": candidates,
        "selection": {
            "chosen_candidate": selected["candidate"],
            "feature_set": selected["feature_set"],
            "model": selected["model"],
            "rule": [
                "rank all candidates on validation NASA score, late-prediction percentage, MAE, and RMSE (lower is better)",
                "select the lowest unweighted mean of those four ranks",
                "break rank ties by NASA score, then late-prediction percentage, MAE, and RMSE",
            ],
            "selected_validation_metrics": selected,
            "test_metrics_not_used_for_selection": True,
        },
        "best_params": best_params,
        "test": [test_metrics],
        "error_analysis": {
            "test_engine_count": int(len(errors)),
            "mean_signed_error": float(errors["error"].mean()),
            "median_absolute_error": float(errors["abs_error"].median()),
            "mean_absolute_late_error": (
                float(signed_errors[signed_errors > 0].mean())
                if (signed_errors > 0).any()
                else 0.0
            ),
            "mean_absolute_early_error": (
                float(signed_errors[signed_errors < 0].abs().mean())
                if (signed_errors < 0).any()
                else 0.0
            ),
            "late_prediction_pct": float((errors["error"] > 0).mean() * 100.0),
            "early_prediction_pct": float((errors["error"] < 0).mean() * 100.0),
            "within_5_cycles_pct": float((errors["abs_error"] <= 5).mean() * 100.0),
            "within_10_cycles_pct": float((errors["abs_error"] <= 10).mean() * 100.0),
            "signed_error_quantiles": {
                str(int(q * 100)): float(value) for q, value in residual_quantiles.items()
            },
            "by_true_rul_band": error_by_band,
            "worst_5_engines": errors.head(5)[
                ["unit_id", "true_RUL", "pred_RUL", "error", "abs_error"]
            ].to_dict(orient="records"),
            "best_5_engines": errors.tail(5)[
                ["unit_id", "true_RUL", "pred_RUL", "error", "abs_error"]
            ].sort_values("abs_error").to_dict(orient="records"),
        },
        "tree_feature_importance": tree_importance,
    }
    (REPORTS_DIR / "feature_experiment_metrics.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nOfficial test metrics for the preselected candidate: {test_metrics}")
    print(f"Wrote {REPORTS_DIR / 'feature_experiment_metrics.json'}")


if __name__ == "__main__":
    main()
