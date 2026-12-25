#!/usr/bin/env python3
"""Explain the validation-selected final model with SHAP values."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cmapss.cleaning import CleaningReport
from cmapss.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR
from cmapss.features import prepare_frame
from cmapss.load import load_fd001
from cmapss.split import last_cycle_per_engine


def _feature_family(feature: str) -> str:
    for suffix, family in [
        ("_roll_mean", "rolling_mean"),
        ("_roll_std", "rolling_std"),
        ("_roll_slope", "rolling_slope"),
    ]:
        if feature.endswith(suffix):
            return family
    return "raw"


def _sensor_name(feature: str) -> str:
    for suffix in ("_roll_mean", "_roll_std", "_roll_slope"):
        if feature.endswith(suffix):
            return feature[: -len(suffix)]
    return feature


def main() -> None:
    artifacts = REPORTS_DIR / "artifacts"
    model_path = artifacts / "selected_model.joblib"
    features_path = artifacts / "selected_feature_cols.joblib"
    cleaning_path = artifacts / "cleaning_report.joblib"
    if not all(path.exists() for path in [model_path, features_path, cleaning_path]):
        raise FileNotFoundError("Run scripts/run_experiment.py before SHAP analysis.")

    metrics_path = REPORTS_DIR / "feature_experiment_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    selected = metrics["selection"]
    feature_set = selected["feature_set"]
    model_name = selected["model"]
    model = joblib.load(model_path)
    feature_cols = joblib.load(features_path)
    cleaning: CleaningReport = joblib.load(cleaning_path)

    train_raw, test_raw, _ = load_fd001()
    training = prepare_frame(train_raw, cleaning, add_rul=True)
    test_frame = prepare_frame(test_raw, cleaning, add_rul=False)
    background = training[feature_cols].sample(
        n=min(200, len(training)), random_state=RANDOM_STATE
    )
    test_last = last_cycle_per_engine(test_frame).sort_values("unit_id").reset_index(drop=True)
    explain_data = test_last[feature_cols].to_numpy(dtype=float)

    if hasattr(model, "named_steps"):
        scaler = model.named_steps["scaler"]
        estimator = model.named_steps["model"]
        background_values = scaler.transform(background.to_numpy(dtype=float))
        explain_values = scaler.transform(explain_data)
        explainer = shap.LinearExplainer(estimator, background_values)
    else:
        estimator = model
        background_values = background.to_numpy(dtype=float)
        explain_values = explain_data
        explainer = shap.TreeExplainer(
            estimator,
            data=background_values,
            feature_perturbation="interventional",
        )

    explanation = explainer(explain_values)
    explanation.feature_names = feature_cols
    explanation.data = explain_values
    values = np.asarray(explanation.values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2 or values.shape[1] != len(feature_cols):
        raise ValueError(f"Unexpected SHAP value shape: {values.shape}")

    mean_abs = np.abs(values).mean(axis=0)
    mean_shap = values.mean(axis=0)
    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_shap,
            "feature_family": [_feature_family(col) for col in feature_cols],
            "sensor_or_setting": [_sensor_name(col) for col in feature_cols],
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(REPORTS_DIR / "shap_global_importance.csv", index=False)

    family = (
        importance.groupby("feature_family", as_index=False)
        .agg(
            feature_count=("feature", "count"),
            sum_mean_abs_shap=("mean_abs_shap", "sum"),
            mean_abs_shap_per_feature=("mean_abs_shap", "mean"),
        )
        .sort_values("sum_mean_abs_shap", ascending=False)
    )
    family.to_csv(REPORTS_DIR / "shap_feature_family_importance.csv", index=False)

    sensor = (
        importance.groupby("sensor_or_setting", as_index=False)
        .agg(sum_mean_abs_shap=("mean_abs_shap", "sum"))
        .sort_values("sum_mean_abs_shap", ascending=False)
    )
    sensor.to_csv(REPORTS_DIR / "shap_sensor_importance.csv", index=False)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(
        values,
        explain_values,
        feature_names=feature_cols,
        show=False,
        max_display=20,
    )
    plt.gcf().set_size_inches(10, 8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_summary.png", dpi=160, bbox_inches="tight")
    plt.close()

    shap.summary_plot(
        values,
        explain_values,
        feature_names=feature_cols,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.gcf().set_size_inches(10, 8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_bar.png", dpi=160, bbox_inches="tight")
    plt.close()

    test_errors = pd.read_csv(REPORTS_DIR / "selected_per_engine_errors.csv")
    difficult_unit = int(test_errors.loc[test_errors["abs_error"].idxmax(), "unit_id"])
    example_indices = {
        "deterministic_test_example": 0,
        "largest_absolute_test_error": int(
            np.flatnonzero(test_last["unit_id"].to_numpy() == difficult_unit)[0]
        ),
    }
    examples = {}
    base_values = np.asarray(explanation.base_values).reshape(-1)
    for label, example_index in example_indices.items():
        shap.plots.waterfall(explanation[example_index], max_display=15, show=False)
        plt.gcf().set_size_inches(10, 7)
        plt.tight_layout()
        figure_name = (
            "shap_example_waterfall.png"
            if label == "deterministic_test_example"
            else "shap_difficult_example_waterfall.png"
        )
        plt.savefig(FIGURES_DIR / figure_name, dpi=160, bbox_inches="tight")
        plt.close()

        local_order = np.argsort(np.abs(values[example_index]))[::-1][:15]
        row = {
            "unit_id": int(test_last.loc[example_index, "unit_id"]),
            "feature_set": feature_set,
            "model": model_name,
            "predicted_RUL": float(
                model.predict(explain_data[example_index : example_index + 1])[0]
            ),
            "base_value": float(base_values[example_index]),
            "top_contributions": [
                {
                    "feature": feature_cols[idx],
                    "feature_value_as_model_input": float(explain_values[example_index, idx]),
                    "shap_value": float(values[example_index, idx]),
                }
                for idx in local_order
            ],
        }
        examples[label] = row

    examples["largest_absolute_test_error"]["true_RUL"] = float(
        test_errors.loc[test_errors["unit_id"] == difficult_unit, "true_RUL"].iloc[0]
    )
    examples["largest_absolute_test_error"]["signed_error"] = float(
        test_errors.loc[test_errors["unit_id"] == difficult_unit, "error"].iloc[0]
    )
    examples["largest_absolute_test_error"]["selection_note"] = (
        "Chosen for post-selection error analysis only; not used for model selection."
    )
    (REPORTS_DIR / "shap_example.json").write_text(
        json.dumps(examples["deterministic_test_example"], indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "shap_difficult_example.json").write_text(
        json.dumps(examples["largest_absolute_test_error"], indent=2), encoding="utf-8"
    )

    native_name = f"{feature_set}_{model_name.lower()}_feature_importance.csv"
    native_path = REPORTS_DIR / native_name
    comparison: dict[str, object] = {
        "shap_model": model_name,
        "feature_set": feature_set,
        "native_importance_comparable": native_path.exists(),
    }
    if native_path.exists():
        native = pd.read_csv(native_path)
        native = native.rename(columns={"importance": "native_importance"})
        native_comparison = native.merge(
            importance[["feature", "mean_abs_shap"]], on="feature", how="outer"
        )
        native_comparison.to_csv(REPORTS_DIR / "shap_vs_native_importance.csv", index=False)
        comparison["native_importance_scope"] = (
            "same selected model family and feature set, fit during grouped validation; "
            "SHAP describes the final refit model"
        )
    else:
        comparison["native_importance_scope"] = (
            "The selected linear model has no native tree impurity importance; "
            "compare SHAP with the available RF/XGBoost importance as cross-model context."
        )
        native_frames = []
        for tree_name in ("randomforest", "xgboost"):
            tree_path = REPORTS_DIR / f"{feature_set}_{tree_name}_feature_importance.csv"
            if tree_path.exists():
                tree = pd.read_csv(tree_path).rename(
                    columns={"importance": "native_importance"}
                )
                tree["tree_model"] = tree_name
                native_frames.append(tree)
        if native_frames:
            pd.concat(native_frames, ignore_index=True).to_csv(
                REPORTS_DIR / "shap_vs_native_importance.csv", index=False
            )
            comparison["available_tree_importance"] = [
                frame["tree_model"].iloc[0] for frame in native_frames
            ]

    report = {
        "selected_model": model_name,
        "feature_set": feature_set,
        "explained_test_engines": int(len(test_last)),
        "background_rows_sampled_from_training": int(len(background)),
        "global_top_10": importance.head(10).to_dict(orient="records"),
        "feature_families": family.to_dict(orient="records"),
        "top_sensors_or_settings": sensor.head(10).to_dict(orient="records"),
        "local_examples": examples,
        "native_importance_comparison": comparison,
        "limitations": [
            "SHAP values explain model attribution relative to a background distribution; they are not causal effects.",
            "Correlated sensors can share or exchange attribution, so per-feature ranks may be unstable.",
            "Interventional explanations depend on the chosen background sample and can combine unrealistic correlated feature values.",
            "Attributions explain this fitted model and dataset, not physical failure mechanisms.",
        ],
    }
    (REPORTS_DIR / "shap_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
