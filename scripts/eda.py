#!/usr/bin/env python3
"""Generate reproducible exploratory analysis for NASA C-MAPSS FD001."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cmapss.cleaning import cleaning_diagnostics
from cmapss.config import FIGURES_DIR, REPORTS_DIR, SENSOR_COLS, SETTING_COLS
from cmapss.features import add_rul_labels
from cmapss.load import load_fd001


SELECTED_SENSORS = ["sensor_2", "sensor_4", "sensor_11", "sensor_15"]


def _save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train, test, test_rul = load_fd001()
    diagnostics = cleaning_diagnostics(train)
    train_labeled = add_rul_labels(train, cap=None)
    train_labeled["RUL_capped"] = train_labeled["RUL_uncapped"].clip(upper=125)
    lifetimes = train.groupby("unit_id")["cycle"].max().rename("lifetime_cycles")

    sensor_cols = list(SENSOR_COLS)
    feature_cols = list(SETTING_COLS) + sensor_cols
    describe = train[feature_cols].describe().T
    describe["missing"] = train[feature_cols].isna().sum()
    describe["n_unique"] = train[feature_cols].nunique(dropna=False)
    describe.to_csv(REPORTS_DIR / "eda_feature_summary.csv")

    # Sensor distributions are shown only for signals that vary in training.
    retained = [c for c in diagnostics.kept_sensors if c in train]
    ncols = 3
    nrows = int(np.ceil(len(retained) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.2 * nrows))
    for ax, col in zip(axes.flat, retained):
        sns.histplot(train[col], bins=35, kde=True, ax=ax, color="#4C72B0")
        ax.set_title(col)
    for ax in axes.flat[len(retained):]:
        ax.set_visible(False)
    fig.suptitle("FD001 retained sensor distributions", y=1.01)
    _save(fig, "eda_sensor_distributions.png")

    corr = train[retained].corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, cmap="vlag", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Training sensor correlation (retained sensors)")
    _save(fig, "eda_sensor_correlation.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(lifetimes, bins=20, kde=True, ax=ax, color="#55A868")
    ax.set_xlabel("Training engine lifetime (cycles)")
    ax.set_ylabel("Number of engines")
    ax.set_title("Run-to-failure engine lifetime distribution")
    _save(fig, "eda_engine_lifetimes.png")

    # Each panel uses a separate sensor scale; only deterministic sample units are shown.
    sample_units = [1, 2, 3, 4, 5]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col in zip(axes.flat, SELECTED_SENSORS):
        for unit_id in sample_units:
            trajectory = train.loc[train["unit_id"] == unit_id]
            ax.plot(trajectory["cycle"], trajectory[col], alpha=0.8, lw=1.1, label=f"Engine {unit_id}")
        ax.set_xlabel("Cycle")
        ax.set_ylabel(col)
        ax.set_title(f"{col}: sampled engine trajectories")
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Selected sensor readings over engine cycles")
    _save(fig, "eda_selected_sensor_trajectories.png")

    # Group observations by remaining life to compare healthy and late-life behavior.
    # RUL labels are derived only for the run-to-failure training trajectories.
    train_labeled["RUL_bin"] = (train_labeled["RUL_uncapped"] // 5) * 5
    degradation = (
        train_labeled.groupby("RUL_bin", observed=True)[SELECTED_SENSORS]
        .mean()
        .sort_index(ascending=False)
    )
    degradation.to_csv(REPORTS_DIR / "eda_degradation_by_rul.csv")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.flat, SELECTED_SENSORS):
        ax.plot(degradation.index, degradation[col], marker="o", ms=3, lw=1.4)
        ax.set_xlabel("Remaining life (cycles; binned by 5)")
        ax.set_ylabel(f"Mean {col}")
        ax.set_title(f"{col}: mean sensor value vs remaining life")
        ax.invert_xaxis()
    fig.suptitle("Training-set degradation patterns (uncapped RUL)")
    _save(fig, "eda_degradation_patterns.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(train_labeled["RUL_uncapped"], bins=35, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Uncapped training RUL")
    axes[0].set_xlabel("Remaining cycles")
    sns.histplot(train_labeled["RUL_capped"], bins=35, ax=axes[1], color="#C44E52")
    axes[1].set_title("Training target after 125-cycle cap")
    axes[1].set_xlabel("Capped remaining cycles")
    _save(fig, "eda_rul_distribution.png")

    upper_corr = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    strongest = upper_corr.abs().sort_values(ascending=False).head(10)
    near_constant = []
    for col in feature_cols:
        std = float(train[col].std())
        span = float(train[col].max() - train[col].min())
        if span > 0 and std / span < 1e-3:
            near_constant.append(col)

    summary = {
        "dataset": "NASA C-MAPSS FD001",
        "train": {
            "rows": int(len(train)),
            "columns": int(train.shape[1]),
            "engines": int(train["unit_id"].nunique()),
            "cycle_min": int(train["cycle"].min()),
            "cycle_max": int(train["cycle"].max()),
        },
        "test": {
            "rows": int(len(test)),
            "columns": int(test.shape[1]),
            "engines": int(test["unit_id"].nunique()),
            "missing_values": int(test.isna().sum().sum()),
            "duplicate_rows": int(test.duplicated().sum()),
            "duplicate_unit_cycle_keys": int(test.duplicated(["unit_id", "cycle"]).sum()),
        },
        "official_test_rul_labels": int(len(test_rul)),
        "missing_values_train": int(train.isna().sum().sum()),
        "duplicate_rows_train": int(train.duplicated().sum()),
        "duplicate_unit_cycle_keys_train": int(train.duplicated(["unit_id", "cycle"]).sum()),
        "constant_columns": diagnostics.dropped_columns,
        "near_constant_columns_std_over_range_below_0_001": near_constant,
        "kept_sensors": diagnostics.kept_sensors,
        "kept_settings": diagnostics.kept_settings,
        "engine_lifetime_cycles": {
            "min": int(lifetimes.min()),
            "median": float(lifetimes.median()),
            "mean": float(lifetimes.mean()),
            "max": int(lifetimes.max()),
        },
        "train_uncapped_rul": {
            "min": int(train_labeled["RUL_uncapped"].min()),
            "median": float(train_labeled["RUL_uncapped"].median()),
            "max": int(train_labeled["RUL_uncapped"].max()),
        },
        "strongest_retained_sensor_correlations": [
            {"sensor_pair": [str(pair[0]), str(pair[1])], "absolute_correlation": float(value)}
            for pair, value in strongest.items()
        ],
        "artifacts": [
            "reports/eda_feature_summary.csv",
            "reports/eda_degradation_by_rul.csv",
            "reports/figures/eda_sensor_distributions.png",
            "reports/figures/eda_sensor_correlation.png",
            "reports/figures/eda_engine_lifetimes.png",
            "reports/figures/eda_selected_sensor_trajectories.png",
            "reports/figures/eda_degradation_patterns.png",
            "reports/figures/eda_rul_distribution.png",
        ],
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
