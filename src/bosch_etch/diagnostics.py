"""Residual and process-deviation diagnostics.

These outputs are engineering review aids.  Large residuals or process
deviations identify candidates to inspect; they are not causal root-cause
proof and are not automatic pass/fail labels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURE_DIR, PROCESSED_DIR, TABLE_DIR
from .modeling import TARGETS, common_process_feature_columns


def _robust_z(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    median = float(numeric.median())
    mad = float((numeric - median).abs().median())
    q05, q25, q75, q95 = numeric.quantile([0.05, 0.25, 0.75, 0.95]).tolist()
    # Some setpoints are nearly discrete within a lot, making MAD almost zero.
    # Use the largest robust scale estimate so tiny logger quantisation does not
    # become a spurious 50-sigma event.
    scale = max(
        1.4826 * mad,
        float((q75 - q25) / 1.349),
        float((q95 - q05) / 3.2898),
    )
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(numeric.std(ddof=0))
    if not np.isfinite(scale) or scale <= 1e-12:
        return pd.Series(np.zeros(len(numeric)), index=numeric.index, dtype=float)
    return (numeric - median) / scale


def _percentile(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True) * 100.0


def best_model_predictions(
    predictions: pd.DataFrame,
    metric_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        best_model = (
            metric_summary.loc[metric_summary["target"] == target]
            .sort_values("oof_mae")
            .iloc[0]["model"]
        )
        selected = predictions.loc[
            (predictions["target"] == target) & (predictions["model"] == best_model)
        ].copy()
        residual_column = f"{target}__residual"
        selected[residual_column] = selected["residual_actual_minus_predicted"]
        selected[f"{target}__abs_residual_robust_z"] = _robust_z(selected[residual_column]).abs()
        selected[f"{target}__best_model"] = str(best_model)
        rows.append(
            selected[
                [
                    "wafer_id",
                    residual_column,
                    f"{target}__abs_residual_robust_z",
                    f"{target}__best_model",
                ]
            ]
        )
    result = rows[0]
    for frame in rows[1:]:
        result = result.merge(frame, on="wafer_id", how="outer", validate="one_to_one")
    return result


def process_deviation_candidates(
    modeling_table: pd.DataFrame,
    feature_columns: list[str],
    top_n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Mean and drift descriptors are easier to review than redundant p05/p95
    # columns. Standard-deviation terms are retained because cycle instability
    # can be physically meaningful.
    interpretable = [
        column
        for column in feature_columns
        if column.endswith(("__mean", "__std", "__last10_minus_first10", "__linear_slope_per_s"))
    ]
    z_table = pd.DataFrame(
        {column: _robust_z(modeling_table[column]) for column in interpretable},
        index=modeling_table.index,
    )

    long_rows: list[dict] = []
    summary_rows: list[dict] = []
    for index, wafer in modeling_table.iterrows():
        ranked = z_table.loc[index].abs().sort_values(ascending=False)
        finite = ranked[np.isfinite(ranked)].head(top_n)
        summary_rows.append(
            {
                "wafer_id": wafer["wafer_id"],
                "process_outlier_score": float(np.nanpercentile(ranked, 95)),
                "largest_abs_process_robust_z": float(ranked.iloc[0]),
            }
        )
        for rank, feature in enumerate(finite.index, start=1):
            series = modeling_table[feature]
            long_rows.append(
                {
                    "wafer_id": wafer["wafer_id"],
                    "rank": rank,
                    "process_feature": feature,
                    "observed_value": float(wafer[feature]),
                    "dataset_median": float(series.median()),
                    "robust_z_signed": float(z_table.loc[index, feature]),
                    "abs_robust_z": float(abs(z_table.loc[index, feature])),
                    "interpretation": "association candidate only; not causal proof",
                }
            )
    return pd.DataFrame(long_rows), pd.DataFrame(summary_rows)


def feature_target_associations(
    modeling_table: pd.DataFrame,
    feature_columns: list[str],
    top_n: int = 15,
) -> pd.DataFrame:
    rows: list[dict] = []
    for target in TARGETS:
        variable_columns = [
            column for column in feature_columns if modeling_table[column].nunique(dropna=True) > 1
        ]
        correlations = modeling_table[variable_columns].corrwith(
            modeling_table[target], method="spearman"
        )
        for feature, value in correlations.abs().nlargest(top_n).items():
            rows.append(
                {
                    "target": target,
                    "process_feature": feature,
                    "spearman_rho": float(correlations[feature]),
                    "abs_spearman_rho": float(abs(value)),
                    "caution": "unadjusted association; lot and conditioning may confound",
                }
            )
    return pd.DataFrame(rows)


def build_diagnostic_priority(
    kpis: pd.DataFrame,
    best_predictions: pd.DataFrame,
    process_summary: pd.DataFrame,
) -> pd.DataFrame:
    table = kpis.merge(best_predictions, on="wafer_id", validate="one_to_one")
    table = table.merge(process_summary, on="wafer_id", validate="one_to_one")
    residual_z_columns = [
        f"{target}__abs_residual_robust_z" for target in TARGETS
    ]
    table["model_residual_outlier_score"] = table[residual_z_columns].max(axis=1)
    table["model_residual_percentile"] = _percentile(table["model_residual_outlier_score"])
    table["process_outlier_percentile"] = _percentile(table["process_outlier_score"])
    table["diagnostic_priority_score"] = (
        0.45 * table["review_priority_percentile"]
        + 0.35 * table["model_residual_percentile"]
        + 0.20 * table["process_outlier_percentile"]
    )
    table["diagnostic_priority_percentile"] = _percentile(table["diagnostic_priority_score"])
    table["top_5pct_diagnostic_review_flag"] = table["diagnostic_priority_percentile"] >= 95.0
    return table.sort_values("diagnostic_priority_score", ascending=False).reset_index(drop=True)


def _save_model_figures(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    diagnostic_table: pd.DataFrame,
) -> None:
    best = summary.sort_values("oof_mae").groupby("target", as_index=False).first()
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, target in zip(axes.flat, TARGETS):
        model = best.loc[best["target"] == target, "model"].iloc[0]
        subset = predictions.loc[
            (predictions["target"] == target) & (predictions["model"] == model)
        ]
        ax.scatter(subset["actual"], subset["predicted"], c=subset["lot_number"], cmap="tab10", s=32, alpha=0.85)
        lower = min(subset["actual"].min(), subset["predicted"].min())
        upper = max(subset["actual"].max(), subset["predicted"].max())
        ax.plot([lower, upper], [lower, upper], "--", color="#333333", linewidth=1)
        metric = best.loc[best["target"] == target].iloc[0]
        ax.set(
            title=f"{target}\n{model}, OOF R2={metric['oof_r2']:.3f}, MAE={metric['oof_mae']:.3f}",
            xlabel="Actual",
            ylabel="Out-of-fold prediction",
        )
        ax.grid(alpha=0.18)
    fig.savefig(FIGURE_DIR / "model_oof_actual_vs_predicted.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    skill = summary.loc[summary["model"] != "dummy_median"].copy()
    pivot = skill.pivot(index="target", columns="model", values="mae_skill_vs_dummy_pct")
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    pivot.plot.bar(ax=ax, color=["#176B87", "#64CCC5", "#F4A261"])
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set(title="Lot-group OOF MAE skill versus median baseline", ylabel="MAE improvement (%)", xlabel="")
    ax.legend(title="Model", frameon=False)
    ax.grid(axis="y", alpha=0.18)
    fig.savefig(FIGURE_DIR / "model_skill_vs_dummy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    top = diagnostic_table.head(15).sort_values("diagnostic_priority_score")
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    colors = np.where(top["top_5pct_diagnostic_review_flag"], "#E74646", "#176B87")
    ax.barh(top["wafer_id"], top["diagnostic_priority_score"], color=colors)
    ax.set(title="Engineering diagnostic review priority", xlabel="Composite percentile score", ylabel="")
    ax.grid(axis="x", alpha=0.18)
    fig.savefig(FIGURE_DIR / "diagnostic_priority_top15.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_diagnostic_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
    modeling_table = pd.read_csv(PROCESSED_DIR / "modeling_table.csv.gz")
    predictions = pd.read_csv(PROCESSED_DIR / "model_oof_predictions.csv")
    summary = pd.read_csv(TABLE_DIR / "model_metric_summary.csv")
    process_features = pd.read_csv(PROCESSED_DIR / "process_features_phase1.csv.gz")
    availability = pd.read_csv(PROCESSED_DIR / "process_feature_availability.csv")
    feature_columns = common_process_feature_columns(process_features, availability)

    best_predictions = best_model_predictions(predictions, summary)
    candidates, process_summary = process_deviation_candidates(modeling_table, feature_columns)
    associations = feature_target_associations(modeling_table, feature_columns)
    diagnostic = build_diagnostic_priority(kpis, best_predictions, process_summary)

    best_predictions.to_csv(PROCESSED_DIR / "best_model_oof_residuals.csv", index=False)
    candidates.to_csv(TABLE_DIR / "process_deviation_candidates.csv", index=False)
    associations.to_csv(TABLE_DIR / "feature_target_associations.csv", index=False)
    diagnostic.to_csv(PROCESSED_DIR / "diagnostic_priority.csv", index=False)
    _save_model_figures(predictions, summary, diagnostic)
    return diagnostic, candidates, associations
