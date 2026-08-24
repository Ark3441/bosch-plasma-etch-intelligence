"""Output-metric deviation profiles and process diagnostics.

The seven output metrics are kept as a profile instead of being collapsed into
one weighted score. Percentiles indicate relative deviation from a reference
distribution; they are engineering triage aids, not defect probabilities or
causal proof.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURE_DIR, PROCESSED_DIR, TABLE_DIR
from .modeling import TARGETS, common_process_feature_columns


OUTPUT_METRICS: tuple[dict[str, str], ...] = (
    {"metric_key": "left_minus_right_si_um", "metric_label": "Left − Right", "family": "spatial", "family_label": "공간 형상", "unit": "µm"},
    {"metric_key": "top_minus_bottom_si_um", "metric_label": "Top − Bottom", "family": "spatial", "family_label": "공간 형상", "unit": "µm"},
    {"metric_key": "center_minus_edge_si_um", "metric_label": "Center − Edge", "family": "spatial", "family_label": "공간 형상", "unit": "µm"},
    {"metric_key": "selectivity_ratio_of_means", "metric_label": "Selectivity", "family": "etch_material", "family_label": "식각량·재료", "unit": "ratio"},
    {"metric_key": "cv_si_nonuniformity_pct", "metric_label": "균일도 (CV)", "family": "spatial", "family_label": "공간 형상", "unit": "%"},
    {"metric_key": "mean_si_etch_um", "metric_label": "평균 Si 식각", "family": "etch_material", "family_label": "식각량·재료", "unit": "µm"},
    {"metric_key": "mean_oxide_etch_um", "metric_label": "평균 SiO₂ 식각", "family": "etch_material", "family_label": "식각량·재료", "unit": "µm"},
)

PROCESS_PHASE_SUMMARIES: tuple[dict[str, str | int], ...] = (
    {"summary_key": "phase_mean", "summary_label": "Phase 평균", "summary_order": 0},
    {"summary_key": "cycle_to_cycle_std", "summary_label": "Cycle 간 변동", "summary_order": 1},
    {"summary_key": "last10_minus_first10", "summary_label": "후반 10 − 초반 10", "summary_order": 2},
    {"summary_key": "linear_drift_per_cycle", "summary_label": "Cycle당 선형 drift", "summary_order": 3},
)


def _scale_statistics(values: pd.Series) -> dict[str, float]:
    """Return stable location and scale estimates for a numeric reference."""
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    mean = float(numeric.mean())
    median = float(numeric.median())
    std = float(numeric.std(ddof=0))
    mad = float((numeric - median).abs().median())
    q05, q25, q75, q95 = numeric.quantile([0.05, 0.25, 0.75, 0.95]).tolist()
    mad_scale = 1.4826 * mad
    iqr_scale = float((q75 - q25) / 1.349)
    central90_scale = float((q95 - q05) / 3.2898)

    # A tiny MAD is common when process set-points are quantised. Taking the
    # largest independent estimate avoids artificial dozens-of-sigma events.
    hybrid_scale = max(mad_scale, iqr_scale, central90_scale)
    if not np.isfinite(hybrid_scale) or hybrid_scale <= 1e-12:
        hybrid_scale = std
    if not np.isfinite(hybrid_scale) or hybrid_scale <= 1e-12:
        hybrid_scale = 1.0
    if not np.isfinite(std) or std <= 1e-12:
        std = np.nan
    return {
        "reference_mean": mean,
        "reference_median": median,
        "reference_std": std,
        "mad_scale": mad_scale,
        "iqr_scale": iqr_scale,
        "central90_scale": central90_scale,
        "hybrid_robust_scale": hybrid_scale,
    }


def _robust_z(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    stats = _scale_statistics(numeric)
    return (numeric - stats["reference_median"]) / stats["hybrid_robust_scale"]


def _percentile(values: pd.Series) -> pd.Series:
    return values.rank(method="average", pct=True) * 100.0


def _conditioning_key(kpis: pd.DataFrame) -> pd.Series:
    code = kpis["conditioning_code"].fillna("Unknown").astype(str).str.strip()
    surface = kpis["conditioning_surface"].fillna("Unknown").astype(str).str.strip()
    return code + " | " + surface


def build_output_metric_deviation_profiles(kpis: pd.DataFrame) -> pd.DataFrame:
    """Build leave-one-out profiles under conditioning and global references."""
    base = kpis.copy().reset_index(drop=True)
    base["conditioning_key"] = _conditioning_key(base)
    rows: list[dict] = []
    scopes = (
        ("conditioning", "동일 Conditioning (권장)"),
        ("global", "전체 88 WF"),
    )
    for reference_scope, reference_scope_label in scopes:
        for row_index, wafer in base.iterrows():
            reference_mask = base.index != row_index
            if reference_scope == "conditioning":
                reference_mask &= base["conditioning_key"].eq(wafer["conditioning_key"])
            reference = base.loc[reference_mask]
            if len(reference) < 5:
                raise ValueError(
                    f"Too few reference wafers for {wafer['wafer_id']} ({reference_scope})"
                )

            for metric in OUTPUT_METRICS:
                metric_key = metric["metric_key"]
                stats = _scale_statistics(reference[metric_key])
                observed = float(wafer[metric_key])
                deviation_mean = observed - stats["reference_mean"]
                deviation_median = observed - stats["reference_median"]
                standard_z = (
                    deviation_mean / stats["reference_std"]
                    if np.isfinite(stats["reference_std"])
                    else np.nan
                )
                hybrid_z = deviation_median / stats["hybrid_robust_scale"]
                rows.append(
                    {
                        "wafer_id": wafer["wafer_id"],
                        "lot_number": int(wafer["lot_number"]),
                        "conditioning_key": wafer["conditioning_key"],
                        "reference_scope": reference_scope,
                        "reference_scope_label": reference_scope_label,
                        **metric,
                        "observed_value": observed,
                        "reference_n": int(len(reference)),
                        **stats,
                        "signed_deviation_from_mean": deviation_mean,
                        "signed_deviation_from_median": deviation_median,
                        "standard_z": standard_z,
                        "hybrid_robust_z": hybrid_z,
                        "abs_hybrid_robust_z": abs(hybrid_z),
                    }
                )

    profiles = pd.DataFrame(rows)
    profiles["deviation_percentile"] = profiles.groupby(
        ["reference_scope", "metric_key"], sort=False
    )["abs_hybrid_robust_z"].transform(_percentile)
    profiles["review_flag_95"] = profiles["deviation_percentile"] >= 95.0
    profiles["status"] = np.select(
        [profiles["deviation_percentile"] >= 95.0, profiles["deviation_percentile"] >= 90.0],
        ["우선 검토", "관찰"],
        default="일반 범위",
    )
    profiles["direction"] = np.select(
        [profiles["signed_deviation_from_median"] > 0, profiles["signed_deviation_from_median"] < 0],
        ["기준보다 높음", "기준보다 낮음"],
        default="기준과 동일",
    )
    metric_order = {metric["metric_key"]: index for index, metric in enumerate(OUTPUT_METRICS)}
    profiles["metric_order"] = profiles["metric_key"].map(metric_order)
    return profiles.sort_values(
        ["reference_scope", "wafer_id", "metric_order"]
    ).reset_index(drop=True)


def best_model_predictions(predictions: pd.DataFrame, metric_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        best_model = (
            metric_summary.loc[metric_summary["target"] == target]
            .sort_values("oof_mae").iloc[0]["model"]
        )
        selected = predictions.loc[
            (predictions["target"] == target) & (predictions["model"] == best_model)
        ].copy()
        residual_column = f"{target}__residual"
        selected[residual_column] = selected["residual_actual_minus_predicted"]
        selected[f"{target}__abs_residual_robust_z"] = _robust_z(selected[residual_column]).abs()
        selected[f"{target}__best_model"] = str(best_model)
        rows.append(selected[[
            "wafer_id", residual_column,
            f"{target}__abs_residual_robust_z", f"{target}__best_model",
        ]])
    result = rows[0]
    for frame in rows[1:]:
        result = result.merge(frame, on="wafer_id", how="outer", validate="one_to_one")
    return result


def _process_practical_floor(
    summary_key: str,
    logger_resolution: float,
    reference_cycles: float,
) -> float:
    """Translate one raw logger increment into a feature-level effect floor."""
    if not np.isfinite(logger_resolution) or logger_resolution <= 0:
        return np.nan
    if summary_key == "linear_drift_per_cycle":
        cycles = max(float(reference_cycles), 10.0)
        return float(logger_resolution / cycles)
    # Mean, scatter and first/last differences must move by at least one raw
    # logger increment before they are treated as a practically large effect.
    return float(logger_resolution)


def build_process_phase_deviation_profiles(
    phase_profiles: pd.DataFrame,
    kpis: pd.DataFrame,
    sensor_resolutions: pd.DataFrame,
) -> pd.DataFrame:
    """Build condition-aware, resolution-aware deviations for every phase.

    Unlike a z-score-only screen, the denominator cannot fall below one native
    logger increment (or one increment spread across the run for a slope).
    The values are still exploratory associations, not probabilities or causal
    root-cause evidence.
    """
    metadata = kpis[[
        "wafer_id", "lot_number", "conditioning_code", "conditioning_surface"
    ]].copy()
    metadata["conditioning_key"] = _conditioning_key(metadata)
    base = phase_profiles.merge(metadata, on="wafer_id", how="inner", validate="many_to_one")
    base = base.merge(
        sensor_resolutions[[
            "process_sensor", "group_count", "total_process_groups",
            "groups_with_observed_steps", "logger_resolution", "resolution_available",
            "resolution_method", "resolution_interpretation",
        ]],
        on="process_sensor",
        how="left",
        validate="many_to_one",
    )
    # Rank only the stable 31-parameter schema shared by all process groups.
    base["common_process_sensor"] = base["group_count"].eq(base["total_process_groups"])

    summary_map = {
        str(item["summary_key"]): (str(item["summary_label"]), int(item["summary_order"]))
        for item in PROCESS_PHASE_SUMMARIES
    }
    value_columns = list(summary_map)
    id_columns = [
        "wafer_id", "lot_number", "conditioning_key", "group_name",
        "raw_feature", "process_sensor", "phase_key", "phase_label",
        "phase_label_ko", "phase_order", "phase_start_s", "phase_end_s",
        "phase_duration_s", "phase_mapping_basis", "cycles_included",
        "group_count", "total_process_groups", "groups_with_observed_steps",
        "logger_resolution", "resolution_available", "resolution_method",
        "resolution_interpretation", "common_process_sensor",
    ]
    long = base.melt(
        id_vars=id_columns,
        value_vars=value_columns,
        var_name="summary_key",
        value_name="observed_value",
    )
    long["summary_label"] = long["summary_key"].map(lambda key: summary_map[key][0])
    long["summary_order"] = long["summary_key"].map(lambda key: summary_map[key][1])

    rows: list[dict] = []
    group_columns = ["process_sensor", "phase_key", "summary_key"]
    scopes = (("conditioning", "동일 Conditioning (권장)"), ("global", "전체 88 WF"))
    for (sensor, phase_key, summary_key), feature_group in long.groupby(group_columns, sort=False):
        feature_group = feature_group.reset_index(drop=True)
        for reference_scope, reference_scope_label in scopes:
            for row_index, wafer in feature_group.iterrows():
                reference_mask = feature_group.index != row_index
                if reference_scope == "conditioning":
                    reference_mask &= feature_group["conditioning_key"].eq(wafer["conditioning_key"])
                reference = feature_group.loc[reference_mask]
                if len(reference) < 5:
                    raise ValueError(
                        f"Too few process references for {wafer['wafer_id']} "
                        f"{sensor}/{phase_key}/{summary_key} ({reference_scope})"
                    )
                stats = _scale_statistics(reference["observed_value"])
                observed = float(wafer["observed_value"])
                signed_deviation = observed - stats["reference_median"]
                reference_cycles = float(reference["cycles_included"].median())
                logger_resolution = float(wafer["logger_resolution"])
                practical_floor = _process_practical_floor(
                    str(summary_key), logger_resolution, reference_cycles
                )
                effective_scale = stats["hybrid_robust_scale"]
                if np.isfinite(practical_floor):
                    effective_scale = max(effective_scale, practical_floor)
                practical_effect = signed_deviation / effective_scale
                rows.append(
                    {
                        **wafer.to_dict(),
                        "reference_scope": reference_scope,
                        "reference_scope_label": reference_scope_label,
                        "reference_n": int(len(reference)),
                        **stats,
                        "signed_deviation_from_median": signed_deviation,
                        "reference_cycles_median": reference_cycles,
                        "practical_floor": practical_floor,
                        "effective_scale": effective_scale,
                        "practical_effect_signed": practical_effect,
                        "abs_practical_effect": abs(practical_effect),
                        "eligible_for_candidate_ranking": bool(
                            wafer["common_process_sensor"]
                            and wafer["resolution_available"]
                            and np.isfinite(practical_effect)
                        ),
                    }
                )

    result = pd.DataFrame(rows)
    result["feature_deviation_percentile"] = result.groupby(
        ["reference_scope", "process_sensor", "phase_key", "summary_key"], sort=False
    )["abs_practical_effect"].transform(_percentile)
    return result.sort_values(
        ["reference_scope", "wafer_id", "process_sensor", "phase_order", "summary_order"]
    ).reset_index(drop=True)


def process_deviation_candidates(
    phase_deviations: pd.DataFrame,
    top_n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select top distinct sensors after phase- and resolution-aware scoring."""
    eligible = phase_deviations.loc[
        phase_deviations["eligible_for_candidate_ranking"]
    ].copy()
    eligible = eligible.sort_values(
        ["reference_scope", "wafer_id", "process_sensor", "abs_practical_effect", "phase_order", "summary_order"],
        ascending=[True, True, True, False, True, True],
    )
    representative = eligible.groupby(
        ["reference_scope", "wafer_id", "process_sensor"], as_index=False, sort=False
    ).first()
    representative["sensor_effect_score"] = representative["abs_practical_effect"]
    representative["deviation_percentile"] = representative.groupby(
        ["reference_scope", "process_sensor"], sort=False
    )["sensor_effect_score"].transform(_percentile)

    supporting = eligible.assign(
        supporting=lambda frame: frame["abs_practical_effect"].ge(1.0).astype(int)
    ).groupby(
        ["reference_scope", "wafer_id", "process_sensor"], as_index=False
    )["supporting"].sum().rename(columns={"supporting": "supporting_phase_summary_count"})
    representative = representative.merge(
        supporting,
        on=["reference_scope", "wafer_id", "process_sensor"],
        how="left",
        validate="one_to_one",
    )
    representative["status"] = np.select(
        [
            representative["deviation_percentile"].ge(95.0)
            & representative["sensor_effect_score"].ge(1.0),
            representative["deviation_percentile"].ge(90.0)
            & representative["sensor_effect_score"].ge(1.0),
        ],
        ["우선 검토", "관찰"],
        default="참고",
    )
    representative["interpretation"] = (
        "phase-linked association candidate; not defect probability or causal proof"
    )

    ranked = representative.sort_values(
        ["reference_scope", "wafer_id", "deviation_percentile", "sensor_effect_score", "process_sensor"],
        ascending=[True, True, False, False, True],
    )
    candidates = ranked.groupby(
        ["reference_scope", "wafer_id"], as_index=False, sort=False
    ).head(top_n).copy()
    candidates["rank"] = candidates.groupby(
        ["reference_scope", "wafer_id"], sort=False
    ).cumcount() + 1

    conditioning = representative.loc[representative["reference_scope"].eq("conditioning")]
    summary = conditioning.groupby("wafer_id", as_index=False).agg(
        process_max_deviation_percentile=("deviation_percentile", "max"),
        process_max_practical_effect=("sensor_effect_score", "max"),
        process_review_sensor_count_95=("status", lambda values: int((values == "우선 검토").sum())),
    )
    return candidates.sort_values(
        ["reference_scope", "wafer_id", "rank"]
    ).reset_index(drop=True), summary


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
            rows.append({
                "target": target,
                "process_feature": feature,
                "spearman_rho": float(correlations[feature]),
                "abs_spearman_rho": float(abs(value)),
                "caution": "unadjusted association; lot and conditioning may confound",
            })
    return pd.DataFrame(rows)


def build_diagnostic_context(
    kpis: pd.DataFrame,
    best_predictions: pd.DataFrame,
    process_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Join review evidence without collapsing it into a weighted score."""
    table = kpis.merge(best_predictions, on="wafer_id", validate="one_to_one")
    table = table.merge(process_summary, on="wafer_id", validate="one_to_one")
    residual_z_columns = [f"{target}__abs_residual_robust_z" for target in TARGETS]
    table["largest_model_residual_robust_z"] = table[residual_z_columns].max(axis=1)
    return table.sort_values("wafer_id").reset_index(drop=True)


def _save_model_figures(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    profiles: pd.DataFrame,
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
            xlabel="Actual", ylabel="Out-of-fold prediction",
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

    conditioning = profiles.loc[profiles["reference_scope"] == "conditioning"]
    heatmap = conditioning.pivot(index="wafer_id", columns="metric_key", values="deviation_percentile")
    key_order = [metric["metric_key"] for metric in OUTPUT_METRICS]
    label_order = ["Left - Right", "Top - Bottom", "Center - Edge", "Selectivity", "Uniformity (CV)", "Mean Si etch", "Mean SiO2 etch"]
    heatmap = heatmap[key_order]
    top_ids = heatmap.max(axis=1).nlargest(15).index
    heatmap = heatmap.loc[top_ids[::-1]]
    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
    image = ax.imshow(heatmap.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(key_order)), label_order, rotation=35, ha="right")
    ax.set_yticks(range(len(heatmap)), heatmap.index)
    ax.set_title("Top wafers by seven-metric deviation profile (same conditioning)")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Deviation percentile")
    fig.savefig(FIGURE_DIR / "output_metric_deviation_top15.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_diagnostic_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
    modeling_table = pd.read_csv(PROCESSED_DIR / "modeling_table.csv.gz")
    predictions = pd.read_csv(PROCESSED_DIR / "model_oof_predictions.csv")
    summary = pd.read_csv(TABLE_DIR / "model_metric_summary.csv")
    process_features = pd.read_csv(PROCESSED_DIR / "process_features_phase1.csv.gz")
    phase_profiles = pd.read_csv(PROCESSED_DIR / "process_phase_profiles.csv.gz")
    sensor_resolutions = pd.read_csv(TABLE_DIR / "process_sensor_resolution.csv")
    availability = pd.read_csv(PROCESSED_DIR / "process_feature_availability.csv")
    feature_columns = common_process_feature_columns(process_features, availability)

    profiles = build_output_metric_deviation_profiles(kpis)
    best_predictions = best_model_predictions(predictions, summary)
    phase_deviations = build_process_phase_deviation_profiles(
        phase_profiles, kpis, sensor_resolutions
    )
    candidates, process_summary = process_deviation_candidates(phase_deviations)
    associations = feature_target_associations(modeling_table, feature_columns)
    context = build_diagnostic_context(kpis, best_predictions, process_summary)

    profiles.to_csv(PROCESSED_DIR / "output_metric_deviation_profiles.csv", index=False)
    best_predictions.to_csv(PROCESSED_DIR / "best_model_oof_residuals.csv", index=False)
    phase_deviations.to_csv(
        PROCESSED_DIR / "process_phase_deviation_profiles.csv.gz",
        index=False,
        compression="gzip",
    )
    candidates.to_csv(TABLE_DIR / "process_deviation_candidates.csv", index=False)
    associations.to_csv(TABLE_DIR / "feature_target_associations.csv", index=False)
    context.to_csv(PROCESSED_DIR / "diagnostic_context.csv", index=False)
    _save_model_figures(predictions, summary, profiles)
    return context, candidates, associations
