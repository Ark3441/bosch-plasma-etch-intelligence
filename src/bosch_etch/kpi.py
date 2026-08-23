from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if abs(denominator) > 1e-12 else np.nan


def compute_one_wafer_kpis(
    wafer: pd.DataFrame,
    center_max_mm: float = 38.0,
    edge_min_mm: float = 70.0,
) -> dict[str, float | int | str]:
    if wafer.empty:
        raise ValueError("Wafer table is empty")
    wafer_ids = wafer["wafer_id"].dropna().unique()
    if len(wafer_ids) != 1:
        raise ValueError(f"Expected exactly one wafer_id, received {wafer_ids}")

    si = wafer["si_etch"].to_numpy(dtype=float)
    oxide = wafer["oxide_etch"].to_numpy(dtype=float)
    radius = wafer["radius_mm"].to_numpy(dtype=float)
    x = wafer["x_mm"].to_numpy(dtype=float)
    y = wafer["y_mm"].to_numpy(dtype=float)

    mean_si = float(np.nanmean(si))
    mean_oxide = float(np.nanmean(oxide))
    std_si = float(np.nanstd(si, ddof=0))
    p05, p95 = np.nanpercentile(si, [5, 95])
    center_mean = float(np.nanmean(si[radius <= center_max_mm]))
    edge_mean = float(np.nanmean(si[radius >= edge_min_mm]))
    left_mean = float(np.nanmean(si[x < 0]))
    right_mean = float(np.nanmean(si[x > 0]))
    top_mean = float(np.nanmean(si[y > 0]))
    bottom_mean = float(np.nanmean(si[y < 0]))
    radial_slope = float(np.polyfit(radius, si, 1)[0])

    return {
        "wafer_id": str(wafer_ids[0]),
        "lot_number": int(wafer["lot_number"].iloc[0]),
        "wafer_number": int(wafer["wafer_number"].iloc[0]),
        "n_points": int(len(wafer)),
        "mean_si_etch_um": mean_si,
        "std_si_etch_um": std_si,
        "cv_si_nonuniformity_pct": 100.0 * _safe_ratio(std_si, mean_si),
        "range_si_nonuniformity_pct": 100.0 * _safe_ratio(float(np.nanmax(si) - np.nanmin(si)), 2.0 * mean_si),
        "p05_p95_si_nonuniformity_pct": 100.0 * _safe_ratio(float(p95 - p05), 2.0 * mean_si),
        "mean_oxide_etch_um": mean_oxide,
        "selectivity_ratio_of_means": _safe_ratio(mean_si, mean_oxide),
        "center_mean_si_um": center_mean,
        "edge_mean_si_um": edge_mean,
        "center_minus_edge_si_um": center_mean - edge_mean,
        "left_minus_right_si_um": left_mean - right_mean,
        "top_minus_bottom_si_um": top_mean - bottom_mean,
        "radial_slope_si_um_per_mm": radial_slope,
        "original_postox_missing_count": int(wafer["postox_original_missing"].sum()),
        "original_postox_missing_pct": 100.0 * float(wafer["postox_original_missing"].mean()),
    }


def compute_all_wafer_kpis(measurements: pd.DataFrame) -> pd.DataFrame:
    rows = [
        compute_one_wafer_kpis(group)
        for _, group in measurements.groupby("wafer_id", sort=True)
    ]
    return pd.DataFrame(rows).sort_values(["lot_number", "wafer_number"]).reset_index(drop=True)


def add_review_priority_score(kpis: pd.DataFrame) -> pd.DataFrame:
    """Create a transparent review-priority score, not an automatic fail label.

    Each component is converted to an empirical percentile after robust
    median/MAD scaling. Higher means more unusual relative to this dataset.
    """
    df = kpis.copy()
    components = {
        "cv_si_nonuniformity_pct": 0.25,
        "center_minus_edge_si_um": 0.25,
        "left_minus_right_si_um": 0.15,
        "top_minus_bottom_si_um": 0.15,
        "radial_slope_si_um_per_mm": 0.10,
        "original_postox_missing_pct": 0.10,
    }
    weighted = np.zeros(len(df), dtype=float)
    for column, weight in components.items():
        values = df[column].to_numpy(dtype=float)
        median = np.nanmedian(values)
        mad = np.nanmedian(np.abs(values - median))
        scale = 1.4826 * mad if mad > 1e-12 else np.nanstd(values)
        if not np.isfinite(scale) or scale <= 1e-12:
            unusual = np.zeros(len(df), dtype=float)
        else:
            unusual = np.abs((values - median) / scale)
        percentile = pd.Series(unusual).rank(method="average", pct=True).to_numpy() * 100.0
        df[f"review_component_{column}_pctile"] = percentile
        weighted += weight * percentile
    df["review_priority_score"] = weighted
    df["review_priority_percentile"] = df["review_priority_score"].rank(method="average", pct=True) * 100.0
    df["top_5pct_review_flag"] = df["review_priority_percentile"] >= 95.0
    return df
