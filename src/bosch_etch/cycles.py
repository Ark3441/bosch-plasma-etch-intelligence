"""Cycle segmentation and cycle-stability features for the BOSCH process trace.

The experiment description states that one BOSCH cycle is approximately
6 seconds (4.5 s + 1.5 s) and that 100 cycles are requested.  The logger does
not always contain a clean transition at both trace boundaries, so this module
does not equate a missing first/last edge with a missing physical cycle.
Instead it estimates a regular grid from the long RF-active window and aligns
the grid phase to the recurring Gas4 rising edge.  All boundary diagnostics are
exported so an engineer can review the assumption.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR
from .process import decode_process_group, process_inventory


RF_COLUMN = "Stat3_Etch_MV_SourceRFLoadPower"
PRESSURE_COLUMN = "Stat3_Etch_MV_Pressure"
PHASE_ANCHOR_COLUMN = "Stat3_Etch_MV_Gas4Flow"

KEY_CYCLE_SIGNALS = [
    "Stat3_Etch_MV_Gas4Flow",
    "Stat3_Etch_MV_Gas5Flow",
    "Stat3_Etch_MV_Pressure",
    "Stat3_Etch_MV_SourceRFLoadPower",
    "Stat3_Etch_MV_SourceRFReflectedPower",
    "Stat3_Etch_MV_PlatenRFLoadPower",
    "Stat3_Etch_MV_PlatenDcBias",
    "Stat3_Etch_MV_EpdIntensity",
]

# The source documentation specifies 100 × (SF6 4.5 s + C4F8 1.5 s).
# The cycle grid is aligned to the recurring Gas4 rising edge; the observed
# 1.5 s / 4.5 s timing then maps the first window to passivation and the second
# to etch.  This labels time windows, not the unpublished identity of Gas4/5.
PHASE_WINDOWS: tuple[dict[str, float | int | str], ...] = (
    {
        "phase_key": "passivation",
        "phase_label": "Passivation (C4F8, 0–1.5 s)",
        "phase_label_ko": "Passivation (C₄F₈, 0–1.5초)",
        "phase_order": 0,
        "phase_start_fraction_s": 0.0,
        "phase_end_fraction_s": 1.5,
    },
    {
        "phase_key": "etch",
        "phase_label": "Etch (SF6, 1.5–6 s)",
        "phase_label_ko": "Etch (SF₆, 1.5–6초)",
        "phase_order": 1,
        "phase_start_fraction_s": 1.5,
        "phase_end_fraction_s": 6.0,
    },
)

PHASE_MAPPING_BASIS = (
    "documented 6 s recipe duration mapped after Gas4-rising cycle alignment; "
    "gas-channel identity itself is not asserted"
)


@dataclass(frozen=True)
class CycleGrid:
    start_s: float
    period_s: float
    expected_cycles: int
    active_start_s: float
    active_end_s: float
    phase_anchor_edges_s: np.ndarray
    pressure_peaks_s: np.ndarray

    @property
    def end_s(self) -> float:
        return self.start_s + self.expected_cycles * self.period_s


def _short_name(feature: str) -> str:
    return feature.replace("Stat3_Etch_MV_", "")


def _fill_short_false_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Close only false gaps that are bounded by true samples."""
    result = np.asarray(mask, dtype=bool).copy()
    false_indices = np.flatnonzero(~result)
    if false_indices.size == 0:
        return result
    splits = np.split(false_indices, np.flatnonzero(np.diff(false_indices) > 1) + 1)
    for run in splits:
        if (
            run.size <= max_gap
            and run[0] > 0
            and run[-1] < len(result) - 1
            and result[run[0] - 1]
            and result[run[-1] + 1]
        ):
            result[run] = True
    return result


def _longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        raise ValueError("No RF-active samples were detected")
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    run = max(runs, key=len)
    return int(run[0]), int(run[-1])


def _rising_edges(time_s: np.ndarray, values: np.ndarray, min_gap_s: float) -> np.ndarray:
    low, high = np.nanpercentile(values, [10, 90])
    if not np.isfinite(high - low) or high - low <= 1e-12:
        return np.array([], dtype=float)
    threshold = low + 0.5 * (high - low)
    state = values >= threshold
    candidates = time_s[np.flatnonzero(state & ~np.r_[False, state[:-1]])]
    accepted: list[float] = []
    for value in candidates:
        if not accepted or value - accepted[-1] >= min_gap_s:
            accepted.append(float(value))
    return np.asarray(accepted, dtype=float)


def _pressure_peaks(time_s: np.ndarray, values: np.ndarray, nominal_period_s: float) -> np.ndarray:
    from scipy.signal import find_peaks

    dt = float(np.median(np.diff(time_s)))
    p05, p95 = np.nanpercentile(values, [5, 95])
    prominence = max(float(0.06 * (p95 - p05)), 1e-9)
    distance = max(1, int(round(0.70 * nominal_period_s / dt)))
    peak_indices, _ = find_peaks(values, distance=distance, prominence=prominence)
    return time_s[peak_indices].astype(float)


def _circular_phase_offset(events_s: np.ndarray, reference_s: float, period_s: float) -> float:
    if events_s.size == 0:
        return 0.0
    phase = np.mod(events_s - reference_s, period_s) / period_s
    vector = np.mean(np.exp(2j * np.pi * phase))
    if abs(vector) < 1e-8:
        return 0.0
    offset = float(np.angle(vector) * period_s / (2 * np.pi))
    return offset


def estimate_cycle_grid(
    trace: pd.DataFrame,
    expected_cycles: int = 100,
    documented_period_s: float = 6.0,
) -> CycleGrid:
    """Estimate a reviewable 100-cycle grid from one decoded process trace."""
    required = {"time_s", RF_COLUMN, PRESSURE_COLUMN, PHASE_ANCHOR_COLUMN}
    missing = required.difference(trace.columns)
    if missing:
        raise ValueError(f"Cycle segmentation requires columns: {sorted(missing)}")

    time_s = trace["time_s"].to_numpy(dtype=float)
    dt = float(np.median(np.diff(time_s)))
    rf = trace[RF_COLUMN].to_numpy(dtype=float)
    # The active section can occupy more than 90% of a trimmed trace, so the
    # lower reference must come from the extreme tail rather than p10.
    rf_low, rf_high = np.nanpercentile(rf, [2, 98])
    threshold = rf_low + 0.45 * (rf_high - rf_low)
    active = rf >= threshold
    active = _fill_short_false_gaps(active, max_gap=max(1, int(round(1.0 / dt))))
    active_start_index, active_end_index = _longest_true_run(active)
    active_start_s = float(time_s[active_start_index])
    active_end_s = float(time_s[active_end_index])

    pressure_peaks = _pressure_peaks(
        time_s,
        trace[PRESSURE_COLUMN].to_numpy(dtype=float),
        documented_period_s,
    )
    phase_edges = _rising_edges(
        time_s,
        trace[PHASE_ANCHOR_COLUMN].to_numpy(dtype=float),
        min_gap_s=0.65 * documented_period_s,
    )

    expanded_start = active_start_s - documented_period_s
    expanded_end = active_end_s + documented_period_s
    phase_edges = phase_edges[(phase_edges >= expanded_start) & (phase_edges <= expanded_end)]
    pressure_peaks = pressure_peaks[
        (pressure_peaks >= expanded_start) & (pressure_peaks <= expanded_end)
    ]

    interval_sources: list[np.ndarray] = []
    if phase_edges.size >= 5:
        interval_sources.append(np.diff(phase_edges))
    if pressure_peaks.size >= 5:
        interval_sources.append(np.diff(pressure_peaks))
    plausible = np.concatenate(interval_sources) if interval_sources else np.array([])
    plausible = plausible[(plausible >= 0.80 * documented_period_s) & (plausible <= 1.20 * documented_period_s)]
    observed_period = float(np.median(plausible)) if plausible.size else documented_period_s
    period_s = observed_period if 5.4 <= observed_period <= 6.6 else documented_period_s

    # Centre the documented number of periods on the observed RF window, then
    # align the boundary phase to the recurring Gas4 rising edge.
    centered_start = 0.5 * (active_start_s + active_end_s - expected_cycles * period_s)
    phase_offset = _circular_phase_offset(phase_edges, centered_start, period_s)
    aligned_start = centered_start + phase_offset
    aligned_start += round((centered_start - aligned_start) / period_s) * period_s

    return CycleGrid(
        start_s=float(aligned_start),
        period_s=float(period_s),
        expected_cycles=int(expected_cycles),
        active_start_s=active_start_s,
        active_end_s=active_end_s,
        phase_anchor_edges_s=phase_edges,
        pressure_peaks_s=pressure_peaks,
    )


def _cycle_aggregate(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    values = values[valid]
    if values.size == 0:
        return {
            "cycle_mean": np.nan,
            "cycle_to_cycle_std": np.nan,
            "first10_mean": np.nan,
            "last10_mean": np.nan,
            "last10_minus_first10": np.nan,
            "linear_drift_per_cycle": np.nan,
        }
    count = min(10, values.size)
    x = np.arange(values.size, dtype=float)
    slope = float(np.polyfit(x, values, 1)[0]) if values.size >= 2 else np.nan
    first = float(np.mean(values[:count]))
    last = float(np.mean(values[-count:]))
    return {
        "cycle_mean": float(np.mean(values)),
        "cycle_to_cycle_std": float(np.std(values, ddof=0)),
        "first10_mean": first,
        "last10_mean": last,
        "last10_minus_first10": last - first,
        "linear_drift_per_cycle": slope,
    }


def summarize_trace_phases(
    trace: pd.DataFrame,
    wafer_id: str,
    group_name: str,
    expected_cycles: int = 100,
) -> pd.DataFrame:
    """Summarise every logged parameter separately in passivation and etch.

    One row represents one wafer × sensor × phase.  Phase means are first
    calculated within each eligible cycle and then aggregated across cycles so
    a trace with a few extra samples cannot silently receive more weight.
    """
    grid = estimate_cycle_grid(trace, expected_cycles=expected_cycles)
    time_s = trace["time_s"].to_numpy(dtype=float)
    raw_features = [column for column in trace.columns if column != "time_s"]
    phase_cycle_means: dict[tuple[str, str], list[float]] = {
        (feature, str(phase["phase_key"])): []
        for feature in raw_features
        for phase in PHASE_WINDOWS
    }
    phase_cycle_stds: dict[tuple[str, str], list[float]] = {
        key: [] for key in phase_cycle_means
    }

    for cycle_index in range(expected_cycles):
        start_s = grid.start_s + cycle_index * grid.period_s
        end_s = start_s + grid.period_s
        cycle_mask = (time_s >= start_s) & (time_s < end_s)
        sample_count = int(cycle_mask.sum())
        rf_overlap_s = max(
            0.0,
            min(end_s, grid.active_end_s) - max(start_s, grid.active_start_s),
        )
        include_for_features = bool(
            sample_count > 0 and rf_overlap_s / grid.period_s >= 0.75
        )
        if not include_for_features:
            continue

        relative_time = time_s - start_s
        for phase in PHASE_WINDOWS:
            phase_start = float(phase["phase_start_fraction_s"])
            phase_end = min(float(phase["phase_end_fraction_s"]), grid.period_s)
            phase_mask = cycle_mask & (relative_time >= phase_start) & (relative_time < phase_end)
            if not phase_mask.any():
                continue
            for feature in raw_features:
                values = trace.loc[phase_mask, feature].to_numpy(dtype=float)
                key = (feature, str(phase["phase_key"]))
                phase_cycle_means[key].append(float(np.mean(values)))
                phase_cycle_stds[key].append(float(np.std(values, ddof=0)))

    rows: list[dict[str, float | int | str]] = []
    for feature in raw_features:
        sensor = _short_name(feature)
        for phase in PHASE_WINDOWS:
            phase_key = str(phase["phase_key"])
            means = np.asarray(phase_cycle_means[(feature, phase_key)], dtype=float)
            stds = np.asarray(phase_cycle_stds[(feature, phase_key)], dtype=float)
            aggregate = _cycle_aggregate(means)
            rows.append(
                {
                    "wafer_id": wafer_id,
                    "group_name": group_name,
                    "raw_feature": feature,
                    "process_sensor": sensor,
                    "phase_key": phase_key,
                    "phase_label": str(phase["phase_label"]),
                    "phase_label_ko": str(phase["phase_label_ko"]),
                    "phase_order": int(phase["phase_order"]),
                    "phase_start_s": float(phase["phase_start_fraction_s"]),
                    "phase_end_s": min(float(phase["phase_end_fraction_s"]), grid.period_s),
                    "phase_duration_s": min(float(phase["phase_end_fraction_s"]), grid.period_s)
                    - float(phase["phase_start_fraction_s"]),
                    "phase_mapping_basis": PHASE_MAPPING_BASIS,
                    "cycles_included": int(means.size),
                    "phase_mean": aggregate["cycle_mean"],
                    "cycle_to_cycle_std": aggregate["cycle_to_cycle_std"],
                    "first10_mean": aggregate["first10_mean"],
                    "last10_mean": aggregate["last10_mean"],
                    "last10_minus_first10": aggregate["last10_minus_first10"],
                    "linear_drift_per_cycle": aggregate["linear_drift_per_cycle"],
                    "mean_within_cycle_std": float(np.nanmean(stds)) if stds.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


def summarize_trace_cycles(
    trace: pd.DataFrame,
    wafer_id: str,
    group_name: str,
    expected_cycles: int = 100,
) -> tuple[pd.DataFrame, dict[str, float | int | str | bool], dict[str, float | int | str]]:
    """Return dashboard cycle rows, segmentation QA, and one wide feature row."""
    grid = estimate_cycle_grid(trace, expected_cycles=expected_cycles)
    time_s = trace["time_s"].to_numpy(dtype=float)
    raw_features = [column for column in trace.columns if column != "time_s"]
    per_feature_cycle_means: dict[str, list[float]] = {feature: [] for feature in raw_features}
    per_feature_cycle_stds: dict[str, list[float]] = {feature: [] for feature in raw_features}
    dashboard_rows: list[dict[str, float | int | str]] = []
    cycles_with_samples = 0
    cycles_included_for_features = 0

    for cycle_index in range(expected_cycles):
        start_s = grid.start_s + cycle_index * grid.period_s
        end_s = start_s + grid.period_s
        mask = (time_s >= start_s) & (time_s < end_s)
        sample_count = int(mask.sum())
        cycles_with_samples += int(sample_count > 0)
        rf_overlap_s = max(
            0.0,
            min(end_s, grid.active_end_s) - max(start_s, grid.active_start_s),
        )
        rf_active_fraction = rf_overlap_s / grid.period_s
        include_for_features = bool(sample_count > 0 and rf_active_fraction >= 0.75)
        cycles_included_for_features += int(include_for_features)
        row: dict[str, float | int | str] = {
            "wafer_id": wafer_id,
            "group_name": group_name,
            "cycle_number": cycle_index + 1,
            "cycle_start_s": start_s,
            "cycle_end_s": end_s,
            "sample_count": sample_count,
            "rf_active_fraction": rf_active_fraction,
            "cycle_analysis_included": int(include_for_features),
        }
        relative_time = time_s[mask] - start_s
        short_phase = relative_time < 1.5
        long_phase = relative_time >= 1.5
        for feature in raw_features:
            values = trace.loc[mask, feature].to_numpy(dtype=float)
            mean_value = float(np.mean(values)) if values.size else np.nan
            std_value = float(np.std(values, ddof=0)) if values.size else np.nan
            if include_for_features:
                per_feature_cycle_means[feature].append(mean_value)
                per_feature_cycle_stds[feature].append(std_value)
            if feature in KEY_CYCLE_SIGNALS:
                prefix = _short_name(feature)
                row[f"{prefix}__mean"] = mean_value
                row[f"{prefix}__std"] = std_value
                row[f"{prefix}__phase_0_1p5s_mean"] = (
                    float(np.mean(values[short_phase])) if short_phase.any() else np.nan
                )
                row[f"{prefix}__phase_1p5_6s_mean"] = (
                    float(np.mean(values[long_phase])) if long_phase.any() else np.nan
                )
        dashboard_rows.append(row)

    cycle_table = pd.DataFrame(dashboard_rows)

    phase_edge_count = int(
        ((grid.phase_anchor_edges_s >= grid.start_s) & (grid.phase_anchor_edges_s <= grid.end_s)).sum()
    )
    pressure_peak_count = int(
        ((grid.pressure_peaks_s >= grid.start_s) & (grid.pressure_peaks_s <= grid.end_s)).sum()
    )
    pressure_intervals = np.diff(grid.pressure_peaks_s)
    pressure_intervals = pressure_intervals[(pressure_intervals >= 4.8) & (pressure_intervals <= 7.2)]
    interval_mad = (
        float(np.median(np.abs(pressure_intervals - np.median(pressure_intervals))))
        if pressure_intervals.size
        else np.nan
    )
    quality_pass = bool(
        5.5 <= grid.period_s <= 6.5
        and cycles_with_samples >= 98
        and cycles_included_for_features >= 98
        and 95 <= phase_edge_count <= 102
        and 95 <= pressure_peak_count <= 105
    )
    qa: dict[str, float | int | str | bool] = {
        "wafer_id": wafer_id,
        "group_name": group_name,
        "expected_cycle_count": expected_cycles,
        "cycles_with_samples": cycles_with_samples,
        "cycles_included_for_features": cycles_included_for_features,
        "estimated_period_s": grid.period_s,
        "grid_start_s": grid.start_s,
        "grid_end_s": grid.end_s,
        "rf_active_start_s": grid.active_start_s,
        "rf_active_end_s": grid.active_end_s,
        "rf_active_duration_s": grid.active_end_s - grid.active_start_s,
        "gas4_rising_edges_in_grid": phase_edge_count,
        "pressure_peaks_in_grid": pressure_peak_count,
        "pressure_interval_mad_s": interval_mad,
        "cycle_detection_quality_pass": quality_pass,
        "boundary_method": "100-cycle reference grid; Gas4 phase alignment; partial RF boundary cycles excluded from features",
    }

    features: dict[str, float | int | str] = {
        "wafer_id": wafer_id,
        "group_name": group_name,
        "cycle_period_s": grid.period_s,
        "cycles_with_samples": cycles_with_samples,
        "cycles_included_for_features": cycles_included_for_features,
        "cycle_detection_quality_pass": int(quality_pass),
    }
    for feature in raw_features:
        prefix = _short_name(feature)
        for name, value in _cycle_aggregate(np.asarray(per_feature_cycle_means[feature])).items():
            features[f"{prefix}__{name}"] = value
        features[f"{prefix}__mean_within_cycle_std"] = float(
            np.nanmean(per_feature_cycle_stds[feature])
        )
    return cycle_table, qa, features


def run_cycle_pipeline(
    output_dir: Path = PROCESSED_DIR,
    group_names: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Decode all requested groups and persist cycle-level analysis tables."""
    inventory = process_inventory()
    if group_names is not None:
        selected = set(group_names)
        inventory = inventory.loc[inventory["group_name"].isin(selected)].copy()
    cycle_tables: list[pd.DataFrame] = []
    qa_rows: list[dict] = []
    feature_rows: list[dict] = []
    phase_tables: list[pd.DataFrame] = []
    for row in inventory.itertuples(index=False):
        trace = decode_process_group(row.group_name)
        cycle_table, qa, features = summarize_trace_cycles(
            trace=trace,
            wafer_id=row.wafer_id,
            group_name=row.group_name,
        )
        cycle_tables.append(cycle_table)
        qa_rows.append(qa)
        feature_rows.append(features)
        phase_tables.append(summarize_trace_phases(trace, row.wafer_id, row.group_name))
        print(
            f"[cycle] {row.wafer_id}: period={qa['estimated_period_s']:.3f}s, "
            f"edges={qa['gas4_rising_edges_in_grid']}, peaks={qa['pressure_peaks_in_grid']}, "
            f"pass={qa['cycle_detection_quality_pass']}"
        )

    cycles = pd.concat(cycle_tables, ignore_index=True)
    qa_table = pd.DataFrame(qa_rows).sort_values("wafer_id").reset_index(drop=True)
    features = pd.DataFrame(feature_rows).sort_values("wafer_id").reset_index(drop=True)
    phase_profiles = pd.concat(phase_tables, ignore_index=True).sort_values(
        ["wafer_id", "process_sensor", "phase_order"]
    ).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cycles.to_csv(output_dir / "process_cycle_key_signals.csv.gz", index=False, compression="gzip")
    qa_table.to_csv(output_dir / "process_cycle_qa.csv", index=False)
    features.to_csv(output_dir / "process_cycle_features.csv.gz", index=False, compression="gzip")
    phase_profiles.to_csv(output_dir / "process_phase_profiles.csv.gz", index=False, compression="gzip")
    return cycles, qa_table, features
