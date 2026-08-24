"""Run cycle analysis from decoded per-group CSV files.

This is a fallback bridge for environments that decode HDF5 with another
reader. The normal user path is netCDF4 + ``cycles.run_cycle_pipeline``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bosch-etch-matplotlib")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd

from bosch_etch.config import FIGURE_DIR, PROCESSED_DIR, TABLE_DIR
from bosch_etch.cycles import summarize_trace_cycles, summarize_trace_phases
from bosch_etch.process import group_to_wafer_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("decoded_dir", type=Path)
    args = parser.parse_args()
    files = sorted(args.decoded_dir.glob("Day_*.csv.gz"))
    if not files:
        raise SystemExit(f"No Day_*.csv.gz files found in {args.decoded_dir}")

    cycle_tables = []
    qa_rows = []
    feature_rows = []
    phase_tables = []
    for path in files:
        group_name = path.name.removesuffix(".csv.gz")
        wafer_id = group_to_wafer_id(group_name)
        trace = pd.read_csv(path)
        cycles, qa, features = summarize_trace_cycles(trace, wafer_id, group_name)
        cycle_tables.append(cycles)
        qa_rows.append(qa)
        feature_rows.append(features)
        phase_tables.append(summarize_trace_phases(trace, wafer_id, group_name))
        print(
            f"[cycle] {wafer_id}: included={qa['cycles_included_for_features']}, "
            f"Gas4 edges={qa['gas4_rising_edges_in_grid']}, pressure peaks={qa['pressure_peaks_in_grid']}"
        )

    cycles = pd.concat(cycle_tables, ignore_index=True)
    qa = pd.DataFrame(qa_rows).sort_values("wafer_id").reset_index(drop=True)
    features = pd.DataFrame(feature_rows).sort_values("wafer_id").reset_index(drop=True)
    phase_profiles = pd.concat(phase_tables, ignore_index=True).sort_values(
        ["wafer_id", "process_sensor", "phase_order"]
    ).reset_index(drop=True)
    cycles.to_csv(PROCESSED_DIR / "process_cycle_key_signals.csv.gz", index=False, compression="gzip")
    qa.to_csv(PROCESSED_DIR / "process_cycle_qa.csv", index=False)
    features.to_csv(PROCESSED_DIR / "process_cycle_features.csv.gz", index=False, compression="gzip")
    phase_profiles.to_csv(PROCESSED_DIR / "process_phase_profiles.csv.gz", index=False, compression="gzip")

    selected = cycles.loc[cycles["wafer_id"] == "2024-07-09_02"].copy()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    axes[0].plot(selected["cycle_number"], selected["Gas4Flow__mean"], label="Gas4 cycle mean", color="#E76F51")
    axes[0].plot(selected["cycle_number"], selected["Gas5Flow__mean"], label="Gas5 cycle mean", color="#176B87")
    axes[0].set(ylabel="Flow (native units)", title="2024-07-09_02 cycle stability")
    axes[0].legend(frameon=False)
    axes[1].plot(selected["cycle_number"], selected["Pressure__mean"], color="#5D3FD3")
    excluded = selected.loc[selected["cycle_analysis_included"].eq(0), "cycle_number"]
    for cycle_number in excluded:
        axes[0].axvspan(cycle_number - 0.5, cycle_number + 0.5, color="#D9DDE4", alpha=0.6)
        axes[1].axvspan(cycle_number - 0.5, cycle_number + 0.5, color="#D9DDE4", alpha=0.6)
    axes[1].set(xlabel="Reference cycle number", ylabel="Pressure", title="Gray = partial RF boundary cycle excluded from features")
    for axis in axes:
        axis.grid(alpha=0.18)
    fig.savefig(FIGURE_DIR / "2024-07-09_02_cycle_stability.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    validation = {
        "status": "PASS" if qa["cycle_detection_quality_pass"].all() else "REVIEW",
        "process_groups": len(qa),
        "estimated_period_s_unique": sorted(qa["estimated_period_s"].round(6).unique().tolist()),
        "gas4_edge_count_distribution": {
            str(key): int(value) for key, value in qa["gas4_rising_edges_in_grid"].value_counts().sort_index().items()
        },
        "pressure_peak_count_distribution": {
            str(key): int(value) for key, value in qa["pressure_peaks_in_grid"].value_counts().sort_index().items()
        },
        "cycles_included_distribution": {
            str(key): int(value) for key, value in qa["cycles_included_for_features"].value_counts().sort_index().items()
        },
        "quality_pass_groups": int(qa["cycle_detection_quality_pass"].sum()),
        "selected_wafer": qa.loc[qa["wafer_id"] == "2024-07-09_02"].iloc[0].to_dict(),
    }
    (TABLE_DIR / "cycle_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
