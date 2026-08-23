"""Run and validate the compact measurement + process phase of the project."""

from __future__ import annotations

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
from bosch_etch.data import (
    data_quality_summary,
    load_lot_status,
    load_measurements_89,
    load_measurements_9,
    prepare_measurements_89,
    prepare_measurements_9,
)
from bosch_etch.kpi import add_review_priority_score, compute_all_wafer_kpis
from bosch_etch.plotting import plot_radial_profile, plot_wafer_map
from bosch_etch.process import process_feature_availability, process_inventory, summarize_all_process_groups


SELECTED_WAFER = "2024-07-09_02"


def main() -> None:
    raw89 = load_measurements_89()
    raw9 = load_measurements_9()
    measurements = prepare_measurements_89(raw89)
    measurements9 = prepare_measurements_9(raw9)
    lot_status = load_lot_status()

    assert raw89.shape == (7832, 11)
    assert raw89["experiment_key"].nunique() == 88
    assert set(raw89.groupby("experiment_key").size()) == {89}
    assert raw9.shape == (684, 11)
    assert raw9["experiment_key"].nunique(dropna=True) == 75
    assert int(raw9["experiment_key"].isna().sum()) == 9
    assert int(measurements["postox_original_missing"].sum()) == 157

    quality = data_quality_summary(raw89, raw9)
    kpis = compute_all_wafer_kpis(measurements)
    kpis = kpis.merge(lot_status, on="lot_number", how="left", validate="many_to_one")
    kpis = add_review_priority_score(kpis)

    selected = kpis.loc[kpis["wafer_id"] == SELECTED_WAFER].iloc[0]
    expected = {
        "mean_si_etch_um": 43.90555393258427,
        "mean_oxide_etch_um": 0.6032920311348315,
        "selectivity_ratio_of_means": 72.77661839821597,
        "center_minus_edge_si_um": -4.621143181818184,
        "left_minus_right_si_um": 0.46992051282052927,
        "top_minus_bottom_si_um": -1.2312615384615313,
    }
    for column, value in expected.items():
        assert abs(float(selected[column]) - value) < 1e-9, (column, selected[column], value)

    inventory = process_inventory()
    assert inventory.shape[0] == 96
    assert inventory["n_features"].value_counts().to_dict() == {31: 86, 44: 10}
    assert inventory["median_sampling_interval_s"].between(0.19, 0.22).all()
    feature_availability = process_feature_availability()
    assert int(feature_availability["available_in_all_groups"].sum()) == 31

    process_features = summarize_all_process_groups()
    modeling_table = kpis.merge(process_features, on="wafer_id", how="left", validate="one_to_one")
    assert modeling_table["group_name"].notna().all()

    measurements.to_csv(PROCESSED_DIR / "measurement_89_clean.csv.gz", index=False, compression="gzip")
    measurements9.to_csv(PROCESSED_DIR / "measurement_9_clean.csv.gz", index=False, compression="gzip")
    lot_status.to_csv(PROCESSED_DIR / "lot_status_clean.csv", index=False)
    kpis.to_csv(PROCESSED_DIR / "wafer_kpis.csv", index=False)
    inventory.to_csv(PROCESSED_DIR / "process_inventory.csv", index=False)
    feature_availability.to_csv(PROCESSED_DIR / "process_feature_availability.csv", index=False)
    process_features.to_csv(PROCESSED_DIR / "process_features_phase1.csv.gz", index=False, compression="gzip")
    modeling_table.to_csv(PROCESSED_DIR / "modeling_table_phase1.csv.gz", index=False, compression="gzip")
    quality.to_csv(TABLE_DIR / "data_quality_summary.csv", index=False)

    wafer = measurements.loc[measurements["wafer_id"] == SELECTED_WAFER]
    plot_wafer_map(
        wafer,
        "si_etch",
        f"{SELECTED_WAFER} - Si etch depth",
        "Si etch (um)",
        cmap="turbo",
        output_path=FIGURE_DIR / f"{SELECTED_WAFER}_si_etch_map.png",
    )
    plt.close()
    plot_wafer_map(
        wafer,
        "oxide_etch",
        f"{SELECTED_WAFER} - SiO2 etch",
        "SiO2 etch (um)",
        cmap="viridis",
        output_path=FIGURE_DIR / f"{SELECTED_WAFER}_oxide_etch_map.png",
    )
    plt.close()
    plot_radial_profile(wafer, FIGURE_DIR / f"{SELECTED_WAFER}_radial_profile.png")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, column, title in zip(
        axes.flat,
        [
            "mean_si_etch_um",
            "cv_si_nonuniformity_pct",
            "center_minus_edge_si_um",
            "selectivity_ratio_of_means",
        ],
        ["Mean Si etch", "Si CV non-uniformity", "Center - Edge", "Selectivity"],
    ):
        ax.hist(kpis[column], bins=12, color="#176B87", edgecolor="white")
        ax.axvline(selected[column], color="#E74646", linewidth=2, label=SELECTED_WAFER)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig(FIGURE_DIR / "wafer_kpi_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    validation = {
        "status": "PASS",
        "selected_wafer": SELECTED_WAFER,
        "measurement_89_rows": len(raw89),
        "measurement_89_wafers": int(raw89["experiment_key"].nunique()),
        "measurement_9_rows": len(raw9),
        "measurement_9_identified_wafers": int(raw9["experiment_key"].nunique(dropna=True)),
        "measurement_9_orphan_rows": int(raw9["experiment_key"].isna().sum()),
        "original_postoxide_missing_points": int(measurements["postox_original_missing"].sum()),
        "process_groups": len(inventory),
        "process_schema_counts": {
            str(key): int(value) for key, value in inventory["n_features"].value_counts().sort_index().items()
        },
        "process_common_features": int(feature_availability["available_in_all_groups"].sum()),
        "modeling_rows": len(modeling_table),
        "selected_metrics": {key: float(selected[key]) for key in expected},
    }
    (TABLE_DIR / "phase1_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(validation, ensure_ascii=False, indent=2))
    print("\nTop review-priority wafers (review flag, not automatic fail):")
    print(
        kpis.nlargest(6, "review_priority_score")
        [["wafer_id", "review_priority_score", "review_priority_percentile", "top_5pct_review_flag"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
