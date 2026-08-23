"""Final integrity checks for the complete project deliverable."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
MODEL_DIR = PROJECT_ROOT / "models"

CORE_MD5 = {
    "Readme.pdf": "f9a9bd323bd9e227a486249a631e8468",
    "Wafer_layout.pdf": "9bb916f316fadb02caad704f7cb2f09d",
    "Lot_status.xlsx": "339beca13f321dc3af244bf2d2ce284c",
    "Si_Oxide_etch_89_points.csv": "446e75b040eea37b634eeb8f763a62fc",
    "Si_Oxide_etch_9_points.csv": "78515caf25e29e558e1859b92f8a4827",
    "Dictionary_process.nc": "0dde5a3a913eb1fa8512ef2f8748fb34",
    "Process_data.nc": "4567d24ec2125102a2e5129203ba31fa",
    "Dictionary_OES.nc": "e7979670371604ff6f46d75dc3221cb0",
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    raw_checks = {name: md5sum(RAW_DIR / name) == expected for name, expected in CORE_MD5.items()}
    optional_oes = RAW_DIR / "Day_2024_07_09.nc"
    optional_oes_md5_pass = optional_oes.exists() and md5sum(optional_oes) == "1632b5b67f52cc8e8a53191777a330b7"

    notebook_rows = []
    for path in sorted((PROJECT_ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        errors = [
            output
            for cell in notebook["cells"]
            for output in cell.get("outputs", [])
            if output.get("output_type") == "error"
        ]
        notebook_rows.append(
            {
                "notebook": path.name,
                "execution_status": notebook.get("metadata", {}).get("execution", {}).get("status"),
                "error_outputs": len(errors),
            }
        )
    notebooks = pd.DataFrame(notebook_rows)

    kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
    cycle_qa = pd.read_csv(PROCESSED_DIR / "process_cycle_qa.csv")
    modeling = pd.read_csv(PROCESSED_DIR / "modeling_table.csv.gz")
    comparison = pd.read_csv(TABLE_DIR / "model_feature_set_comparison.csv")
    oes = json.loads((TABLE_DIR / "oes_prototype_validation.json").read_text(encoding="utf-8"))
    selected = kpis.loc[kpis["wafer_id"] == "2024-07-09_02"].iloc[0]
    expected_metrics = {
        "mean_si_etch_um": 43.90555393258427,
        "mean_oxide_etch_um": 0.6032920311348315,
        "selectivity_ratio_of_means": 72.77661839821597,
        "center_minus_edge_si_um": -4.621143181818184,
        "left_minus_right_si_um": 0.46992051282052927,
        "top_minus_bottom_si_um": -1.2312615384615313,
    }
    metric_checks = {
        key: abs(float(selected[key]) - expected) < 1e-9
        for key, expected in expected_metrics.items()
    }

    checks = {
        "core_raw_md5_all_pass": all(raw_checks.values()),
        "optional_2024_07_09_oes_md5_pass": optional_oes_md5_pass,
        "notebook_count_is_13": len(notebooks) == 13,
        "all_notebooks_execution_pass": bool((notebooks["execution_status"] == "PASS").all()),
        "no_notebook_error_outputs": int(notebooks["error_outputs"].sum()) == 0,
        "wafer_kpi_rows_is_88": len(kpis) == 88,
        "modeling_rows_is_88": len(modeling) == 88,
        "cycle_groups_is_96": len(cycle_qa) == 96,
        "all_cycle_quality_pass": bool(cycle_qa["cycle_detection_quality_pass"].all()),
        "cycle_period_all_6s": bool(cycle_qa["estimated_period_s"].eq(6.0).all()),
        "four_model_targets_compared": len(comparison) == 4,
        "oes_prototype_pass": oes.get("status") == "PASS",
        "oes_prototype_shape_verified": oes.get("oes_time_samples") == 15064 and oes.get("oes_spectral_channels") == 3648,
        "selected_metrics_all_match": all(metric_checks.values()),
        "streamlit_app_present": (PROJECT_ROOT / "app.py").exists(),
        "tagged_model_files_is_8": len(list(MODEL_DIR.glob("*.joblib"))) == 8,
    }
    validation = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "raw_md5": raw_checks,
        "selected_metric_checks": metric_checks,
        "notebooks": notebook_rows,
        "cycle_edge_distribution": {
            "gas4": {str(key): int(value) for key, value in cycle_qa["gas4_rising_edges_in_grid"].value_counts().sort_index().items()},
            "pressure": {str(key): int(value) for key, value in cycle_qa["pressure_peaks_in_grid"].value_counts().sort_index().items()},
        },
    }
    (TABLE_DIR / "full_project_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    if validation["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

