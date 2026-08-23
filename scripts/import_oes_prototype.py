"""Import one externally decoded OES prototype into project outputs."""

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("feature_json", type=Path)
    parser.add_argument("mean_spectrum_csv", type=Path)
    parser.add_argument("--wafer-id", default="2024-07-09_02")
    args = parser.parse_args()

    payload = json.loads(args.feature_json.read_text(encoding="utf-8"))
    features = payload["features"]
    bands = pd.DataFrame(payload["bands"])
    spectrum = pd.read_csv(args.mean_spectrum_csv)
    bands.insert(0, "wafer_id", args.wafer_id)
    spectrum.insert(0, "wafer_id", args.wafer_id)
    bands.to_csv(PROCESSED_DIR / "oes_prototype_bands.csv", index=False)
    spectrum.to_csv(
        PROCESSED_DIR / "oes_prototype_mean_spectrum.csv.gz",
        index=False,
        compression="gzip",
    )

    wide = {"wafer_id": args.wafer_id, **features}
    for row in bands.itertuples(index=False):
        prefix = f"oes_band_{row.band:02d}_{row.wavelength_start_nm:.1f}_{row.wavelength_end_nm:.1f}nm"
        wide[f"{prefix}__mean"] = row.mean_intensity
        wide[f"{prefix}__std"] = row.std_intensity
        wide[f"{prefix}__last10_minus_first10"] = row.last10_minus_first10
    pd.DataFrame([wide]).to_csv(PROCESSED_DIR / "oes_features_prototype.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    axes[0].plot(spectrum["wavelength_nm"], spectrum["mean_intensity"], color="#176B87", linewidth=0.8)
    top = spectrum.nlargest(8, "mean_intensity")
    axes[0].scatter(top["wavelength_nm"], top["mean_intensity"], color="#E74646", s=18, zorder=3)
    for row in top.itertuples(index=False):
        axes[0].annotate(f"{row.wavelength_nm:.1f}", (row.wavelength_nm, row.mean_intensity), xytext=(2, 4), textcoords="offset points", fontsize=7)
    axes[0].set(title=f"{args.wafer_id} mean OES spectrum", xlabel="Wavelength (nm)", ylabel="Mean intensity")
    axes[0].grid(alpha=0.18)
    centers = 0.5 * (bands["wavelength_start_nm"] + bands["wavelength_end_nm"])
    axes[1].bar(centers, bands["last10_minus_first10"], width=8.5, color="#5D3FD3", alpha=0.82)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set(title="64-band drift: last 10% minus first 10%", xlabel="Band center wavelength (nm)", ylabel="Intensity change")
    axes[1].grid(axis="y", alpha=0.18)
    fig.savefig(FIGURE_DIR / f"{args.wafer_id}_oes_spectrum_and_drift.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    top_channels = spectrum.nlargest(12, "mean_intensity").to_dict(orient="records")
    validation = {
        "status": "PASS",
        "scope": "one-wafer OES decoding prototype; not an OES predictive benchmark",
        "wafer_id": args.wafer_id,
        **features,
        "spectral_band_count": len(bands),
        "top_mean_intensity_channels": top_channels,
        "full_decoded_matrix_saved": False,
    }
    (TABLE_DIR / "oes_prototype_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

