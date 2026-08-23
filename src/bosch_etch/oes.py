"""Memory-bounded OES decoding and spectral feature extraction.

Daily OES files are roughly 0.45--0.80 GiB each.  The encoded matrix is read
in row chunks; the full time-by-3648-channel decoded matrix is never held in
memory.  Mean spectra and 64 wavelength-band summaries are small enough to
keep for downstream EDA and leakage-controlled modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import MODEL_DIR, PROCESSED_DIR, RAW_DIR, TABLE_DIR


DAY_PATTERN = re.compile(r"Day_(\d{4})_(\d{2})_(\d{2})\.nc")
GROUP_PATTERN = re.compile(r"Wafer_(\d{2})")


@dataclass(frozen=True)
class OESConfig:
    spectral_bins: int = 64
    chunk_rows: int = 256


def _netcdf_dataset():
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required for OES decoding. Install requirements.txt first."
        ) from exc
    return Dataset


def oes_manifest(
    metadata_path: Path = RAW_DIR / "zenodo_record_17122442.json",
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    rows = []
    for item in metadata["files"]:
        match = DAY_PATTERN.fullmatch(item["key"])
        if not match:
            continue
        local_path = raw_dir / item["key"]
        rows.append(
            {
                "file": item["key"],
                "date": "-".join(match.groups()),
                "size_bytes": int(item["size"]),
                "size_mib": float(item["size"] / 1024**2),
                "md5": str(item["checksum"]).replace("md5:", ""),
                "download_url": item["links"]["self"],
                "local_file_present": local_path.exists(),
                "local_size_matches": bool(
                    local_path.exists() and local_path.stat().st_size == int(item["size"])
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def oes_wafer_id(day_path: Path, group_name: str) -> str:
    day_match = DAY_PATTERN.fullmatch(day_path.name)
    group_match = GROUP_PATTERN.fullmatch(group_name)
    if not day_match or not group_match:
        raise ValueError(f"Unexpected OES path/group: {day_path.name}, {group_name}")
    return f"{'-'.join(day_match.groups())}_{group_match.group(1)}"


def _band_indices(channel_count: int, bins: int) -> list[np.ndarray]:
    if bins < 1 or bins > channel_count:
        raise ValueError(f"spectral_bins must be between 1 and {channel_count}")
    return [part for part in np.array_split(np.arange(channel_count), bins) if len(part)]


def summarize_decoded_oes_array(
    decoded: np.ndarray,
    wavelengths: np.ndarray,
    times_s: np.ndarray,
    spectral_bins: int = 64,
) -> tuple[dict[str, float | int], np.ndarray]:
    """Reference in-memory implementation used for tests and small arrays."""
    decoded = np.asarray(decoded, dtype=float)
    wavelengths = np.asarray(wavelengths, dtype=float)
    times_s = np.asarray(times_s, dtype=float)
    if decoded.ndim != 2 or decoded.shape[1] != len(wavelengths):
        raise ValueError("decoded must be time x wavelength")
    bands = _band_indices(decoded.shape[1], spectral_bins)
    result: dict[str, float | int] = {
        "oes_time_samples": int(decoded.shape[0]),
        "oes_spectral_channels": int(decoded.shape[1]),
        "oes_wavelength_min_nm": float(wavelengths.min()),
        "oes_wavelength_max_nm": float(wavelengths.max()),
    }
    total = decoded.mean(axis=1)
    result["oes_total_intensity_mean"] = float(total.mean())
    result["oes_total_intensity_std"] = float(total.std(ddof=0))
    result["oes_total_intensity_linear_slope_per_s"] = (
        float(np.polyfit(times_s - times_s[0], total, 1)[0]) if len(times_s) >= 2 else np.nan
    )
    cut = max(1, len(times_s) // 10)
    for index, channels in enumerate(bands):
        values = decoded[:, channels].mean(axis=1)
        label = f"oes_band_{index:02d}_{wavelengths[channels[0]]:.1f}_{wavelengths[channels[-1]]:.1f}nm"
        result[f"{label}__mean"] = float(values.mean())
        result[f"{label}__std"] = float(values.std(ddof=0))
        result[f"{label}__last10_minus_first10"] = float(values[-cut:].mean() - values[:cut].mean())
    return result, decoded.mean(axis=0)


def _extract_group_chunked(
    group,
    decoder: np.ndarray,
    config: OESConfig,
) -> tuple[dict[str, float | int], np.ndarray, np.ndarray]:
    encoded_variable = group["data"]
    n_rows, n_channels = encoded_variable.shape
    wavelengths = np.asarray(group["wavelengths"][:], dtype=float)
    raw_times = np.asarray(group["times"][:], dtype=float)
    relative_times = raw_times - raw_times[0]
    bands = _band_indices(n_channels, config.spectral_bins)
    band_sum = np.zeros(len(bands), dtype=float)
    band_sumsq = np.zeros(len(bands), dtype=float)
    first_sum = np.zeros(len(bands), dtype=float)
    first_count = 0
    last_sum = np.zeros(len(bands), dtype=float)
    last_count = 0
    spectrum_sum = np.zeros(n_channels, dtype=float)
    total_sum = total_sumsq = total_x = total_xx = total_xy = 0.0
    cut = max(1, n_rows // 10)

    for start in range(0, n_rows, config.chunk_rows):
        stop = min(start + config.chunk_rows, n_rows)
        encoded = np.asarray(encoded_variable[start:stop, :])
        decoded = np.asarray(decoder[encoded], dtype=float)
        spectrum_sum += decoded.sum(axis=0)
        band_values = np.column_stack(
            [decoded[:, channel_indices].mean(axis=1) for channel_indices in bands]
        )
        band_sum += band_values.sum(axis=0)
        band_sumsq += np.square(band_values).sum(axis=0)

        global_rows = np.arange(start, stop)
        first_mask = global_rows < cut
        last_mask = global_rows >= n_rows - cut
        if first_mask.any():
            first_sum += band_values[first_mask].sum(axis=0)
            first_count += int(first_mask.sum())
        if last_mask.any():
            last_sum += band_values[last_mask].sum(axis=0)
            last_count += int(last_mask.sum())

        total = decoded.mean(axis=1)
        x = relative_times[start:stop]
        total_sum += float(total.sum())
        total_sumsq += float(np.square(total).sum())
        total_x += float(x.sum())
        total_xx += float(np.square(x).sum())
        total_xy += float((x * total).sum())

    band_mean = band_sum / n_rows
    band_std = np.sqrt(np.maximum(band_sumsq / n_rows - np.square(band_mean), 0.0))
    total_mean = total_sum / n_rows
    total_std = float(np.sqrt(max(total_sumsq / n_rows - total_mean**2, 0.0)))
    slope_denominator = n_rows * total_xx - total_x**2
    total_slope = (
        float((n_rows * total_xy - total_x * total_sum) / slope_denominator)
        if slope_denominator > 0
        else np.nan
    )
    time_diffs = np.diff(raw_times)
    median_dt = float(np.median(time_diffs)) if time_diffs.size else np.nan
    result: dict[str, float | int] = {
        "oes_time_samples": int(n_rows),
        "oes_spectral_channels": int(n_channels),
        "oes_wavelength_min_nm": float(wavelengths.min()),
        "oes_wavelength_max_nm": float(wavelengths.max()),
        "oes_duration_native_time_units": float(relative_times[-1]),
        "oes_median_sampling_interval_native": median_dt,
        "oes_max_sampling_gap_native": float(time_diffs.max()) if time_diffs.size else np.nan,
        "oes_large_gap_count": int((time_diffs > 1.5 * median_dt).sum()) if time_diffs.size else 0,
        "oes_total_intensity_mean": total_mean,
        "oes_total_intensity_std": total_std,
        "oes_total_intensity_linear_slope_per_native_time": total_slope,
    }
    for index, channels in enumerate(bands):
        label = f"oes_band_{index:02d}_{wavelengths[channels[0]]:.1f}_{wavelengths[channels[-1]]:.1f}nm"
        result[f"{label}__mean"] = float(band_mean[index])
        result[f"{label}__std"] = float(band_std[index])
        result[f"{label}__last10_minus_first10"] = float(
            last_sum[index] / last_count - first_sum[index] / first_count
        )
    return result, spectrum_sum / n_rows, wavelengths


def extract_oes_day(
    day_path: Path,
    dictionary_path: Path = RAW_DIR / "Dictionary_OES.nc",
    config: OESConfig = OESConfig(),
) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    Dataset = _netcdf_dataset()
    with Dataset(dictionary_path, "r") as dictionary_ds:
        decoder = np.asarray(dictionary_ds["data"][:])
    rows = []
    wafer_ids: list[str] = []
    spectra: list[np.ndarray] = []
    wavelength_reference: np.ndarray | None = None
    with Dataset(day_path, "r") as dataset:
        for group_name, group in sorted(dataset.groups.items()):
            wafer_id = oes_wafer_id(day_path, group_name)
            summary, mean_spectrum, wavelengths = _extract_group_chunked(group, decoder, config)
            if wavelength_reference is None:
                wavelength_reference = wavelengths
            elif not np.allclose(wavelength_reference, wavelengths, rtol=0, atol=1e-9):
                raise ValueError(f"Wavelength grid changed in {day_path.name}/{group_name}")
            rows.append({"wafer_id": wafer_id, "oes_source_file": day_path.name, **summary})
            wafer_ids.append(wafer_id)
            spectra.append(mean_spectrum)
            print(f"[OES] {wafer_id}: {summary['oes_time_samples']:,} x {summary['oes_spectral_channels']:,}")
    if wavelength_reference is None:
        raise ValueError(f"No wafer groups found in {day_path}")
    return pd.DataFrame(rows), wafer_ids, np.vstack(spectra), wavelength_reference


def fit_oes_eda_pca(
    wafer_ids: list[str],
    mean_spectra: np.ndarray,
    max_components: int = 12,
) -> tuple[pd.DataFrame, dict]:
    """Fit an EDA-only PCA; predictive PCA must be fit inside each CV fold."""
    n_components = min(max_components, len(wafer_ids) - 1, mean_spectra.shape[1])
    if n_components < 1:
        return pd.DataFrame({"wafer_id": wafer_ids}), {}
    scaler = StandardScaler(with_std=False)
    centered = scaler.fit_transform(mean_spectra)
    pca = PCA(n_components=n_components, random_state=42)
    scores = pca.fit_transform(centered)
    columns = [f"oes_eda_pc{index + 1:02d}" for index in range(n_components)]
    table = pd.DataFrame(scores, columns=columns)
    table.insert(0, "wafer_id", wafer_ids)
    model = {
        "scaler": scaler,
        "pca": pca,
        "note": "EDA only; refit PCA inside each training fold for predictive use",
    }
    return table, model


def run_available_oes_pipeline(
    raw_dir: Path = RAW_DIR,
    output_dir: Path = PROCESSED_DIR,
    config: OESConfig = OESConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = oes_manifest(raw_dir=raw_dir)
    manifest.to_csv(TABLE_DIR / "oes_manifest.csv", index=False)
    available = manifest.loc[manifest["local_size_matches"], "file"].tolist()
    if not available:
        validation = {
            "status": "MANIFEST_ONLY",
            "available_day_files": 0,
            "total_day_files": len(manifest),
            "total_download_size_gib": float(manifest["size_bytes"].sum() / 1024**3),
            "message": "Run download_core_data.py --oes-day YYYY-MM-DD or --all-oes, then rerun.",
        }
        (TABLE_DIR / "oes_validation.json").write_text(
            json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return pd.DataFrame(), manifest

    feature_frames: list[pd.DataFrame] = []
    all_wafer_ids: list[str] = []
    all_spectra: list[np.ndarray] = []
    wavelengths: np.ndarray | None = None
    for file_name in available:
        features, wafer_ids, spectra, day_wavelengths = extract_oes_day(
            raw_dir / file_name,
            raw_dir / "Dictionary_OES.nc",
            config,
        )
        feature_frames.append(features)
        all_wafer_ids.extend(wafer_ids)
        all_spectra.append(spectra)
        if wavelengths is None:
            wavelengths = day_wavelengths
        elif not np.allclose(wavelengths, day_wavelengths, rtol=0, atol=1e-9):
            raise ValueError(f"Wavelength grid changed in {file_name}")

    feature_table = pd.concat(feature_frames, ignore_index=True).sort_values("wafer_id")
    order = np.argsort(np.asarray(all_wafer_ids))
    ordered_ids = list(np.asarray(all_wafer_ids)[order])
    spectra_matrix = np.vstack(all_spectra)[order]
    feature_table.to_csv(output_dir / "oes_features_binned.csv.gz", index=False, compression="gzip")
    np.savez_compressed(
        output_dir / "oes_mean_spectra.npz",
        wafer_ids=np.asarray(ordered_ids),
        wavelengths=wavelengths,
        mean_spectra=spectra_matrix,
    )
    pca_table, pca_model = fit_oes_eda_pca(ordered_ids, spectra_matrix)
    pca_table.to_csv(output_dir / "oes_eda_pca_scores.csv", index=False)
    if pca_model:
        joblib.dump(pca_model, MODEL_DIR / "oes_eda_pca.joblib")
    validation = {
        "status": "PASS",
        "available_day_files": len(available),
        "wafer_groups_extracted": len(feature_table),
        "spectral_channels": int(spectra_matrix.shape[1]),
        "spectral_bins": config.spectral_bins,
        "full_decoded_matrices_materialized": False,
    }
    (TABLE_DIR / "oes_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return feature_table, manifest

