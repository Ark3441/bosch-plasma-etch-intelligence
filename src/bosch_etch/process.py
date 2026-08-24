from __future__ import annotations

from pathlib import Path
import re
from collections import Counter

import numpy as np
import pandas as pd

from .config import RAW_DIR


GROUP_PATTERN = re.compile(r"Day_(\d{4}_\d{2}_\d{2})_Wafer_(\d{2})")


def _netcdf_dataset():
    try:
        from netCDF4 import Dataset
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required. Install the project requirements before running notebook 05."
        ) from exc
    return Dataset


def group_to_wafer_id(group_name: str) -> str:
    match = GROUP_PATTERN.fullmatch(group_name)
    if not match:
        raise ValueError(f"Unexpected process group name: {group_name}")
    date = match.group(1).replace("_", "-")
    return f"{date}_{match.group(2)}"


def decode_process_group(
    group_name: str,
    process_path: Path = RAW_DIR / "Process_data.nc",
    dictionary_path: Path = RAW_DIR / "Dictionary_process.nc",
) -> pd.DataFrame:
    Dataset = _netcdf_dataset()
    with Dataset(dictionary_path, "r") as dictionary_ds:
        decoder = dictionary_ds["data"][:]
    with Dataset(process_path, "r") as process_ds:
        group = process_ds.groups[group_name]
        encoded = group["data"][:]
        decoded = decoder[encoded]
        times = np.asarray(group["times"][:], dtype=float)
        features = [str(value) for value in group["feature"][:].tolist()]
    df = pd.DataFrame(decoded, columns=features)
    df.insert(0, "time_s", times - times[0])
    return df


def process_inventory(
    process_path: Path = RAW_DIR / "Process_data.nc",
) -> pd.DataFrame:
    Dataset = _netcdf_dataset()
    rows = []
    with Dataset(process_path, "r") as process_ds:
        for group_name, group in process_ds.groups.items():
            times = np.asarray(group["times"][:], dtype=float)
            wafer_id = group_to_wafer_id(group_name)
            rows.append(
                {
                    "group_name": group_name,
                    "wafer_id": wafer_id,
                    "n_samples": len(times),
                    "duration_s": float(times[-1] - times[0]),
                    "median_sampling_interval_s": float(np.median(np.diff(times))),
                    "n_features": len(group["feature"]),
                }
            )
    return pd.DataFrame(rows).sort_values("wafer_id").reset_index(drop=True)


def process_feature_availability(
    process_path: Path = RAW_DIR / "Process_data.nc",
) -> pd.DataFrame:
    """Count in how many wafer groups each raw process feature is available."""
    Dataset = _netcdf_dataset()
    counts: Counter[str] = Counter()
    with Dataset(process_path, "r") as process_ds:
        group_count = len(process_ds.groups)
        for group in process_ds.groups.values():
            counts.update(str(value) for value in group["feature"][:].tolist())
    rows = [
        {
            "feature": feature,
            "group_count": count,
            "availability_pct": 100.0 * count / group_count,
            "available_in_all_groups": count == group_count,
        }
        for feature, count in sorted(counts.items())
    ]
    return pd.DataFrame(rows)


def estimate_process_sensor_resolutions(
    process_path: Path = RAW_DIR / "Process_data.nc",
    dictionary_path: Path = RAW_DIR / "Dictionary_process.nc",
) -> pd.DataFrame:
    """Estimate the native logger increment for each process sensor.

    The files contain dictionary-decoded floating-point values but do not ship
    a separate resolution specification.  For each wafer we therefore take
    the smallest positive step between decoded levels, then use the median of
    those per-wafer steps.  This is deliberately a *practical-change floor*,
    not a statement about calibration accuracy or measurement uncertainty.
    """
    Dataset = _netcdf_dataset()
    per_sensor_steps: dict[str, list[float]] = {}
    per_sensor_group_count: Counter[str] = Counter()

    with Dataset(dictionary_path, "r") as dictionary_ds:
        decoder = dictionary_ds["data"][:]
    with Dataset(process_path, "r") as process_ds:
        total_groups = len(process_ds.groups)
        for group in process_ds.groups.values():
            features = [str(value) for value in group["feature"][:].tolist()]
            values = decoder[group["data"][:]]
            for index, raw_feature in enumerate(features):
                per_sensor_group_count[raw_feature] += 1
                series = np.asarray(values[:, index], dtype=float)
                finite = series[np.isfinite(series)]
                if finite.size < 2:
                    continue
                # Nine decimal places remove binary representation noise while
                # retaining the smallest increments present in this dataset.
                levels = np.unique(np.round(finite, 9))
                differences = np.diff(levels)
                tolerance = max(1e-12, float(np.max(np.abs(levels))) * 1e-10)
                positive = differences[differences > tolerance]
                if positive.size:
                    per_sensor_steps.setdefault(raw_feature, []).append(float(positive.min()))

    rows: list[dict[str, float | int | str | bool]] = []
    for raw_feature in sorted(per_sensor_group_count):
        steps = np.asarray(per_sensor_steps.get(raw_feature, []), dtype=float)
        resolution = float(np.median(steps)) if steps.size else np.nan
        rows.append(
            {
                "raw_feature": raw_feature,
                "process_sensor": raw_feature.replace("Stat3_Etch_MV_", ""),
                "group_count": int(per_sensor_group_count[raw_feature]),
                "total_process_groups": int(total_groups),
                "groups_with_observed_steps": int(steps.size),
                "logger_resolution": resolution,
                "resolution_available": bool(np.isfinite(resolution) and resolution > 0),
                "resolution_method": "median of per-wafer minimum positive decoded increments",
                "resolution_interpretation": "practical-change floor; not calibration uncertainty",
            }
        )
    return pd.DataFrame(rows)


def summarize_all_process_groups(
    process_path: Path = RAW_DIR / "Process_data.nc",
    dictionary_path: Path = RAW_DIR / "Dictionary_process.nc",
) -> pd.DataFrame:
    Dataset = _netcdf_dataset()
    with Dataset(dictionary_path, "r") as dictionary_ds:
        decoder = dictionary_ds["data"][:]

    rows: list[dict[str, float | int | str]] = []
    with Dataset(process_path, "r") as process_ds:
        for group_name, group in process_ds.groups.items():
            times = np.asarray(group["times"][:], dtype=float)
            time_s = times - times[0]
            features = [str(value) for value in group["feature"][:].tolist()]
            values = decoder[group["data"][:]]
            row: dict[str, float | int | str] = {
                "group_name": group_name,
                "wafer_id": group_to_wafer_id(group_name),
                "n_samples": len(times),
                "duration_s": float(time_s[-1]),
                "median_sampling_interval_s": float(np.median(np.diff(times))),
            }
            cut = max(1, len(time_s) // 10)
            centered_time = time_s - np.mean(time_s)
            time_denominator = float(np.sum(centered_time**2))
            for index, feature in enumerate(features):
                series = np.asarray(values[:, index], dtype=float)
                prefix = feature.replace("Stat3_Etch_MV_", "")
                row[f"{prefix}__mean"] = float(np.mean(series))
                row[f"{prefix}__std"] = float(np.std(series, ddof=0))
                row[f"{prefix}__p05"] = float(np.percentile(series, 5))
                row[f"{prefix}__p95"] = float(np.percentile(series, 95))
                row[f"{prefix}__last10_minus_first10"] = float(np.mean(series[-cut:]) - np.mean(series[:cut]))
                row[f"{prefix}__linear_slope_per_s"] = (
                    float(np.sum(centered_time * (series - np.mean(series))) / time_denominator)
                    if time_denominator > 0
                    else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows).sort_values("wafer_id").reset_index(drop=True)
