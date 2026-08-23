from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR


MEASUREMENT_89_FILE = "Si_Oxide_etch_89_points.csv"
MEASUREMENT_9_FILE = "Si_Oxide_etch_9_points.csv"
LOT_STATUS_FILE = "Lot_status.xlsx"


def load_measurements_89(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the untouched 89-point measurement table."""
    return pd.read_csv(raw_dir / MEASUREMENT_89_FILE)


def load_measurements_9(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the untouched 9-point measurement table."""
    return pd.read_csv(raw_dir / MEASUREMENT_9_FILE)


def prepare_measurements_89(raw: pd.DataFrame) -> pd.DataFrame:
    """Create an analysis copy while preserving the original measurement columns."""
    required = {
        "experiment_key",
        "lot_number",
        "wafer_number",
        "X",
        "Y",
        "preox_thickness",
        "postox_thickness",
        "postox_thickness_nan",
        "stepheight",
        "oxide_etch",
        "si_etch",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing 89-point columns: {sorted(missing)}")

    df = raw.copy()
    df["wafer_id"] = df["experiment_key"].astype(str)
    df["date"] = pd.to_datetime(df["wafer_id"].str.slice(0, 10), errors="raise")
    df["x_mm"] = df["X"] / 1000.0
    df["y_mm"] = df["Y"] / 1000.0
    df["radius_mm"] = np.hypot(df["x_mm"], df["y_mm"])
    df["postox_original_missing"] = df["postox_thickness_nan"].isna()
    df["point_selectivity"] = np.where(
        df["oxide_etch"].abs() > 1e-12,
        df["si_etch"] / df["oxide_etch"],
        np.nan,
    )
    return df


def prepare_measurements_9(raw: pd.DataFrame) -> pd.DataFrame:
    """Prepare the 9-point table and explicitly flag orphan rows."""
    df = raw.copy()
    df["identifier_missing"] = df[["experiment_key", "lot_number", "wafer_number"]].isna().any(axis=1)
    df["wafer_id"] = df["experiment_key"].astype("string")
    df["x_mm"] = df["X"] / 1000.0
    df["y_mm"] = df["Y"] / 1000.0
    df["radius_mm"] = np.hypot(df["x_mm"], df["y_mm"])
    return df


def load_lot_status(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load only the first ten structured lot rows from the mixed-format workbook."""
    raw = pd.read_excel(raw_dir / LOT_STATUS_FILE)
    lots = raw.iloc[:10].copy()
    lots.columns = [str(c).strip() for c in lots.columns]
    lots["lot_number"] = lots["Lot No."].astype(str).str.extract(r"(\d+)").astype(int)
    lots["planned_or_available_wafers"] = pd.to_numeric(lots["Wafers"], errors="coerce").astype("Int64")
    lots["conditioning_repeats"] = lots["Type"].astype(str).str.extract(r"(\d+)").astype(int)

    def surface(value: object) -> str:
        text = re.sub(r"\s+", "", str(value)).lower()
        if "sio2" in text:
            return "SiO2 wafer"
        if "-si" in text:
            return "Si wafer"
        return "Chuck"

    lots["conditioning_surface"] = lots["Type"].map(surface)
    lots["measurement_plan"] = lots["Measurements"].astype(str).str.strip()
    return lots[
        [
            "lot_number",
            "Date",
            "planned_or_available_wafers",
            "measurement_plan",
            "Type",
            "conditioning_repeats",
            "conditioning_surface",
        ]
    ].rename(columns={"Date": "experiment_date_text", "Type": "conditioning_code"})


def data_quality_summary(raw89: pd.DataFrame, raw9: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "dataset": "89-point",
            "rows": len(raw89),
            "identified_wafers": raw89["experiment_key"].nunique(dropna=True),
            "rows_per_identified_wafer": "89",
            "missing_identifier_rows": int(raw89["experiment_key"].isna().sum()),
            "missing_measurement_cells": int(raw89.isna().sum().sum()),
        },
        {
            "dataset": "9-point",
            "rows": len(raw9),
            "identified_wafers": raw9["experiment_key"].nunique(dropna=True),
            "rows_per_identified_wafer": "9",
            "missing_identifier_rows": int(raw9["experiment_key"].isna().sum()),
            "missing_measurement_cells": int(raw9.isna().sum().sum()),
        },
    ]
    return pd.DataFrame(rows)
