"""Leakage-controlled wafer-level modeling utilities.

The independent unit is a wafer.  All cross-validation splits keep complete
lots together so spatial points or wafers from the same lot cannot leak across
train and test partitions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from .config import MODEL_DIR, PROCESSED_DIR, TABLE_DIR


TARGETS = [
    "mean_si_etch_um",
    "selectivity_ratio_of_means",
    "cv_si_nonuniformity_pct",
    "center_minus_edge_si_um",
]

PROCESS_STATS = [
    "mean",
    "std",
    "p05",
    "p95",
    "last10_minus_first10",
    "linear_slope_per_s",
]

CYCLE_STATS = [
    "cycle_mean",
    "cycle_to_cycle_std",
    "first10_mean",
    "last10_mean",
    "last10_minus_first10",
    "linear_drift_per_cycle",
    "mean_within_cycle_std",
]


def _clip_standardized(values: np.ndarray, limit: float = 8.0) -> np.ndarray:
    """Limit extreme fold-to-fold extrapolation after training-fold scaling."""
    return np.clip(values, -limit, limit)


def common_process_feature_columns(
    process_features: pd.DataFrame,
    availability: pd.DataFrame,
) -> list[str]:
    """Select only raw signals present in every process group."""
    raw_features = availability.loc[
        availability["available_in_all_groups"].astype(bool), "feature"
    ].tolist()
    columns: list[str] = []
    for raw_feature in raw_features:
        prefix = raw_feature.replace("Stat3_Etch_MV_", "")
        columns.extend(
            column
            for stat in PROCESS_STATS
            if (column := f"{prefix}__{stat}") in process_features.columns
        )
    for column in ["duration_s", "median_sampling_interval_s"]:
        if column in process_features.columns:
            columns.append(column)
    return columns


def common_cycle_feature_columns(
    cycle_features: pd.DataFrame,
    availability: pd.DataFrame,
) -> list[str]:
    raw_features = availability.loc[
        availability["available_in_all_groups"].astype(bool), "feature"
    ].tolist()
    columns: list[str] = []
    for raw_feature in raw_features:
        prefix = raw_feature.replace("Stat3_Etch_MV_", "")
        columns.extend(
            column
            for stat in CYCLE_STATS
            if (column := f"{prefix}__{stat}") in cycle_features.columns
        )
    for column in [
        "cycle_period_s",
        "cycles_included_for_features",
        "cycle_detection_quality_pass",
    ]:
        if column in cycle_features.columns:
            columns.append(column)
    return columns


def build_modeling_table(
    kpis: pd.DataFrame,
    process_features: pd.DataFrame,
    cycle_features: pd.DataFrame | None = None,
    oes_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    table = kpis.merge(process_features, on="wafer_id", how="left", validate="one_to_one")
    if cycle_features is not None:
        cycle = cycle_features.drop(columns=["group_name"], errors="ignore")
        table = table.merge(cycle, on="wafer_id", how="left", validate="one_to_one", suffixes=("", "__cycle"))
    if oes_features is not None:
        table = table.merge(oes_features, on="wafer_id", how="left", validate="one_to_one", suffixes=("", "__oes"))
    return table


def _pipeline_and_grid(model_name: str, random_state: int = 42) -> tuple[Pipeline, dict[str, list[Any]]]:
    if model_name == "dummy_median":
        return (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("model", DummyRegressor(strategy="median")),
                ]
            ),
            {},
        )
    if model_name == "ridge":
        return (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("variance", VarianceThreshold(threshold=1e-12)),
                    ("scale", StandardScaler()),
                    ("clip", FunctionTransformer(_clip_standardized, kw_args={"limit": 8.0})),
                    ("model", Ridge()),
                ]
            ),
            {"model__alpha": [1.0, 10.0, 100.0, 1000.0, 10000.0]},
        )
    if model_name == "pls":
        return (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("variance", VarianceThreshold(threshold=1e-12)),
                    ("scale", StandardScaler()),
                    ("clip", FunctionTransformer(_clip_standardized, kw_args={"limit": 8.0})),
                    ("model", PLSRegression(scale=False, max_iter=1000)),
                ]
            ),
            {"model__n_components": [2, 4, 6]},
        )
    if model_name == "random_forest":
        return (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=500,
                            min_samples_leaf=3,
                            max_features=0.5,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {},
        )
    raise ValueError(f"Unknown model: {model_name}")


def _metric_row(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else np.nan,
    }


def _fit_with_inner_group_cv(
    pipeline: Pipeline,
    grid: dict[str, list[Any]],
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> tuple[Pipeline, dict[str, Any]]:
    if not grid:
        fitted = clone(pipeline).fit(x_train, y_train)
        return fitted, {}
    n_splits = min(4, len(np.unique(groups_train)))
    inner = GroupKFold(n_splits=n_splits)
    search = GridSearchCV(
        clone(pipeline),
        param_grid=grid,
        scoring="neg_mean_absolute_error",
        cv=inner,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train, y_train, groups=groups_train)
    return search.best_estimator_, search.best_params_


def grouped_oof_predictions(
    table: pd.DataFrame,
    feature_columns: list[str],
    targets: list[str] = TARGETS,
    model_names: tuple[str, ...] = ("dummy_median", "ridge", "pls", "random_forest"),
    group_column: str = "lot_number",
    outer_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run nested lot-group CV and return OOF rows, metrics, fold details."""
    x = table[feature_columns].astype(float)
    groups = table[group_column].to_numpy()
    outer = GroupKFold(n_splits=min(outer_splits, len(np.unique(groups))))
    prediction_rows: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []

    for target in targets:
        y = table[target].to_numpy(dtype=float)
        for model_name in model_names:
            pipeline, grid = _pipeline_and_grid(model_name)
            for fold, (train_index, test_index) in enumerate(outer.split(x, y, groups), start=1):
                fitted, best_params = _fit_with_inner_group_cv(
                    pipeline,
                    grid,
                    x.iloc[train_index],
                    y[train_index],
                    groups[train_index],
                )
                predicted = np.asarray(fitted.predict(x.iloc[test_index])).reshape(-1)
                actual = y[test_index]
                fold_metrics = _metric_row(actual, predicted)
                fold_metric_rows.append(
                    {
                        "target": target,
                        "model": model_name,
                        "outer_fold": fold,
                        "test_lots": ",".join(map(str, sorted(np.unique(groups[test_index])))),
                        "n_train": len(train_index),
                        "n_test": len(test_index),
                        **fold_metrics,
                        "inner_best_params": json.dumps(best_params, sort_keys=True),
                    }
                )
                for local_index, row_index in enumerate(test_index):
                    prediction_rows.append(
                        {
                            "wafer_id": table.iloc[row_index]["wafer_id"],
                            "lot_number": int(groups[row_index]),
                            "target": target,
                            "model": model_name,
                            "outer_fold": fold,
                            "actual": float(actual[local_index]),
                            "predicted": float(predicted[local_index]),
                            "residual_actual_minus_predicted": float(actual[local_index] - predicted[local_index]),
                        }
                    )

    predictions = pd.DataFrame(prediction_rows)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    summary_rows: list[dict[str, Any]] = []
    for (target, model_name), group in predictions.groupby(["target", "model"], sort=False):
        metrics = _metric_row(group["actual"].to_numpy(), group["predicted"].to_numpy())
        folds = fold_metrics.loc[
            (fold_metrics["target"] == target) & (fold_metrics["model"] == model_name)
        ]
        summary_rows.append(
            {
                "target": target,
                "model": model_name,
                "n_wafers": len(group),
                "n_lots": int(group["lot_number"].nunique()),
                "oof_mae": metrics["mae"],
                "oof_rmse": metrics["rmse"],
                "oof_r2": metrics["r2"],
                "fold_mae_mean": float(folds["mae"].mean()),
                "fold_mae_std": float(folds["mae"].std(ddof=1)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    baseline = summary.loc[summary["model"] == "dummy_median", ["target", "oof_mae"]].rename(
        columns={"oof_mae": "dummy_oof_mae"}
    )
    summary = summary.merge(baseline, on="target", how="left")
    summary["mae_skill_vs_dummy_pct"] = 100.0 * (
        1.0 - summary["oof_mae"] / summary["dummy_oof_mae"]
    )
    summary["beats_dummy_mae"] = summary["oof_mae"] < summary["dummy_oof_mae"]
    return predictions, summary, fold_metrics


def fit_final_models(
    table: pd.DataFrame,
    feature_columns: list[str],
    metric_summary: pd.DataFrame,
    output_dir: Path = MODEL_DIR,
    file_tag: str = "aggregate",
) -> pd.DataFrame:
    """Fit the best OOF model per target on all data for demonstration use."""
    output_dir.mkdir(parents=True, exist_ok=True)
    x = table[feature_columns].astype(float)
    groups = table["lot_number"].to_numpy()
    rows: list[dict[str, Any]] = []
    for target in TARGETS:
        candidates = metric_summary.loc[metric_summary["target"] == target].sort_values("oof_mae")
        best_model_name = str(candidates.iloc[0]["model"])
        pipeline, grid = _pipeline_and_grid(best_model_name)
        fitted, params = _fit_with_inner_group_cv(
            pipeline,
            grid,
            x,
            table[target].to_numpy(dtype=float),
            groups,
        )
        model_path = output_dir / f"{target}__{best_model_name}__{file_tag}.joblib"
        joblib.dump(
            {
                "model": fitted,
                "feature_columns": feature_columns,
                "target": target,
                "grouping_rule": "lot_number",
                "training_wafer_count": len(table),
                "training_lot_count": int(table["lot_number"].nunique()),
            },
            model_path,
        )
        rows.append(
            {
                "target": target,
                "selected_model": best_model_name,
                "oof_mae": float(candidates.iloc[0]["oof_mae"]),
                "oof_r2": float(candidates.iloc[0]["oof_r2"]),
                "final_inner_params": json.dumps(params, sort_keys=True),
                "model_file": model_path.name,
            }
        )
    return pd.DataFrame(rows)


def run_modeling_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
    process_features = pd.read_csv(PROCESSED_DIR / "process_features_phase1.csv.gz")
    availability = pd.read_csv(PROCESSED_DIR / "process_feature_availability.csv")
    feature_columns = common_process_feature_columns(process_features, availability)
    cycle_path = PROCESSED_DIR / "process_cycle_features.csv.gz"
    cycle_features = pd.read_csv(cycle_path) if cycle_path.exists() else None
    table = build_modeling_table(kpis, process_features, cycle_features=cycle_features)
    table.to_csv(PROCESSED_DIR / "modeling_table.csv.gz", index=False, compression="gzip")

    # Keep the executed benchmark comparable across every wafer by using only
    # the 31 process variables present in all 96 process groups.
    predictions, summary, fold_metrics = grouped_oof_predictions(table, feature_columns)
    predictions.to_csv(PROCESSED_DIR / "model_oof_predictions.csv", index=False)
    summary.to_csv(TABLE_DIR / "model_metric_summary.csv", index=False)
    fold_metrics.to_csv(TABLE_DIR / "model_fold_metrics.csv", index=False)
    selected = fit_final_models(table, feature_columns, summary)
    selected.to_csv(TABLE_DIR / "selected_models.csv", index=False)
    (MODEL_DIR / "feature_columns.json").write_text(
        json.dumps(feature_columns, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return predictions, summary, fold_metrics, selected


def run_cycle_augmented_benchmark() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare aggregate-only features with aggregate + cycle stability."""
    kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
    process_features = pd.read_csv(PROCESSED_DIR / "process_features_phase1.csv.gz")
    cycle_features = pd.read_csv(PROCESSED_DIR / "process_cycle_features.csv.gz")
    availability = pd.read_csv(PROCESSED_DIR / "process_feature_availability.csv")
    table = build_modeling_table(kpis, process_features, cycle_features=cycle_features)
    process_columns = common_process_feature_columns(process_features, availability)
    cycle_columns = common_cycle_feature_columns(cycle_features, availability)
    feature_columns = process_columns + [column for column in cycle_columns if column not in process_columns]
    predictions, summary, folds = grouped_oof_predictions(table, feature_columns)
    predictions.insert(4, "feature_set", "process_aggregate_plus_cycle")
    summary.insert(2, "feature_set", "process_aggregate_plus_cycle")
    folds.insert(2, "feature_set", "process_aggregate_plus_cycle")
    predictions.to_csv(PROCESSED_DIR / "model_oof_predictions_cycle_augmented.csv", index=False)
    summary.to_csv(TABLE_DIR / "model_metric_summary_cycle_augmented.csv", index=False)
    folds.to_csv(TABLE_DIR / "model_fold_metrics_cycle_augmented.csv", index=False)

    baseline = pd.read_csv(TABLE_DIR / "model_metric_summary.csv")
    baseline_best = baseline.sort_values("oof_mae").groupby("target", as_index=False).first()
    augmented_best = summary.sort_values("oof_mae").groupby("target", as_index=False).first()
    comparison = baseline_best[["target", "model", "oof_mae", "oof_r2"]].merge(
        augmented_best[["target", "model", "oof_mae", "oof_r2"]],
        on="target",
        suffixes=("__aggregate", "__cycle_augmented"),
    )
    comparison["cycle_augmented_mae_change_pct"] = 100.0 * (
        comparison["oof_mae__cycle_augmented"] / comparison["oof_mae__aggregate"] - 1.0
    )
    comparison["cycle_augmented_improves_mae"] = (
        comparison["oof_mae__cycle_augmented"] < comparison["oof_mae__aggregate"]
    )
    comparison.to_csv(TABLE_DIR / "model_feature_set_comparison.csv", index=False)
    selected = fit_final_models(
        table,
        feature_columns,
        summary,
        file_tag="process_aggregate_plus_cycle",
    )
    selected.to_csv(TABLE_DIR / "selected_models_cycle_augmented.csv", index=False)
    (MODEL_DIR / "feature_columns_cycle_augmented.json").write_text(
        json.dumps(feature_columns, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return predictions, summary, comparison
