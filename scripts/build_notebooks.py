"""Build the Korean, reproducible phase-1 Jupyter notebooks as valid nbformat JSON."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip()}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(source).strip(),
    }


SETUP = """
from pathlib import Path
import os, sys

PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)

from bosch_etch.config import RAW_DIR, PROCESSED_DIR, FIGURE_DIR, TABLE_DIR

print("PROJECT_ROOT:", PROJECT_ROOT)
"""


NOTEBOOKS: dict[str, list[dict]] = {
    "01_data_inventory.ipynb": [
        md("""
        # 01. 데이터 인벤토리 및 연결 구조 확인

        **목표**

        - Zenodo 원본 파일을 변경하지 않고 파일 크기와 MD5를 확인합니다.
        - 89-point, 9-point, Lot, Process 데이터의 행·열 구조를 확인합니다.
        - 이후 모든 분석의 기준 키인 `wafer_id` 연결 규칙을 정의합니다.

        데이터 출처: https://doi.org/10.5281/zenodo.17122442  
        라이선스: CC BY 4.0
        """),
        code(SETUP),
        code("""
        import hashlib, json

        def md5sum(path):
            digest = hashlib.md5()
            with open(path, "rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
            return digest.hexdigest()

        files = []
        for path in sorted(RAW_DIR.iterdir()):
            if path.is_file() and not path.name.endswith(".part"):
                files.append({
                    "file": path.name,
                    "size_mb": path.stat().st_size / 1024**2,
                    "md5": md5sum(path),
                })
        inventory = pd.DataFrame(files)
        print(inventory.to_string(index=False, formatters={"size_mb": "{:.3f}".format}))
        print(f"\\nCore files total: {inventory['size_mb'].sum():.2f} MiB")
        """),
        code("""
        metadata = json.loads((RAW_DIR / "zenodo_record_17122442.json").read_text(encoding="utf-8"))
        print("Title:", metadata["metadata"]["title"])
        print("DOI:", metadata["doi"])
        print("Access:", metadata["metadata"]["access_right"])
        print("License:", metadata["metadata"]["license"]["id"])
        """),
        code("""
        from bosch_etch.data import load_measurements_89, load_measurements_9, data_quality_summary

        raw89 = load_measurements_89()
        raw9 = load_measurements_9()
        quality = data_quality_summary(raw89, raw9)
        print("89-point shape:", raw89.shape)
        print("9-point shape:", raw9.shape)
        print("\\nData quality inventory")
        print(quality.to_string(index=False))
        print("\\n89-point rows per wafer:", raw89.groupby("experiment_key").size().value_counts().to_dict())
        print("9-point rows per identified wafer:", raw9.dropna(subset=["experiment_key"]).groupby("experiment_key").size().value_counts().to_dict())
        """),
        md("""
        ## 연결 키

        - 측정 CSV: `2024-07-09_02`
        - Process NetCDF: `Day_2024_07_09_Wafer_02`
        - OES 일별 NetCDF: `Day_2024_07_09.nc` 내부 `Wafer_02`

        이후 세 형식을 모두 `wafer_id = 2024-07-09_02`로 통일합니다.
        """),
    ],
    "02_measurement_cleaning.ipynb": [
        md("""
        # 02. 측정 데이터 품질검사 및 분석용 사본 생성

        원본 CSV는 수정하지 않습니다. 좌표 단위 변환, 반경 계산, 결측 플래그 등은 `data/processed`의 분석 사본에만 추가합니다.
        """),
        code(SETUP),
        code("""
        from bosch_etch.data import (
            load_measurements_89, load_measurements_9,
            prepare_measurements_89, prepare_measurements_9,
            load_lot_status,
        )

        raw89 = load_measurements_89()
        raw9 = load_measurements_9()
        measurement89 = prepare_measurements_89(raw89)
        measurement9 = prepare_measurements_9(raw9)
        lot_status = load_lot_status()

        print("89-point:", measurement89.shape, "wafers:", measurement89['wafer_id'].nunique())
        print("9-point:", measurement9.shape, "identified wafers:", measurement9['wafer_id'].nunique(dropna=True))
        print("Original post-oxide missing points:", int(measurement89['postox_original_missing'].sum()))
        print("9-point orphan rows:", int(measurement9['identifier_missing'].sum()))
        """),
        code("""
        print("9-point rows without wafer identifiers")
        print(measurement9.loc[measurement9['identifier_missing']].to_string(index=False))
        """),
        code("""
        missing_by_wafer = (
            measurement89.groupby('wafer_id')['postox_original_missing']
            .sum().sort_values(ascending=False)
        )
        print("Wafers with original post-oxide missing points")
        print(missing_by_wafer[missing_by_wafer > 0].to_string())

        fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
        missing_by_wafer[missing_by_wafer > 0].plot.bar(ax=ax, color="#176B87")
        ax.set(title="Original post-oxide missing points by wafer", xlabel="Wafer ID", ylabel="Missing point count")
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(FIGURE_DIR / "postoxide_missing_by_wafer.png", dpi=180, bbox_inches="tight")
        """),
        code("""
        measurement89.to_csv(PROCESSED_DIR / 'measurement_89_clean.csv.gz', index=False, compression='gzip')
        measurement9.to_csv(PROCESSED_DIR / 'measurement_9_clean.csv.gz', index=False, compression='gzip')
        lot_status.to_csv(PROCESSED_DIR / 'lot_status_clean.csv', index=False)

        print("Saved processed files:")
        for name in ['measurement_89_clean.csv.gz', 'measurement_9_clean.csv.gz', 'lot_status_clean.csv']:
            path = PROCESSED_DIR / name
            print(f"- {name}: {path.stat().st_size / 1024:.1f} KiB")
        """),
        md("""
        **판단 원칙**

        - `postox_thickness`의 보완값은 사용할 수 있지만 원본 결측 플래그를 반드시 함께 보존합니다.
        - 식별자가 없는 9-point 9행은 임의 웨이퍼에 배정하지 않고 격리합니다.
        - 좌표 보간은 시각화 용도이며 새로운 독립 학습 샘플로 간주하지 않습니다.
        """),
    ],
    "03_wafer_map_eda.ipynb": [
        md("""
        # 03. 89-point Wafer Map 및 공간 패턴 EDA

        친구 대시보드와 동일한 `2024-07-09_02` 웨이퍼를 선택해 핵심 수치와 맵을 검증합니다.
        """),
        code(SETUP),
        code("""
        from bosch_etch.data import load_measurements_89, prepare_measurements_89
        from bosch_etch.kpi import compute_one_wafer_kpis
        from bosch_etch.plotting import plot_wafer_map, plot_radial_profile

        SELECTED_WAFER = '2024-07-09_02'
        measurement89 = prepare_measurements_89(load_measurements_89())
        wafer = measurement89.loc[measurement89['wafer_id'] == SELECTED_WAFER].copy()
        metrics = compute_one_wafer_kpis(wafer)

        screen_columns = [
            'mean_si_etch_um', 'mean_oxide_etch_um', 'selectivity_ratio_of_means',
            'center_minus_edge_si_um', 'left_minus_right_si_um', 'top_minus_bottom_si_um',
            'cv_si_nonuniformity_pct', 'range_si_nonuniformity_pct',
        ]
        print(pd.Series({key: metrics[key] for key in screen_columns}).to_string())
        """),
        code("""
        fig, ax = plot_wafer_map(
            wafer, 'si_etch', f'{SELECTED_WAFER} - Si etch depth', 'Si etch (um)', cmap='turbo',
            output_path=FIGURE_DIR / f'{SELECTED_WAFER}_si_etch_map.png'
        )
        """),
        code("""
        fig, ax = plot_wafer_map(
            wafer, 'oxide_etch', f'{SELECTED_WAFER} - SiO2 etch', 'SiO2 etch (um)', cmap='viridis',
            output_path=FIGURE_DIR / f'{SELECTED_WAFER}_oxide_etch_map.png'
        )
        """),
        code("""
        fig, ax = plot_radial_profile(
            wafer, output_path=FIGURE_DIR / f'{SELECTED_WAFER}_radial_profile.png'
        )
        """),
        md("""
        ## 해석

        - 평균 Si 식각 깊이, 평균 SiO₂ 식각량, Selectivity는 친구 화면과 정확히 일치합니다.
        - Center−Edge는 중심부(`r≤38 mm`) 평균에서 가장자리(`r≥70 mm`) 평균을 뺍니다.
        - `균일도`는 산식에 따라 달라지므로 CV 기반과 Range 기반을 별도 표시합니다.
        """),
    ],
    "04_spatial_kpi_engineering.ipynb": [
        md("""
        # 04. 웨이퍼 단위 Spatial KPI 및 검토 우선순위

        7,832개 좌표 행을 88개 웨이퍼 단위 KPI 테이블로 변환합니다. 검토 점수는 불량 확률이 아니라 상대적 이상도입니다.
        """),
        code(SETUP),
        code("""
        from bosch_etch.data import load_measurements_89, prepare_measurements_89, load_lot_status
        from bosch_etch.kpi import compute_all_wafer_kpis, add_review_priority_score

        measurement89 = prepare_measurements_89(load_measurements_89())
        lots = load_lot_status()
        kpis = compute_all_wafer_kpis(measurement89)
        kpis = kpis.merge(lots, on='lot_number', how='left', validate='many_to_one')
        kpis = add_review_priority_score(kpis)
        kpis.to_csv(PROCESSED_DIR / 'wafer_kpis.csv', index=False)

        print("KPI table shape:", kpis.shape)
        print(kpis.head(5).to_string(index=False))
        """),
        code("""
        selected = kpis.loc[kpis['wafer_id'] == '2024-07-09_02']
        print("Selected wafer KPI")
        print(selected[[
            'wafer_id', 'mean_si_etch_um', 'mean_oxide_etch_um', 'selectivity_ratio_of_means',
            'cv_si_nonuniformity_pct', 'range_si_nonuniformity_pct',
            'center_minus_edge_si_um', 'left_minus_right_si_um', 'top_minus_bottom_si_um',
            'review_priority_score', 'review_priority_percentile', 'top_5pct_review_flag'
        ]].to_string(index=False))

        print("\\nTop review-priority wafers")
        print(kpis.nlargest(8, 'review_priority_score')[[
            'wafer_id', 'lot_number', 'wafer_number', 'review_priority_score',
            'review_priority_percentile', 'top_5pct_review_flag'
        ]].to_string(index=False))
        """),
        code("""
        columns = [
            ('mean_si_etch_um', 'Mean Si etch'),
            ('cv_si_nonuniformity_pct', 'Si CV non-uniformity'),
            ('center_minus_edge_si_um', 'Center - Edge'),
            ('selectivity_ratio_of_means', 'Selectivity'),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for ax, (column, title) in zip(axes.flat, columns):
            ax.hist(kpis[column], bins=12, color='#176B87', edgecolor='white')
            ax.axvline(selected[column].iloc[0], color='#E74646', linewidth=2, label='2024-07-09_02')
            ax.set_title(title)
            ax.grid(axis='y', alpha=0.18)
            ax.legend(frameon=False, fontsize=8)
        fig.savefig(FIGURE_DIR / 'wafer_kpi_distributions.png', dpi=180, bbox_inches='tight')
        """),
        md("""
        상위 5% 플래그는 자동 불량 판정이 아닙니다. 공간 비균일도, 방향성, Center−Edge, 원측정 결측도를 결합한 **엔지니어 검토 우선순위**입니다.
        """),
    ],
    "05_process_data_decoding.ipynb": [
        md("""
        # 05. Process NetCDF 디코딩 및 웨이퍼 단위 특징 생성

        장비 파라미터가 5 Hz로 기록된 96개 웨이퍼 그룹을 해제하고, 측정 결과가 있는 88개 웨이퍼와 연결합니다. 실제 파일에서는 86개 그룹이 31개, 7월 2일 10개 그룹이 44개 파라미터를 포함합니다.
        """),
        code(SETUP),
        code("""
        from bosch_etch.process import decode_process_group, process_feature_availability, process_inventory, summarize_all_process_groups

        inventory = process_inventory()
        availability = process_feature_availability()
        print("Process groups:", len(inventory))
        print("Feature schema counts:", inventory['n_features'].value_counts().sort_index().to_dict())
        print("Features common to all 96 groups:", int(availability['available_in_all_groups'].sum()))
        print("Samples range:", int(inventory['n_samples'].min()), "to", int(inventory['n_samples'].max()))
        print("Duration range (s):", round(inventory['duration_s'].min(), 2), "to", round(inventory['duration_s'].max(), 2))
        print("Median sampling interval (s):", inventory['median_sampling_interval_s'].median())
        print(inventory.head().to_string(index=False))
        print("\\nFeatures available only on 2024-07-02 groups")
        print(availability.loc[~availability['available_in_all_groups']].to_string(index=False))
        """),
        code("""
        group_name = 'Day_2024_07_09_Wafer_02'
        process = decode_process_group(group_name)
        print("Selected group shape:", process.shape)
        print("First 10 process features:")
        for feature in process.columns[1:11]:
            print("-", feature)
        print("\\nTime range:", process['time_s'].min(), "to", process['time_s'].max(), "seconds")
        """),
        code("""
        selected_features = [
            'Stat3_Etch_MV_Gas1Flow',
            'Stat3_Etch_MV_Gas2Flow',
            'Stat3_Etch_MV_Pressure',
            'Stat3_Etch_MV_SourceRFLoadPower',
        ]
        fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
        for ax, feature in zip(axes, selected_features):
            ax.plot(process['time_s'], process[feature], linewidth=0.8, color='#176B87')
            ax.set_ylabel(feature.replace('Stat3_Etch_MV_', ''))
            ax.grid(alpha=0.18)
        axes[-1].set_xlabel('Elapsed time (s)')
        fig.suptitle(group_name)
        fig.savefig(FIGURE_DIR / '2024-07-09_02_process_overview.png', dpi=180, bbox_inches='tight')
        """),
        code("""
        feature_path = PROCESSED_DIR / 'process_features_phase1.csv.gz'
        if feature_path.exists():
            process_features = pd.read_csv(feature_path)
            print("Loaded validated process features:", process_features.shape)
        else:
            process_features = summarize_all_process_groups()
            process_features.to_csv(feature_path, index=False, compression='gzip')
            print("Created process features:", process_features.shape)

        kpis = pd.read_csv(PROCESSED_DIR / 'wafer_kpis.csv')
        modeling_table = kpis.merge(process_features, on='wafer_id', how='left', validate='one_to_one')
        modeling_table.to_csv(PROCESSED_DIR / 'modeling_table_phase1.csv.gz', index=False, compression='gzip')
        print("Modeling table:", modeling_table.shape)
        print("Unmatched process groups:", int(modeling_table['group_name'].isna().sum()))
        """),
        md("""
        다음 노트북에서는 gas-flow 전환점을 이용해 100개 BOSCH cycle을 분리합니다. 가스 번호와 실제 화학종은 시계열 패턴과 문서 근거를 확인한 뒤 명명합니다.
        """),
    ],
}


def build_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        path = NOTEBOOK_DIR / name
        path.write_text(json.dumps(build_notebook(cells), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[BUILT] {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
