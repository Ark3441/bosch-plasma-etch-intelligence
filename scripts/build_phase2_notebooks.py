"""Build detailed Korean notebooks 06--13 as valid nbformat JSON."""

from __future__ import annotations

import json
from pathlib import Path
import textwrap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip()}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": textwrap.dedent(source).strip()}


SETUP = """
from pathlib import Path
import json, os, sys

PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bosch_etch.config import RAW_DIR, PROCESSED_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 170)
print("PROJECT_ROOT:", PROJECT_ROOT)
"""


NOTEBOOKS = {
    "06_cycle_segmentation.ipynb": [
        md("""
        # 06. BOSCH Cycle 검출과 경계 품질검사

        ## 목표

        공정 설명에는 **1초 ignition + 100 × (SF₆ 4.5초 + C₄F₈ 1.5초)**가 기록되어 있습니다. 그러나 로거의 첫·마지막 전환이 항상 완전하다고 가정하면 경계에 가짜 cycle이 생길 수 있습니다.

        이 노트북은 다음 순서로 cycle을 찾습니다.

        1. `SourceRFLoadPower`의 긴 고전력 구간을 검출합니다.
        2. Gas4 rising edge와 Pressure peak의 간격에서 실제 주기를 추정합니다.
        3. 100-cycle 기준 grid의 위상을 Gas4 edge에 정렬합니다.
        4. RF가 cycle의 75% 미만에서만 켜진 경계 구간은 특징 계산에서 제외합니다.
        5. 기대 100회, 관측 edge/peak 수, 포함 cycle 수를 모두 별도 열로 보존합니다.
        """),
        code(SETUP),
        code("""
        qa = pd.read_csv(PROCESSED_DIR / "process_cycle_qa.csv")
        validation = json.loads((TABLE_DIR / "cycle_validation.json").read_text(encoding="utf-8"))
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        print("\\nQA table shape:", qa.shape)
        print(qa[["estimated_period_s", "gas4_rising_edges_in_grid", "pressure_peaks_in_grid", "cycles_included_for_features", "cycle_detection_quality_pass"]].describe().to_string())
        """),
        code("""
        selected_qa = qa.loc[qa["wafer_id"] == "2024-07-09_02"]
        print(selected_qa.to_string(index=False))

        cycles = pd.read_csv(PROCESSED_DIR / "process_cycle_key_signals.csv.gz")
        selected = cycles.loc[cycles["wafer_id"] == "2024-07-09_02"].copy()
        print("\\nReference rows:", len(selected), "included:", int(selected["cycle_analysis_included"].sum()))
        print(selected[["cycle_number", "cycle_start_s", "rf_active_fraction", "cycle_analysis_included", "Gas4Flow__mean", "Gas5Flow__mean", "Pressure__mean"]].head(8).to_string(index=False))
        """),
        code("""
        fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
        axes[0].plot(selected.cycle_number, selected.Gas4Flow__mean, label="Gas4", color="#E76F51")
        axes[0].plot(selected.cycle_number, selected.Gas5Flow__mean, label="Gas5", color="#176B87")
        axes[0].legend(frameon=False); axes[0].set_ylabel("Cycle mean flow")
        axes[1].plot(selected.cycle_number, selected.Pressure__mean, color="#5D3FD3")
        axes[1].set(xlabel="100-cycle reference index", ylabel="Cycle mean pressure")
        for ax in axes: ax.grid(alpha=.18)
        """),
        md("""
        ## 결과 해석

        - 96개 그룹의 추정 주기는 모두 6.0초입니다.
        - Gas4 전환 수는 93개 그룹에서 99개, 3개 그룹에서 98개입니다.
        - Pressure peak는 72개 그룹에서 100개, 24개 그룹에서 99개입니다.
        - 따라서 `expected_cycle_count=100`과 `observed_*_count`를 혼동하지 않습니다.
        - `cycle_detection_quality_pass`는 이 데이터 내부의 분할 안정성 검증이며 공정 합격 판정이 아닙니다.
        """),
    ],
    "07_process_cycle_feature_engineering.ipynb": [
        md("""
        # 07. Cycle 안정성·Drift 특징량

        각 공통 공정 변수에 대해 포함된 cycle들의 평균 시퀀스를 만들고 다음 특징을 계산합니다.

        - 전체 cycle 평균과 cycle-to-cycle 표준편차
        - 첫 10 cycle 평균, 마지막 10 cycle 평균, `last10 − first10`
        - cycle index에 대한 선형 drift
        - cycle 내부 표준편차의 평균

        이 특징은 단순 전체 trace 평균이 숨기는 반복 안정성과 후반 drift를 표현합니다.
        """),
        code(SETUP),
        code("""
        cycle_features = pd.read_csv(PROCESSED_DIR / "process_cycle_features.csv.gz")
        availability = pd.read_csv(PROCESSED_DIR / "process_feature_availability.csv")
        print("Cycle feature table:", cycle_features.shape)
        print("Common raw process variables:", int(availability.available_in_all_groups.sum()))
        print("Included-cycle distribution:", cycle_features.cycles_included_for_features.value_counts().sort_index().to_dict())
        """),
        code("""
        from bosch_etch.modeling import common_cycle_feature_columns
        common_cycle = common_cycle_feature_columns(cycle_features, availability)
        print("Leakage-safe common cycle columns:", len(common_cycle))
        print("\\n".join(common_cycle[:25]))
        """),
        code("""
        comparison = pd.read_csv(TABLE_DIR / "model_feature_set_comparison.csv")
        print("Aggregate-only vs cycle-augmented OOF comparison")
        print(comparison.to_string(index=False))
        """),
        md("""
        ## 관측된 효과

        Cycle 특징 추가 후 평균 Si 식각 MAE는 약 20.8%, Center−Edge MAE는 약 10.7% 감소했습니다. CV 비균일도는 소폭 개선됐고 Selectivity는 사실상 개선되지 않았습니다. 즉 cycle 특징의 효용은 목표별로 검증해야 합니다.
        """),
    ],
    "08_oes_decoding.ipynb": [
        md("""
        # 08. OES 파일 구조와 메모리 제한 디코딩

        OES는 10개 일별 파일, 총 약 7.36 GiB이며 각 행에 3,648개 파장 채널이 있습니다. 값은 `uint16` dictionary index로 저장되어 `Dictionary_OES.nc`의 `data[index]`로 복원됩니다.

        전체 decoded 행렬을 한 번에 만들지 않고 256행 chunk로 읽어 누적합·제곱합·평균 spectrum만 보존합니다.
        """),
        code(SETUP),
        code("""
        manifest = pd.read_csv(TABLE_DIR / "oes_manifest.csv")
        print(manifest[["file", "date", "size_mib", "md5", "local_size_matches"]].to_string(index=False))
        print(f"\\nTotal OES size: {manifest.size_bytes.sum() / 1024**3:.3f} GiB")
        """),
        code("""
        prototype = json.loads((TABLE_DIR / "oes_prototype_validation.json").read_text(encoding="utf-8"))
        keys = ["wafer_id", "oes_time_samples", "oes_spectral_channels", "oes_wavelength_min_nm", "oes_wavelength_max_nm", "oes_duration_native_time_units", "oes_median_sampling_interval_native", "full_decoded_matrix_saved"]
        print(pd.Series({key: prototype[key] for key in keys}).to_string())
        """),
        md("""
        ## 실제 prototype

        `2024-07-09_02`에서 15,064 × 3,648 값을 chunk로 복원했습니다. 기록 길이는 약 658.812초, 중앙 sampling interval은 약 0.04059초입니다. 전체 행렬은 저장하지 않았고 평균 spectrum·64-band 통계만 남겼습니다.

        전 날짜 분석은 `download_core_data.py --all-oes` 후 `run_oes_pipeline.py`를 실행합니다. 88개 측정 웨이퍼와 연결된 OES가 모이기 전에는 OES 예측 성능을 주장하지 않습니다.
        """),
    ],
    "09_oes_feature_engineering.ipynb": [
        md("""
        # 09. OES Spectrum·Band Drift 특징

        단일 파장 peak 하나만 선택하면 사후 선택 편향이 생기기 쉽습니다. 먼저 전체 185.89–883.97 nm 범위를 64개 연속 band로 요약하고, 각 band의 평균·표준편차·마지막 10%−첫 10% drift를 계산합니다.
        """),
        code(SETUP),
        code("""
        spectrum = pd.read_csv(PROCESSED_DIR / "oes_prototype_mean_spectrum.csv.gz")
        bands = pd.read_csv(PROCESSED_DIR / "oes_prototype_bands.csv")
        print("Mean spectrum:", spectrum.shape, "bands:", bands.shape)
        print("\\nTop mean-intensity channels (species assignment not inferred)")
        print(spectrum.nlargest(12, "mean_intensity").to_string(index=False))
        """),
        code("""
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
        axes[0].plot(spectrum.wavelength_nm, spectrum.mean_intensity, color="#176B87", lw=.8)
        axes[0].set(title="2024-07-09_02 mean OES spectrum", xlabel="Wavelength (nm)", ylabel="Mean intensity")
        centers = .5 * (bands.wavelength_start_nm + bands.wavelength_end_nm)
        axes[1].bar(centers, bands.last10_minus_first10, width=8.5, color="#5D3FD3")
        axes[1].axhline(0, color="#333333", lw=.8)
        axes[1].set(title="64-band drift", xlabel="Band center (nm)", ylabel="Last 10% - first 10%")
        for ax in axes: ax.grid(alpha=.18)
        """),
        md("""
        **주의:** 강한 파장 채널을 특정 원자·분자의 emission line으로 명명하려면 장비 보정, spectral resolution, 공정 가스와 authoritative line database 검증이 추가로 필요합니다. 여기서는 파장과 intensity를 그대로 보고합니다.
        """),
    ],
    "10_modeling_table.ipynb": [
        md("""
        # 10. 웨이퍼 단위 모델링 테이블과 누수 방지

        독립 표본은 7,832개 좌표가 아니라 **88개 웨이퍼**입니다. 좌표를 무작위 분할하면 같은 웨이퍼의 공간 패턴이 양쪽 fold에 들어가 성능이 과대평가됩니다.

        모델 입력에는 결과 KPI를 넣지 않고 공정/OES 특징만 사용합니다. scaler, 변수 선택, PLS/PCA는 학습 fold 안에서만 적합합니다.
        """),
        code(SETUP),
        code("""
        table = pd.read_csv(PROCESSED_DIR / "modeling_table.csv.gz")
        print("Modeling table:", table.shape)
        print("Wafers:", table.wafer_id.nunique(), "Lots:", table.lot_number.nunique())
        print("Rows per lot:", table.groupby("lot_number").size().to_dict())
        """),
        code("""
        targets = ["mean_si_etch_um", "selectivity_ratio_of_means", "cv_si_nonuniformity_pct", "center_minus_edge_si_um"]
        print(table[targets].agg(["min", "mean", "std", "max"]).T.to_string())
        """),
        code("""
        from bosch_etch.modeling import common_process_feature_columns, common_cycle_feature_columns
        process = pd.read_csv(PROCESSED_DIR / "process_features_phase1.csv.gz")
        cycle = pd.read_csv(PROCESSED_DIR / "process_cycle_features.csv.gz")
        availability = pd.read_csv(PROCESSED_DIR / "process_feature_availability.csv")
        print("Aggregate feature columns:", len(common_process_feature_columns(process, availability)))
        print("Cycle feature columns:", len(common_cycle_feature_columns(cycle, availability)))
        """),
    ],
    "11_model_training.ipynb": [
        md("""
        # 11. Nested Lot-group 교차검증 모델

        바깥 `GroupKFold(5)`는 OOF 성능을 만들고, 안쪽 `GroupKFold`는 Ridge alpha·PLS component를 선택합니다. 비교 모델은 중앙값 baseline, Ridge, PLS, Random Forest입니다.

        한 번의 train/test split이 아니라 모든 웨이퍼가 정확히 한 번 OOF 예측을 받습니다.
        """),
        code(SETUP),
        code("""
        baseline = pd.read_csv(TABLE_DIR / "model_metric_summary.csv")
        augmented = pd.read_csv(TABLE_DIR / "model_metric_summary_cycle_augmented.csv")
        best_base = baseline.sort_values("oof_mae").groupby("target", as_index=False).first()
        best_aug = augmented.sort_values("oof_mae").groupby("target", as_index=False).first()
        print("Best aggregate-only models")
        print(best_base[["target", "model", "oof_mae", "oof_rmse", "oof_r2", "mae_skill_vs_dummy_pct"]].to_string(index=False))
        print("\\nBest cycle-augmented models")
        print(best_aug[["target", "model", "oof_mae", "oof_rmse", "oof_r2", "mae_skill_vs_dummy_pct"]].to_string(index=False))
        """),
        code("""
        comparison = pd.read_csv(TABLE_DIR / "model_feature_set_comparison.csv")
        fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
        x = np.arange(len(comparison)); width=.36
        ax.bar(x-width/2, comparison.oof_mae__aggregate, width, label="Aggregate", color="#176B87")
        ax.bar(x+width/2, comparison.oof_mae__cycle_augmented, width, label="+ Cycle", color="#64CCC5")
        ax.set_xticks(x, [name.replace("_", "\\n") for name in comparison.target], fontsize=8)
        ax.set(ylabel="OOF MAE (target units)", title="Feature-set comparison")
        ax.legend(frameon=False); ax.grid(axis="y", alpha=.18)
        """),
        md("""
        ## 결론

        Cycle 추가 모델의 OOF MAE는 평균 Si 식각 0.133 µm, CV 비균일도 0.091%p, Center−Edge 0.095 µm, Selectivity 2.933입니다. 작은 데이터셋이므로 Lot별 오차 분산과 외부 데이터 재검증 없이 양산 성능으로 해석하면 안 됩니다.
        """),
    ],
    "12_anomaly_root_cause.ipynb": [
        md("""
        # 12. 7개 결과 지표별 이탈도와 공정 후보 진단

        가중합을 사용하지 않고 각 지표의 평균·중앙값 대비 편차와 상대 이탈 percentile을 따로 보존합니다.
        """),
        code(SETUP),
        code("""
        from bosch_etch.diagnostics import build_output_metric_deviation_profiles
        kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
        profiles = build_output_metric_deviation_profiles(kpis)
        profiles.to_csv(PROCESSED_DIR / "output_metric_deviation_profiles.csv", index=False)
        selected = profiles.loc[
            profiles.wafer_id.eq("2024-07-09_02") &
            profiles.reference_scope.eq("conditioning")
        ].sort_values("metric_order")
        print(selected[[
            "metric_label", "observed_value", "reference_mean", "reference_median",
            "standard_z", "hybrid_robust_z", "deviation_percentile", "status"
        ]].to_string(index=False))
        """),
        code("""
        candidates = pd.read_csv(TABLE_DIR / "process_deviation_candidates.csv")
        print("Top process-deviation candidates")
        print(candidates.loc[candidates.wafer_id == "2024-07-09_02"].to_string(index=False))
        """),
        code("""
        label_map = {
            "left_minus_right_si_um": "Left - Right", "top_minus_bottom_si_um": "Top - Bottom",
            "center_minus_edge_si_um": "Center - Edge", "selectivity_ratio_of_means": "Selectivity",
            "cv_si_nonuniformity_pct": "Uniformity (CV)", "mean_si_etch_um": "Mean Si etch",
            "mean_oxide_etch_um": "Mean SiO2 etch",
        }
        plot_data = selected.sort_values("deviation_percentile").assign(
            plot_label=lambda frame: frame.metric_key.map(label_map)
        )
        fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
        colors = np.where(plot_data.deviation_percentile >= 95, "#E74646", "#176B87")
        ax.barh(plot_data.plot_label, plot_data.deviation_percentile, color=colors)
        ax.axvline(95, color="#E74646", linestyle="--")
        ax.set(title="Seven-metric deviation profile", xlabel="Deviation percentile", xlim=(0, 102))
        ax.grid(axis="x", alpha=.18)
        """),
        md("""
        이탈 percentile은 신뢰도나 불량확률이 아닙니다. 공정 후보와 상관 역시 **원인 확정이 아니므로** recipe log·장비 상태·추가 DOE로 확인합니다.
        """),
    ],
    "13_dashboard_handoff.ipynb": [
        md("""
        # 13. 대시보드 인계와 재현 체크리스트

        ## 완성된 화면

        - 굵은 프로젝트명과 Wafer 선택
        - 7개 결과 지표별 이탈도 카드·bar·table
        - Si / SiO₂ 89-point Map
        - 동일 Lot 내 웨이퍼 순서 비교
        - Lot-group OOF 모델 성능
        - 공정 이탈 후보
        - 100-cycle 기준 grid와 OES chunk 파이프라인
        """),
        code(SETUP),
        code("""
        kpis = pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv")
        profiles = pd.read_csv(PROCESSED_DIR / "output_metric_deviation_profiles.csv")
        selected = kpis.loc[kpis.wafer_id == "2024-07-09_02"].iloc[0]
        checks = {
            "mean_si_etch_um": 43.90555393258427,
            "mean_oxide_etch_um": 0.6032920311348315,
            "selectivity_ratio_of_means": 72.77661839821597,
            "center_minus_edge_si_um": -4.621143181818184,
            "left_minus_right_si_um": 0.46992051282052927,
            "top_minus_bottom_si_um": -1.2312615384615313,
        }
        for key, expected in checks.items():
            actual = float(selected[key])
            assert abs(actual-expected) < 1e-9
        assert profiles.shape[0] == 88 * 7 * 2
        print("KPI and profile regression: PASS")
        """),
        code("""
        outputs = [
            PROCESSED_DIR / "process_cycle_qa.csv",
            TABLE_DIR / "model_feature_set_comparison.csv",
            TABLE_DIR / "oes_prototype_validation.json",
            PROCESSED_DIR / "output_metric_deviation_profiles.csv",
            PROCESSED_DIR / "diagnostic_context.csv",
        ]
        for path in outputs:
            print(path.relative_to(PROJECT_ROOT), "exists=", path.exists(), "bytes=", path.stat().st_size if path.exists() else 0)
        """),
        md("""
        ## 로컬 실행

        ```bash
        python -m pip install -r requirements.txt
        python scripts/run_phase1_pipeline.py
        python scripts/run_oes_pipeline.py          # 내려받은 OES day만 처리
        streamlit run app.py
        ```

        원본 `data/raw/Day_*.nc`는 대용량이므로 Git/ZIP에서 제외합니다. 결과 표와 검증 JSON으로 lineage를 남깁니다.
        """),
    ],
}


def main() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    for filename, cells in NOTEBOOKS.items():
        notebook = {
            "cells": cells,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.12"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        path = NOTEBOOK_DIR / filename
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[BUILD]", path.name)


if __name__ == "__main__":
    main()
