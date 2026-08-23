"""Local Streamlit dashboard for the BOSCH plasma-etch project."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bosch_etch.config import PROCESSED_DIR, TABLE_DIR
from bosch_etch.plotting import plot_radial_profile, plot_wafer_map


st.set_page_config(page_title="BOSCH Plasma Etch Intelligence", page_icon="◉", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #f5f7fa; }
    [data-testid="stSidebar"] { background: #edf1f6; }
    [data-testid="stMetric"] { background: white; border: 1px solid #dde4ed; border-radius: 10px; padding: 13px 16px; }
    [data-testid="stMetricLabel"] { color: #627188; font-size: .82rem; }
    [data-testid="stMetricValue"] { color: #15253d; }
    .review-note { padding: 14px; border-radius: 9px; color: #165c88; background: #dceafa; font-weight: 650; }
    .caption { color: #7c8899; font-size: .78rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_tables() -> dict[str, pd.DataFrame]:
    tables = {
        "kpis": pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv"),
        "measurements": pd.read_csv(PROCESSED_DIR / "measurement_89_clean.csv.gz"),
        "cycle_qa": pd.read_csv(PROCESSED_DIR / "process_cycle_qa.csv"),
        "cycles": pd.read_csv(PROCESSED_DIR / "process_cycle_key_signals.csv.gz"),
        "diagnostic": pd.read_csv(PROCESSED_DIR / "diagnostic_priority.csv"),
        "candidates": pd.read_csv(TABLE_DIR / "process_deviation_candidates.csv"),
        "model_comparison": pd.read_csv(TABLE_DIR / "model_feature_set_comparison.csv"),
        "model_cycle": pd.read_csv(TABLE_DIR / "model_metric_summary_cycle_augmented.csv"),
        "oes_bands": pd.read_csv(PROCESSED_DIR / "oes_prototype_bands.csv"),
        "oes_spectrum": pd.read_csv(PROCESSED_DIR / "oes_prototype_mean_spectrum.csv.gz"),
    }
    return tables


tables = load_tables()
kpis = tables["kpis"]
default_index = int(np.flatnonzero(kpis["wafer_id"].eq("2024-07-09_02"))[0])

st.sidebar.caption("분석할 WF")
wafer_id = st.sidebar.selectbox("Wafer ID", kpis["wafer_id"].tolist(), index=default_index, label_visibility="collapsed")
st.sidebar.markdown("### 판정 원칙")
st.sidebar.markdown(
    '<div class="review-note">상위 5%는 자동 불량 판정이 아니라 엔지니어 검토 우선순위입니다.</div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.caption("Wafer Map 색 범위")
fixed_scale = st.sidebar.checkbox("전체 wafer 간 고정", value=False)
st.sidebar.markdown("[Zenodo 원본](https://doi.org/10.5281/zenodo.17122442) · CC BY 4.0")

selected = kpis.loc[kpis["wafer_id"].eq(wafer_id)].iloc[0]
diagnostic = tables["diagnostic"].loc[tables["diagnostic"]["wafer_id"].eq(wafer_id)].iloc[0]
wafer_points = tables["measurements"].loc[tables["measurements"]["wafer_id"].eq(wafer_id)].copy()

st.caption("89-point 실측과 공정/OES 특징을 Wafer 단위로 결합합니다. 보간 이미지는 시각화 용도이며 학습 표본이 아닙니다.")
st.title(wafer_id)

row1 = st.columns(4)
row1[0].metric("WF 검토 점수", f"{selected.review_priority_score:.1f}", f"{selected.review_priority_percentile:.1f} 백분위")
row1[1].metric("평균 Si 식각", f"{selected.mean_si_etch_um:.3f} μm")
row1[2].metric("평균 SiO₂ 식각", f"{selected.mean_oxide_etch_um:.4f} μm")
row1[3].metric("Selectivity", f"{selected.selectivity_ratio_of_means:.2f}")
row2 = st.columns(4)
row2[0].metric("CV 비균일도", f"{selected.cv_si_nonuniformity_pct:.2f}%", f"Range {selected.range_si_nonuniformity_pct:.2f}%")
row2[1].metric("Center − Edge", f"{selected.center_minus_edge_si_um:+.3f} μm")
row2[2].metric("방향성", f"LR {selected.left_minus_right_si_um:+.3f}", f"TB {selected.top_minus_bottom_si_um:+.3f} μm")
row2[3].metric("통합 진단", f"{diagnostic.diagnostic_priority_score:.1f}", f"{diagnostic.diagnostic_priority_percentile:.1f} 백분위")

map_tab, spatial_tab, cycle_tab, model_tab, diagnostic_tab, oes_tab = st.tabs(
    ["핵심 2개 Map", "공간·동일 Lot", "Process Cycle", "모델 성능", "이상 진단", "OES prototype"]
)

with map_tab:
    st.markdown("### 1. WF 식각 결과 Wafer Map")
    col1, col2 = st.columns(2)
    si_limits = None
    oxide_limits = None
    if fixed_scale:
        si_limits = (tables["measurements"]["si_etch"].quantile(.01), tables["measurements"]["si_etch"].quantile(.99))
        oxide_limits = (tables["measurements"]["oxide_etch"].quantile(.01), tables["measurements"]["oxide_etch"].quantile(.99))
    with col1:
        fig, _ = plot_wafer_map(
            wafer_points, "si_etch", f"{wafer_id} — Si 식각 깊이", "Si etch (μm)", cmap="turbo",
            vmin=si_limits[0] if si_limits else None, vmax=si_limits[1] if si_limits else None,
        )
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    with col2:
        fig, _ = plot_wafer_map(
            wafer_points, "oxide_etch", f"{wafer_id} — SiO₂ 식각량", "SiO₂ etch (μm)", cmap="viridis",
            vmin=oxide_limits[0] if oxide_limits else None, vmax=oxide_limits[1] if oxide_limits else None,
        )
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.markdown('<p class="caption">○는 89개 실측점이며 색 면은 실측 좌표의 선형 보간입니다.</p>', unsafe_allow_html=True)

with spatial_tab:
    left, right = st.columns([1.1, 1])
    with left:
        fig, _ = plot_radial_profile(wafer_points)
        st.pyplot(fig, use_container_width=True); plt.close(fig)
    with right:
        metric = st.selectbox("동일 Lot 비교 지표", ["mean_si_etch_um", "cv_si_nonuniformity_pct", "selectivity_ratio_of_means", "center_minus_edge_si_um"])
        lot = kpis.loc[kpis["lot_number"].eq(selected.lot_number)].set_index("wafer_id")
        colors = ["#E74646" if index == wafer_id else "#176B87" for index in lot.index]
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.bar(lot.index, lot[metric], color=colors)
        ax.tick_params(axis="x", rotation=55, labelsize=8); ax.set(title=f"Lot {selected.lot_number} — {metric}")
        ax.grid(axis="y", alpha=.18)
        st.pyplot(fig, use_container_width=True); plt.close(fig)

with cycle_tab:
    qa = tables["cycle_qa"].loc[tables["cycle_qa"]["wafer_id"].eq(wafer_id)].iloc[0]
    cycle_rows = tables["cycles"].loc[tables["cycles"]["wafer_id"].eq(wafer_id)].copy()
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("추정 주기", f"{qa.estimated_period_s:.3f} s")
    q2.metric("Gas4 edge", f"{int(qa.gas4_rising_edges_in_grid)}", "기대 100")
    q3.metric("Pressure peak", f"{int(qa.pressure_peaks_in_grid)}", "기대 100")
    q4.metric("특징 포함 cycle", f"{int(qa.cycles_included_for_features)}", "부분 RF 경계 제외")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    axes[0].plot(cycle_rows.cycle_number, cycle_rows.Gas4Flow__mean, label="Gas4", color="#E76F51")
    axes[0].plot(cycle_rows.cycle_number, cycle_rows.Gas5Flow__mean, label="Gas5", color="#176B87")
    axes[0].legend(frameon=False); axes[0].set_ylabel("Cycle mean flow")
    axes[1].plot(cycle_rows.cycle_number, cycle_rows.Pressure__mean, color="#5D3FD3")
    axes[1].set(xlabel="100-cycle reference index", ylabel="Cycle mean pressure")
    for ax in axes: ax.grid(alpha=.18)
    st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.info("문서의 recipe는 100회이지만 관측 edge/peak는 98–100개입니다. 기대값과 관측값을 따로 보존합니다.")

with model_tab:
    comparison = tables["model_comparison"].copy()
    st.markdown("### Nested Lot-group OOF 결과")
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    x = np.arange(len(comparison)); width=.36
    ax.bar(x-width/2, comparison.oof_mae__aggregate, width, label="Aggregate", color="#176B87")
    ax.bar(x+width/2, comparison.oof_mae__cycle_augmented, width, label="+ Cycle", color="#64CCC5")
    ax.set_xticks(x, [value.replace("_", "\n") for value in comparison.target], fontsize=8)
    ax.set(ylabel="OOF MAE (target units)"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.18)
    st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.warning("88개 Wafer·10개 Lot의 연구용 benchmark입니다. 양산 성능 또는 자동 품질 판정으로 해석하지 않습니다.")

with diagnostic_tab:
    candidates = tables["candidates"].loc[tables["candidates"]["wafer_id"].eq(wafer_id)].copy()
    st.markdown("### 공정 이탈 상위 후보")
    st.dataframe(candidates[["rank", "process_feature", "observed_value", "dataset_median", "robust_z_signed", "interpretation"]], use_container_width=True, hide_index=True)
    st.caption("Robust z는 전체 데이터 내 상대적 이탈이며 인과 원인 확정이 아닙니다.")

with oes_tab:
    if wafer_id != "2024-07-09_02":
        st.info("현재 패키지에는 2024-07-09_02 한 장의 실제 OES prototype 특징만 포함됩니다. 전 날짜 OES를 내려받아 pipeline을 실행하면 확장할 수 있습니다.")
    spectrum = tables["oes_spectrum"]
    bands = tables["oes_bands"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    axes[0].plot(spectrum.wavelength_nm, spectrum.mean_intensity, color="#176B87", lw=.8)
    axes[0].set(title="2024-07-09_02 mean OES spectrum", xlabel="Wavelength (nm)", ylabel="Mean intensity")
    centers = .5 * (bands.wavelength_start_nm + bands.wavelength_end_nm)
    axes[1].bar(centers, bands.last10_minus_first10, width=8.5, color="#5D3FD3")
    axes[1].axhline(0, color="#333", lw=.8); axes[1].set(title="64-band last 10% − first 10% drift", xlabel="Band center (nm)")
    for ax in axes: ax.grid(alpha=.18)
    st.pyplot(fig, use_container_width=True); plt.close(fig)
    st.caption("15,064 × 3,648 값을 chunk로 디코딩했으며 전체 decoded matrix는 저장하지 않았습니다.")
