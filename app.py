"""Streamlit dashboard for the BOSCH plasma-etch intelligence project."""

from __future__ import annotations

from html import escape
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from bosch_etch.config import PROCESSED_DIR, TABLE_DIR
from bosch_etch.plotting import plot_radial_profile, plot_wafer_map


st.set_page_config(page_title="BOSCH Plasma Etch Process Intelligence", page_icon="◉", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #f4f7fb; }
    [data-testid="stSidebar"] { background: #eaf0f7; border-right: 1px solid #d8e1ec; }
    [data-testid="stMetric"] {
        background: white; border: 1px solid #dce5ef; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 5px 18px rgba(26, 50, 81, .05);
    }
    [data-testid="stMetricLabel"] { color: #67758a; font-size: .79rem; }
    [data-testid="stMetricValue"] { color: #14263e; font-weight: 760; }
    .block-container { padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }
    .hero {
        padding: 24px 28px 23px; border-radius: 18px; color: white;
        background: linear-gradient(120deg, #0d2748 0%, #155e75 66%, #148a83 100%);
        box-shadow: 0 16px 40px rgba(16, 55, 83, .17); margin-bottom: 18px;
    }
    .hero-kicker { font-size: .73rem; font-weight: 760; letter-spacing: .15em; opacity: .72; }
    .project-title { font-size: clamp(1.75rem, 3vw, 2.75rem); line-height: 1.1; font-weight: 850; margin: 7px 0 8px; }
    .hero-subtitle { font-size: .94rem; opacity: .82; }
    .principle {
        padding: 14px 15px; border-radius: 11px; color: #134f71;
        background: #d9eafa; border: 1px solid #c4ddf3; font-size: .86rem; line-height: 1.55;
    }
    .metric-card {
        min-height: 178px; background: white; border: 1px solid #dce5ef; border-radius: 15px;
        padding: 16px 17px; margin-bottom: 13px; box-shadow: 0 5px 18px rgba(26, 50, 81, .055);
    }
    .metric-family { color: #8190a4; font-size: .68rem; font-weight: 760; letter-spacing: .08em; }
    .metric-name { color: #263d5a; font-weight: 740; font-size: .92rem; margin-top: 5px; }
    .metric-main { color: #10253e; font-size: 1.7rem; font-weight: 820; line-height: 1.15; margin: 10px 0 5px; }
    .metric-percentile { font-size: .83rem; font-weight: 760; }
    .metric-detail { color: #718096; font-size: .73rem; margin-top: 7px; }
    .badge { display: inline-block; border-radius: 999px; padding: 3px 8px; margin-left: 5px; font-size: .67rem; }
    .badge-normal { color: #176b57; background: #daf3ea; }
    .badge-watch { color: #875b00; background: #fff0c2; }
    .badge-review { color: #a32929; background: #ffe0df; }
    .section-note { color: #738196; font-size: .78rem; line-height: 1.55; }
    .selected-wafer { color: #567089; font-size: .82rem; margin: -5px 0 10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_tables() -> dict[str, pd.DataFrame]:
    return {
        "kpis": pd.read_csv(PROCESSED_DIR / "wafer_kpis.csv"),
        "profiles": pd.read_csv(PROCESSED_DIR / "output_metric_deviation_profiles.csv"),
        "measurements": pd.read_csv(PROCESSED_DIR / "measurement_89_clean.csv.gz"),
        "cycle_qa": pd.read_csv(PROCESSED_DIR / "process_cycle_qa.csv"),
        "cycles": pd.read_csv(PROCESSED_DIR / "process_cycle_key_signals.csv.gz"),
        "context": pd.read_csv(PROCESSED_DIR / "diagnostic_context.csv"),
        "candidates": pd.read_csv(TABLE_DIR / "process_deviation_candidates.csv"),
        "phase_deviations": pd.read_csv(PROCESSED_DIR / "process_phase_deviation_profiles.csv.gz"),
        "model_comparison": pd.read_csv(TABLE_DIR / "model_feature_set_comparison.csv"),
        "model_cycle": pd.read_csv(TABLE_DIR / "model_metric_summary_cycle_augmented.csv"),
        "oes_bands": pd.read_csv(PROCESSED_DIR / "oes_prototype_bands.csv"),
        "oes_spectrum": pd.read_csv(PROCESSED_DIR / "oes_prototype_mean_spectrum.csv.gz"),
    }


def format_observed(metric_key: str, value: float, unit: str) -> str:
    if metric_key == "selectivity_ratio_of_means":
        return f"{value:.2f}"
    if metric_key == "mean_oxide_etch_um":
        return f"{value:.4f} {unit}"
    if metric_key in {"mean_si_etch_um", "cv_si_nonuniformity_pct"}:
        return f"{value:.2f} {unit}"
    return f"{value:+.3f} {unit}"


def format_delta(metric_key: str, value: float, unit: str) -> str:
    precision = 4 if metric_key == "mean_oxide_etch_um" else 3
    return f"{value:+.{precision}f} {unit}" if unit != "ratio" else f"{value:+.3f}"


def metric_card(row: pd.Series) -> str:
    percentile = float(row["deviation_percentile"])
    if percentile >= 95:
        color, badge_class = "#c83f3f", "badge-review"
    elif percentile >= 90:
        color, badge_class = "#b27a09", "badge-watch"
    else:
        color, badge_class = "#16806d", "badge-normal"
    return f"""
    <div class="metric-card">
      <div class="metric-family">{escape(str(row['family_label']).upper())}</div>
      <div class="metric-name">{escape(str(row['metric_label']))}</div>
      <div class="metric-main">{escape(format_observed(str(row['metric_key']), float(row['observed_value']), str(row['unit'])))}</div>
      <div class="metric-percentile" style="color:{color}">
        이탈도 {percentile:.1f} percentile
        <span class="badge {badge_class}">{escape(str(row['status']))}</span>
      </div>
      <div class="metric-detail">기준 중앙값 대비 {escape(format_delta(str(row['metric_key']), float(row['signed_deviation_from_median']), str(row['unit'])))}</div>
    </div>
    """


tables = load_tables()
kpis = tables["kpis"]
profiles = tables["profiles"]
default_matches = np.flatnonzero(kpis["wafer_id"].eq("2024-07-09_02"))
default_index = int(default_matches[0]) if len(default_matches) else 0

st.sidebar.markdown("### 분석 설정")
wafer_id = st.sidebar.selectbox("Wafer ID", kpis["wafer_id"].tolist(), index=default_index)
scope_labels = {
    "conditioning": "동일 Conditioning (권장)",
    "global": "전체 88 WF",
}
reference_scope = st.sidebar.radio(
    "기준 분포",
    list(scope_labels),
    format_func=scope_labels.get,
    help="선택 WF는 자기 기준 분포에서 제외합니다.",
)
st.sidebar.markdown("### 판정 원칙")
st.sidebar.markdown(
    '<div class="principle"><b>하나의 가중 점수를 만들지 않습니다.</b><br>'
    '7개 지표를 각각 확인하고, 95 percentile 이상은 자동 불량이 아닌 엔지니어 우선 검토 대상으로 표시합니다.</div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
fixed_scale = st.sidebar.checkbox("Wafer Map 공통 색 범위", value=False)
st.sidebar.markdown("[Zenodo 원본](https://doi.org/10.5281/zenodo.17122442) · CC BY 4.0")

selected = kpis.loc[kpis["wafer_id"].eq(wafer_id)].iloc[0]
selected_profile = profiles.loc[
    profiles["wafer_id"].eq(wafer_id) & profiles["reference_scope"].eq(reference_scope)
].sort_values("metric_order")
wafer_points = tables["measurements"].loc[
    tables["measurements"]["wafer_id"].eq(wafer_id)
].copy()

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">SEMICONDUCTOR PROCESS ANALYTICS</div>
      <div class="project-title"><strong>BOSCH Plasma Etch Process Intelligence</strong></div>
      <div class="hero-subtitle">Wafer-level Etch KPI Deviation Profile · Process Cycle · Model Diagnostics</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="selected-wafer">선택 WF <b>{escape(wafer_id)}</b> · Lot {int(selected.lot_number)} · '
    f'{escape(str(selected_profile.iloc[0].conditioning_key))} · 기준: {escape(scope_labels[reference_scope])}</div>',
    unsafe_allow_html=True,
)

review_count = int(selected_profile["review_flag_95"].sum())
spatial_max = float(selected_profile.loc[selected_profile["family"].eq("spatial"), "deviation_percentile"].max())
material_max = float(selected_profile.loc[selected_profile["family"].eq("etch_material"), "deviation_percentile"].max())
reference_n = selected_profile["reference_n"].astype(int).unique()

summary_columns = st.columns(4)
summary_columns[0].metric("95 이상 지표", f"{review_count} / 7", "자동 Fail 아님")
summary_columns[1].metric("공간 형상 최고 이탈", f"{spatial_max:.1f}", "percentile")
summary_columns[2].metric("식각량·재료 최고 이탈", f"{material_max:.1f}", "percentile")
summary_columns[3].metric("비교 기준 WF", f"{int(reference_n[0])}장", "선택 WF 제외")

profile_tab, map_tab, spatial_tab, cycle_tab, model_tab, diagnostic_tab, oes_tab = st.tabs(
    ["지표별 이탈도", "Wafer Map", "공간·동일 Lot", "Process Cycle", "모델 성능", "공정 후보", "OES prototype"]
)

with profile_tab:
    st.markdown("### 1. 7개 결과 지표의 개별 이탈도 프로파일")
    st.markdown(
        '<div class="section-note">각 값이 기준 분포의 평균·중앙값에서 얼마나 떨어졌는지 계산한 뒤, '
        '그 절대 이탈의 상대 순위를 0–100 percentile로 표시합니다. 이는 통계적 신뢰확률이나 불량확률이 아닙니다.</div>',
        unsafe_allow_html=True,
    )
    first_row = st.columns(4)
    for column, (_, row) in zip(first_row, selected_profile.iloc[:4].iterrows()):
        column.markdown(metric_card(row), unsafe_allow_html=True)
    second_row = st.columns(3)
    for column, (_, row) in zip(second_row, selected_profile.iloc[4:].iterrows()):
        column.markdown(metric_card(row), unsafe_allow_html=True)

    chart_column, table_column = st.columns([.92, 1.35])
    with chart_column:
        chart_data = selected_profile.sort_values("deviation_percentile")
        colors = [
            "#d84a4a" if value >= 95 else "#e6a532" if value >= 90 else "#168a83"
            for value in chart_data["deviation_percentile"]
        ]
        fig = go.Figure(go.Bar(
            x=chart_data["deviation_percentile"],
            y=chart_data["metric_label"],
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1f}" for value in chart_data["deviation_percentile"]],
            textposition="outside",
            hovertemplate="%{y}<br>이탈도 %{x:.1f} percentile<extra></extra>",
        ))
        fig.add_vline(x=95, line_width=1.5, line_dash="dash", line_color="#d84a4a")
        fig.update_layout(
            title="지표별 이탈도",
            xaxis=dict(title="Deviation percentile", range=[0, 104], gridcolor="#e8eef5"),
            yaxis=dict(title=""),
            height=440,
            margin=dict(l=15, r=18, t=55, b=35),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            font=dict(color="#263d5a"),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with table_column:
        display = selected_profile[[
            "metric_label", "observed_value", "reference_mean", "reference_median",
            "signed_deviation_from_median", "standard_z", "hybrid_robust_z",
            "deviation_percentile", "status",
        ]].copy()
        display.columns = [
            "지표", "관측값", "기준 평균", "기준 중앙값", "중앙값 대비",
            "표준 z", "보수적 z", "이탈 percentile", "판정",
        ]
        numeric_columns = display.select_dtypes(include="number").columns
        display[numeric_columns] = display[numeric_columns].round(3)
        st.dataframe(display, width="stretch", hide_index=True, height=385)
        st.caption("보수적 z의 분모는 MAD·IQR·중앙 90% 범위 기반 스케일 중 가장 큰 값입니다.")

    st.info(
        "해석 순서: ① 95 이상 지표 확인 → ② 같은 계열의 동시 상승 여부 확인 → "
        "③ Wafer Map·공정 cycle로 패턴 확인 → ④ 엔지니어가 장비/조건 원인을 최종 판단합니다. "
        "Selectivity와 평균 SiO₂처럼 강하게 연결된 지표는 독립적인 두 표로 중복 계산하지 않습니다."
    )

with map_tab:
    st.markdown("### 2. WF 식각 결과 Wafer Map")
    col1, col2 = st.columns(2)
    si_limits = oxide_limits = None
    if fixed_scale:
        si_limits = (
            tables["measurements"]["si_etch"].quantile(.01),
            tables["measurements"]["si_etch"].quantile(.99),
        )
        oxide_limits = (
            tables["measurements"]["oxide_etch"].quantile(.01),
            tables["measurements"]["oxide_etch"].quantile(.99),
        )
    with col1:
        fig, _ = plot_wafer_map(
            wafer_points, "si_etch", f"{wafer_id} — Si etch depth", "Si etch (μm)", cmap="turbo",
            vmin=si_limits[0] if si_limits else None, vmax=si_limits[1] if si_limits else None,
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with col2:
        fig, _ = plot_wafer_map(
            wafer_points, "oxide_etch", f"{wafer_id} — SiO₂ etch amount", "SiO₂ etch (μm)", cmap="viridis",
            vmin=oxide_limits[0] if oxide_limits else None, vmax=oxide_limits[1] if oxide_limits else None,
        )
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    st.caption("○는 89개 실측점이며 색 면은 실측 좌표의 선형 보간입니다. 보간점은 학습 표본으로 쓰지 않습니다.")

with spatial_tab:
    left, right = st.columns([1.1, 1])
    with left:
        fig, _ = plot_radial_profile(wafer_points)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with right:
        metric = st.selectbox(
            "동일 Lot 비교 지표",
            ["mean_si_etch_um", "cv_si_nonuniformity_pct", "selectivity_ratio_of_means", "center_minus_edge_si_um"],
        )
        lot = kpis.loc[kpis["lot_number"].eq(selected.lot_number)].set_index("wafer_id")
        colors = ["#d84a4a" if index == wafer_id else "#176B87" for index in lot.index]
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.bar(lot.index, lot[metric], color=colors)
        ax.tick_params(axis="x", rotation=55, labelsize=8)
        ax.set(title=f"Lot {selected.lot_number} — {metric}")
        ax.grid(axis="y", alpha=.18)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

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
    axes[0].legend(frameon=False)
    axes[0].set_ylabel("Cycle mean flow")
    axes[1].plot(cycle_rows.cycle_number, cycle_rows.Pressure__mean, color="#5D3FD3")
    axes[1].set(xlabel="100-cycle reference index", ylabel="Cycle mean pressure")
    for axis in axes:
        axis.grid(alpha=.18)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.info("Recipe 기대 100회와 실제 관측 edge/peak 98–100개를 구분해 보존합니다.")

with model_tab:
    comparison = tables["model_comparison"].copy()
    st.markdown("### Nested Lot-group OOF 결과")
    st.dataframe(comparison, width="stretch", hide_index=True)
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    x = np.arange(len(comparison))
    width = .36
    ax.bar(x - width / 2, comparison.oof_mae__aggregate, width, label="Aggregate", color="#176B87")
    ax.bar(x + width / 2, comparison.oof_mae__cycle_augmented, width, label="+ Cycle", color="#64CCC5")
    ax.set_xticks(x, [value.replace("_", "\n") for value in comparison.target], fontsize=8)
    ax.set(ylabel="OOF MAE (target units)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.18)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.warning("88개 Wafer·10개 Lot의 연구용 benchmark입니다. 양산 성능 또는 자동 품질 판정으로 해석하지 않습니다.")

with diagnostic_tab:
    candidates = tables["candidates"].loc[
        tables["candidates"]["wafer_id"].eq(wafer_id)
        & tables["candidates"]["reference_scope"].eq(reference_scope)
    ].sort_values("rank").copy()
    st.markdown("### 공정 이탈 상위 후보 — 센서별 1개")
    candidate_display = candidates[[
        "rank", "process_sensor", "phase_label_ko", "summary_label",
        "observed_value", "reference_median", "signed_deviation_from_median",
        "logger_resolution", "practical_effect_signed", "deviation_percentile", "status",
    ]].rename(columns={
        "rank": "순위",
        "process_sensor": "센서",
        "phase_label_ko": "대표 Phase",
        "summary_label": "대표 요약",
        "observed_value": "관측값",
        "reference_median": "기준 중앙값",
        "signed_deviation_from_median": "차이",
        "logger_resolution": "기록 해상도",
        "practical_effect_signed": "실질 효과",
        "deviation_percentile": "이탈 percentile",
        "status": "상태",
    })
    st.dataframe(
        candidate_display,
        width="stretch",
        hide_index=True,
        column_config={
            "관측값": st.column_config.NumberColumn(format="%.6g"),
            "기준 중앙값": st.column_config.NumberColumn(format="%.6g"),
            "차이": st.column_config.NumberColumn(format="%+.6g"),
            "기록 해상도": st.column_config.NumberColumn(format="%.6g"),
            "실질 효과": st.column_config.NumberColumn(format="%+.2f"),
            "이탈 percentile": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        "같은 Conditioning의 다른 WF(또는 선택한 전체 기준)와 leave-one-out 비교합니다. "
        "분모는 robust 분포 scale과 센서 기록 해상도 floor 중 큰 값이며, 한 센서는 한 번만 순위에 들어갑니다. "
        "percentile은 신뢰도·불량확률이 아니며 후보는 인과 원인 확정이 아닙니다."
    )

    st.markdown("### 파라미터별 Etch · Passivation 연결")
    phase_details = tables["phase_deviations"].loc[
        tables["phase_deviations"]["wafer_id"].eq(wafer_id)
        & tables["phase_deviations"]["reference_scope"].eq(reference_scope)
        & tables["phase_deviations"]["common_process_sensor"].astype(bool)
    ].copy()
    candidate_sensors = candidates["process_sensor"].tolist()
    all_sensors = sorted(phase_details["process_sensor"].unique().tolist())
    sensor_options = candidate_sensors + [value for value in all_sensors if value not in candidate_sensors]
    selected_sensor = st.selectbox(
        "확인할 공정 파라미터",
        sensor_options,
        index=0,
        key="phase_sensor_selector",
        help="후보 5개가 먼저 나오며, 뒤에는 31개 공통 파라미터가 이어집니다.",
    )
    sensor_details = phase_details.loc[
        phase_details["process_sensor"].eq(selected_sensor)
    ].sort_values(["phase_order", "summary_order"])

    resolution_value = sensor_details["logger_resolution"].dropna()
    resolution_text = f"{resolution_value.iloc[0]:.6g}" if len(resolution_value) else "추정 불가"
    r1, r2, r3 = st.columns(3)
    r1.metric("센서 기록 해상도 floor", resolution_text)
    r2.metric("Passivation", "0–1.5 s", "C₄F₈ duration mapping")
    r3.metric("Etch", "1.5–6.0 s", "SF₆ duration mapping")

    heatmap_data = sensor_details.pivot(
        index="phase_label_ko", columns="summary_label", values="practical_effect_signed"
    )
    summary_order = [item for item in [
        "Phase 평균", "Cycle 간 변동", "후반 10 − 초반 10", "Cycle당 선형 drift"
    ] if item in heatmap_data.columns]
    phase_order = [item for item in [
        "Passivation (C₄F₈, 0–1.5초)", "Etch (SF₆, 1.5–6초)"
    ] if item in heatmap_data.index]
    heatmap_data = heatmap_data.loc[phase_order, summary_order]
    bound = max(1.0, float(np.nanmax(np.abs(heatmap_data.to_numpy(dtype=float)))))
    fig = go.Figure(go.Heatmap(
        z=heatmap_data.to_numpy(dtype=float),
        x=heatmap_data.columns,
        y=heatmap_data.index,
        colorscale="RdBu_r",
        zmid=0,
        zmin=-bound,
        zmax=bound,
        colorbar={"title": "실질 효과"},
        text=np.round(heatmap_data.to_numpy(dtype=float), 2),
        texttemplate="%{text}",
        hovertemplate="%{y}<br>%{x}<br>실질 효과=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(height=310, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, width="stretch")

    phase_table = sensor_details[[
        "phase_label_ko", "summary_label", "observed_value", "reference_median",
        "signed_deviation_from_median", "hybrid_robust_scale", "practical_floor",
        "effective_scale", "practical_effect_signed", "feature_deviation_percentile",
    ]].rename(columns={
        "phase_label_ko": "Phase",
        "summary_label": "요약값",
        "observed_value": "관측값",
        "reference_median": "기준 중앙값",
        "signed_deviation_from_median": "차이",
        "hybrid_robust_scale": "분포 scale",
        "practical_floor": "해상도 floor",
        "effective_scale": "최종 분모",
        "practical_effect_signed": "실질 효과",
        "feature_deviation_percentile": "요약별 percentile",
    })
    with st.expander("Phase별 산정 근거 8행 보기", expanded=True):
        st.dataframe(phase_table, width="stretch", hide_index=True)
    st.info(
        "Phase 명칭은 원문 recipe의 1.5초 C₄F₈ / 4.5초 SF₆ 시간과 Gas4 상승점에 정렬한 6초 Cycle을 연결한 것입니다. "
        "공개 파일이 Gas4·Gas5의 실제 가스명을 따로 명시하지 않으므로 채널 실명은 추정하지 않습니다."
    )

with oes_tab:
    if wafer_id != "2024-07-09_02":
        st.info("현재 패키지에는 2024-07-09_02 한 장의 실제 OES prototype 특징만 포함됩니다.")
    spectrum = tables["oes_spectrum"]
    bands = tables["oes_bands"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    axes[0].plot(spectrum.wavelength_nm, spectrum.mean_intensity, color="#176B87", lw=.8)
    axes[0].set(title="2024-07-09_02 mean OES spectrum", xlabel="Wavelength (nm)", ylabel="Mean intensity")
    centers = .5 * (bands.wavelength_start_nm + bands.wavelength_end_nm)
    axes[1].bar(centers, bands.last10_minus_first10, width=8.5, color="#5D3FD3")
    axes[1].axhline(0, color="#333", lw=.8)
    axes[1].set(title="64-band last 10% − first 10% drift", xlabel="Band center (nm)")
    for axis in axes:
        axis.grid(alpha=.18)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("15,064 × 3,648 값을 chunk로 디코딩했으며 전체 decoded matrix는 저장하지 않았습니다.")
