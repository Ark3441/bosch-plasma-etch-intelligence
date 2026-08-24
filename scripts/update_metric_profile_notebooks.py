"""Update notebooks 04, 12 and 13 for the seven-metric profile revision."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


def replace_cell(notebook: dict, index: int, cell_type: str, source: str) -> None:
    cell = notebook["cells"][index]
    cell["cell_type"] = cell_type
    cell["source"] = dedent(source).strip() + "\n"
    if cell_type == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    else:
        cell.pop("outputs", None)
        cell.pop("execution_count", None)


def update_04(notebook: dict) -> None:
    replacements = {
        0: ("markdown", """
            # 04. 웨이퍼 단위 Spatial KPI: 단일 점수 대신 7개 결과 지표

            7,832개 좌표 행을 88개 웨이퍼 단위 KPI 테이블로 변환합니다. 서로 다른 물리 의미를 임의 가중합하지 않고 원래 지표를 보존합니다.
        """),
        1: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 먼저 생각하기: 왜 89개 좌표를 89개 학습 표본으로 쓰면 안 될까?

            한 웨이퍼의 89개 좌표는 서로 독립적인 제품 89개가 아니라 한 장의 공간 측정입니다. 따라서 모델과 진단의 기본 행은 웨이퍼 한 장이어야 합니다. 평균 식각량뿐 아니라 Center−Edge, Left−Right, Top−Bottom, CV를 함께 계산해야 공간 패턴을 잃지 않습니다.

            여기서는 KPI를 계산만 합니다. 이상 여부는 다음 단계에서 적절한 기준 분포와 비교해 지표마다 따로 평가합니다.
        """),
        3: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: 7,832행을 88행으로 집계하고 데이터 계보를 검증

            `compute_all_wafer_kpis()`는 `wafer_id`로 그룹화해 동일한 산식을 적용합니다. `merge(..., validate='many_to_one')`는 Lot 메타데이터가 한 Lot에 한 행인지 검증해 조용한 중복을 막습니다.
        """),
        4: ("code", """
            from bosch_etch.data import load_measurements_89, prepare_measurements_89, load_lot_status
            from bosch_etch.kpi import compute_all_wafer_kpis

            measurement89 = prepare_measurements_89(load_measurements_89())
            lots = load_lot_status()
            kpis = compute_all_wafer_kpis(measurement89)
            kpis = kpis.merge(lots, on='lot_number', how='left', validate='many_to_one')
            kpis.to_csv(PROCESSED_DIR / 'wafer_kpis.csv', index=False)

            weighted_columns = [column for column in kpis if 'priority_score' in column]
            assert not weighted_columns, weighted_columns
            print('KPI table shape:', kpis.shape)
            print('One row per wafer:', kpis.wafer_id.is_unique)
        """),
        5: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: 문제 정의가 바뀌면 출력 구조도 바뀌어야 한다

            기존에는 여러 KPI에 사람이 정한 가중치를 곱해 하나의 점수로 만들었습니다. 그러나 식각량과 공간 형상은 원인과 대응이 다르고, Selectivity는 평균 Si·SiO₂와 수식으로 연결됩니다. 합산하면 물리적 의미가 가려지고 상관된 지표가 중복 반영될 수 있습니다.

            수정본은 **Left−Right, Top−Bottom, Center−Edge, Selectivity, CV, 평균 Si, 평균 SiO₂**를 각각 남깁니다.
        """),
        6: ("code", """
            metric_columns = [
                'left_minus_right_si_um', 'top_minus_bottom_si_um',
                'center_minus_edge_si_um', 'selectivity_ratio_of_means',
                'cv_si_nonuniformity_pct', 'mean_si_etch_um', 'mean_oxide_etch_um',
            ]
            selected = kpis.loc[kpis.wafer_id == '2024-07-09_02', ['wafer_id'] + metric_columns]
            distribution = kpis[metric_columns].agg(['mean', 'median', 'std']).T
            print('Selected wafer')
            print(selected.to_string(index=False))
            print()
            print('Dataset location and scale')
            print(distribution.to_string())
        """),
        7: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: 분포가 좁다고 즉시 이상이라고 말할 수 없는 이유

            표준편차가 작으면 작은 차이도 큰 z-score가 됩니다. 또한 conditioning과 Lot가 섞인 전체 분포는 여러 공정 regime의 혼합일 수 있습니다. 이 단계에서는 분포의 모양과 조건별 차이를 먼저 확인하고, 12번 노트북에서 leave-one-out 기준과 보수적인 scale을 적용합니다.
        """),
        8: ("code", """
            titles = ['Left - Right', 'Top - Bottom', 'Center - Edge', 'Selectivity', 'Uniformity CV', 'Mean Si etch', 'Mean SiO2 etch']
            fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
            selected_row = selected.iloc[0]
            for ax, column, title in zip(axes.flat, metric_columns, titles):
                ax.hist(kpis[column], bins=12, color='#176B87', edgecolor='white')
                ax.axvline(selected_row[column], color='#E74646', linewidth=2, label='2024-07-09_02')
                ax.set_title(title); ax.grid(axis='y', alpha=.18)
            for ax in axes.flat[len(metric_columns):]: ax.axis('off')
            fig.savefig(FIGURE_DIR / 'wafer_kpi_distributions.png', dpi=180, bbox_inches='tight')
        """),
        9: ("markdown", """
            **이 노트북은 점수나 Fail label을 만들지 않습니다.** KPI 정의와 단위, 공간적 의미를 보존한 뒤 기준 분포 선택과 판정은 별도 단계에서 검증합니다.
        """),
        10: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 정리

            - 89개 위치 측정을 웨이퍼별 한 행으로 축약하되 공간 패턴을 보존했습니다.
            - 서로 다른 7개 결과 지표를 하나의 가중 점수로 합치지 않았습니다.
            - 평균과 중앙값, 분산을 확인했지만 아직 이를 불량 확률로 해석하지 않았습니다.

            면접에서는 “모델부터 적용한 것이 아니라, 어떤 정보가 합산 과정에서 사라지는지 검토해 문제를 7개 지표별 이탈 탐지로 다시 정의했다”고 설명할 수 있습니다.
        """),
    }
    for index, (kind, source) in replacements.items():
        replace_cell(notebook, index, kind, source)


def update_06(notebook: dict) -> None:
    replacements = {
        0: ("markdown", """
            # 06. BOSCH Cycle 검출과 Etch·Passivation Phase 연결

            기대 100회와 실제 관측 edge를 구분하고, 6초 Cycle 안의 1.5초 Passivation과 4.5초 Etch 시간 창을 검증합니다.
        """),
        1: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 먼저 생각하기: Phase 이름은 무엇을 근거로 붙일까?

            원문 recipe는 `100 × (SF₆ 4.5초 + C₄F₈ 1.5초)`를 명시합니다. 로그에서는 Gas4 rising edge가 6초마다 반복됩니다. 따라서 Gas4 edge에 Cycle 시작을 정렬한 뒤 **0–1.5초를 Passivation, 1.5–6초를 Etch**로 연결합니다.

            단, 공개 열 이름은 Gas4·Gas5일 뿐 실제 gas species를 밝히지 않습니다. 따라서 “Gas4=C₄F₈”라고 단정하지 않고 **시간 길이 기반 Phase 매핑**이라고 명시합니다.
        """),
        3: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 학습 해설: 100등분이 아니라 신호로 경계를 정렬한다

            Source RF의 긴 활성 구간을 찾고, Gas4 rising edge와 Pressure peak 간격으로 6초 주기를 확인합니다. 100-cycle grid를 Gas4 edge에 정렬하며 RF가 75% 미만만 겹치는 경계 Cycle은 특징에서 제외합니다. 기대 횟수, 관측 edge 수, 실제 포함 Cycle 수를 다른 열로 보존합니다.
        """),
        4: ("code", """
            qa = pd.read_csv(PROCESSED_DIR / 'process_cycle_qa.csv')
            phases = pd.read_csv(PROCESSED_DIR / 'process_phase_profiles.csv.gz')

            assert qa.wafer_id.nunique() == 96
            assert qa.estimated_period_s.eq(6.0).all()
            assert set(phases.phase_key) == {'passivation', 'etch'}
            assert not phases[['wafer_id', 'process_sensor', 'phase_key']].duplicated().any()
            print('Cycle QA:', qa.shape)
            print('Phase profile:', phases.shape)
            print('Phase windows:')
            print(phases[['phase_key', 'phase_label_ko', 'phase_start_s', 'phase_end_s', 'phase_mapping_basis']].drop_duplicates().to_string(index=False))
        """),
        5: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 학습 해설: 모든 파라미터를 두 Phase로 나눈다

            기존 Cycle 화면은 Gas4, Gas5, Pressure 등 핵심 신호만 시각화했습니다. 수정본은 31개 공통 센서 전체에 대해 Passivation과 Etch를 따로 요약합니다. 먼저 각 Cycle·Phase 안에서 평균을 구하고, 그 Cycle 평균들을 다시 집계하므로 샘플 수가 조금 많은 Cycle이 과도한 가중치를 받지 않습니다.
        """),
        6: ("code", """
            selected = phases.loc[phases.wafer_id.eq('2024-07-09_02')]
            example = selected.loc[selected.process_sensor.isin([
                'Gas4Flow', 'Gas5Flow', 'Pressure',
                'SourceRFLoadPower', 'PlatenRFLoadPower', 'PlatenDcBias',
            ]), [
                'process_sensor', 'phase_label_ko', 'cycles_included', 'phase_mean',
                'cycle_to_cycle_std', 'last10_minus_first10', 'linear_drift_per_cycle',
            ]]
            print(example.to_string(index=False))
        """),
        7: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 왜 Phase별 값을 봐야 하는가?

            전체 trace 평균은 한 센서가 Etch에서만 흔들렸는지, Passivation에서만 흔들렸는지 가립니다. 같은 평균이라도 한 Phase는 높고 다른 Phase는 낮아 서로 상쇄될 수 있습니다. Phase 분리는 모델 성능을 높이기 위한 장식이 아니라 **문제가 발생한 공정 동작 구간을 좁히는 진단 단위**입니다.
        """),
        8: ("code", """
            plot_data = selected.loc[
                selected.process_sensor.isin(['Gas4Flow', 'Gas5Flow', 'Pressure'])
            ].pivot(index='process_sensor', columns='phase_key', values='phase_mean')
            ax = plot_data[['passivation', 'etch']].plot.bar(
                figsize=(9, 4.8), color=['#E76F51', '#176B87']
            )
            ax.set(title='2024-07-09_02: phase mean by process parameter', ylabel='Native sensor unit', xlabel='')
            ax.legend(['Passivation 0–1.5 s', 'Etch 1.5–6 s'], frameon=False)
            ax.grid(axis='y', alpha=.18)
        """),
        9: ("markdown", """
            ## 결과 해석

            96개 공정 그룹 모두 6초 주기 QA를 통과했고, 6,212행의 `WF × 센서 × Phase` 표가 생성되었습니다. Phase 값은 공정 합격 판정이 아니라 다음 단계에서 동일 Conditioning의 다른 WF와 비교할 입력입니다.
        """),
        10: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 학습 정리

            - 기대 100회와 관측 전환 수를 구분했습니다.
            - Gas4 edge로 Cycle 위상을 정렬했습니다.
            - 문서의 1.5초/4.5초 길이로 Passivation/Etch를 연결했습니다.
            - 공개되지 않은 Gas 채널의 species는 추정하지 않았습니다.
            - 31개 공통 파라미터의 두 Phase 값을 모두 후속 진단에 보존했습니다.
        """),
    }
    for index, (kind, source) in replacements.items():
        replace_cell(notebook, index, kind, source)


def update_07(notebook: dict) -> None:
    replacements = {
        0: ("markdown", """
            # 07. Phase별 Cycle 안정성·Drift와 센서 해상도

            Passivation과 Etch 각각에서 평균·Cycle 간 변동·초후반 변화·drift를 만들고, 센서 기록 해상도보다 작은 차이를 과대평가하지 않도록 준비합니다.
        """),
        1: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 먼저 생각하기: 표준편차가 작으면 모두 좋은가?

            안정적인 set-point 센서는 WF 간 분산이 매우 작습니다. 이때 분산만 분모로 쓰면 logger의 한 digit보다 작은 평균 차이도 큰 z가 됩니다. 따라서 분포 scale과 별개로 원시 decoded level에서 보이는 최소 기록 단위를 구해야 합니다.
        """),
        3: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 학습 해설: Phase마다 네 질문을 던진다

            `phase_mean`은 운전 수준, `cycle_to_cycle_std`는 반복 안정성, `last10_minus_first10`은 공정 전후 변화, `linear_drift_per_cycle`은 서서히 변한 방향을 나타냅니다. 서로 의미가 달라 합산하지 않고 12번 노트북까지 원형을 보존합니다.
        """),
        4: ("code", """
            phase_profiles = pd.read_csv(PROCESSED_DIR / 'process_phase_profiles.csv.gz')
            resolutions = pd.read_csv(TABLE_DIR / 'process_sensor_resolution.csv')
            common_resolution = resolutions.loc[
                resolutions.group_count.eq(resolutions.total_process_groups)
            ]
            print('Phase profile:', phase_profiles.shape)
            print('Common sensors:', len(common_resolution))
            print(common_resolution[[
                'process_sensor', 'groups_with_observed_steps', 'logger_resolution',
                'resolution_available'
            ]].to_string(index=False))
        """),
        5: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 기록 해상도는 어떻게 추정했는가?

            각 WF·센서에서 decoded 고유값을 정렬해 **최소 양의 간격**을 구하고, 그 간격의 WF 간 중앙값을 사용합니다. 예를 들어 Gas7Flow는 약 0.01, Heater1Temp는 약 0.1 단위입니다. 이는 교정 정확도나 센서 오차가 아니라 이 파일에서 확인되는 practical-change floor입니다.
        """),
        6: ("code", """
            examples = common_resolution.loc[
                common_resolution.process_sensor.isin(['Gas7Flow', 'Heater1Temp', 'Pressure'])
            ]
            print(examples[['process_sensor', 'logger_resolution', 'resolution_method']].to_string(index=False))

            selected = phase_profiles.loc[
                phase_profiles.wafer_id.eq('2024-07-05_02') &
                phase_profiles.process_sensor.isin(['Gas7Flow', 'Heater1Temp'])
            ]
            print()
            print(selected[[
                'process_sensor', 'phase_label_ko', 'phase_mean', 'cycle_to_cycle_std',
                'last10_minus_first10', 'linear_drift_per_cycle'
            ]].to_string(index=False))
        """),
        7: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 후보 순위에서 중복을 어떻게 막는가?

            한 센서는 `2 Phase × 4 요약값`을 갖습니다. 먼저 각 값의 차이를 `max(robust 분포 scale, 해상도 floor)`로 나눕니다. 그중 절댓값이 가장 큰 조합만 센서 대표값으로 채택하고, 센서별 empirical percentile을 계산합니다. 따라서 Gas7Flow의 평균·표준편차·drift가 후보 5칸을 중복 점유하지 않습니다.
        """),
        8: ("code", """
            candidates = pd.read_csv(TABLE_DIR / 'process_deviation_candidates.csv')
            selected_candidates = candidates.loc[
                candidates.wafer_id.eq('2024-07-05_02') &
                candidates.reference_scope.eq('conditioning')
            ].sort_values('rank')
            print(selected_candidates[[
                'rank', 'process_sensor', 'phase_label_ko', 'summary_label',
                'observed_value', 'reference_median', 'logger_resolution',
                'practical_effect_signed', 'deviation_percentile', 'status'
            ]].to_string(index=False))
        """),
        9: ("markdown", """
            ## 관측된 개선

            기존 예시에서는 Gas7Flow가 기울기·초후반 변화·표준편차로 3개 행을 차지하고 Heater1Temp의 0.1 단위 양자화가 큰 z로 보였습니다. 수정본은 Gas7Flow를 한 행으로 통합하고 Heater 변화가 한 기록 단위보다 작은 경우 실질 효과를 낮춥니다. 큰 효과가 남더라도 최종 화면은 확률이 아니라 같은 센서 내 상대 percentile을 표시합니다.
        """),
        10: ("markdown", """
            <!-- learning-guide:v3 -->
            ## 학습 정리

            - Phase마다 운전 수준·반복 안정성·초후반 변화·drift를 분리했습니다.
            - 분포가 좁을 때 센서 해상도 floor를 추가했습니다.
            - 동일 센서는 후보 표에 한 번만 남겼습니다.
            - percentile은 신뢰도가 아닌 탐색 순위입니다.
            - 후보가 커도 recipe log·장비 상태·추가 DOE 없이는 원인으로 확정하지 않습니다.
        """),
    }
    for index, (kind, source) in replacements.items():
        replace_cell(notebook, index, kind, source)


def update_12(notebook: dict) -> None:
    replacements = {
        0: ("markdown", """
            # 12. 7개 결과 지표별 이탈도와 공정 후보 진단

            단일 가중 점수를 버리고, 각 결과 지표가 적절한 기준 분포의 평균·중앙값에서 얼마나 벗어났는지 따로 검증합니다.
        """),
        1: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 먼저 생각하기: 무엇을 하나의 숫자로 합치면 안 되는가?

            평균 Si 식각량, 균일도, 방향성은 물리적 의미와 대응 방법이 다릅니다. Selectivity와 평균 SiO₂처럼 강하게 연결된 지표를 합산하면 같은 현상을 두 번 센 것처럼 보일 수도 있습니다.

            따라서 질문을 “종합 점수가 높은가?”에서 **“어느 지표가, 어느 방향으로, 어떤 기준에서 이탈했는가?”**로 바꿉니다.
        """),
        3: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: leave-one-out 기준과 두 가지 비교 모드

            기본 모드는 같은 `conditioning_code + surface`의 다른 웨이퍼입니다. 전체 88 WF 비교도 민감도 확인용으로 계산합니다. 두 경우 모두 선택 웨이퍼를 기준 통계에서 빼 자기 값이 평균과 분산을 끌어당기는 것을 막습니다.
        """),
        4: ("code", """
            from bosch_etch.diagnostics import build_output_metric_deviation_profiles

            kpis = pd.read_csv(PROCESSED_DIR / 'wafer_kpis.csv')
            profiles = build_output_metric_deviation_profiles(kpis)
            profiles.to_csv(PROCESSED_DIR / 'output_metric_deviation_profiles.csv', index=False)

            selected = profiles.loc[
                profiles.wafer_id.eq('2024-07-09_02') &
                profiles.reference_scope.eq('conditioning')
            ].sort_values('metric_order')
            columns = [
                'metric_label', 'observed_value', 'reference_n', 'reference_mean',
                'reference_median', 'signed_deviation_from_median',
                'standard_z', 'hybrid_robust_z', 'deviation_percentile', 'status',
            ]
            print('Profile rows:', profiles.shape)
            print(selected[columns].to_string(index=False))
        """),
        5: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: 결과 지표와 공정 센서의 기준을 구분한다

            7개 결과 지표는 계측 규격이 공개되지 않아 `1.4826×MAD`, `IQR/1.349`, `(P95−P05)/3.2898` 중 큰 scale과 상대 percentile을 함께 봅니다. 반면 공정 센서는 원시 decoded level에서 실제 기록 간격을 확인할 수 있으므로 **센서 해상도 floor**를 추가합니다.

            즉 “모든 값에 같은 z 공식”을 적용하지 않고, 데이터가 제공하는 계측 정보를 어디까지 쓸 수 있는지에 따라 진단 기준을 달리합니다.
        """),
        6: ("code", """
            global_profiles = profiles.loc[profiles.reference_scope.eq('global')]
            scale_check = global_profiles.groupby('metric_label').agg(
                dataset_std=('reference_std', 'median'),
                median_hybrid_scale=('hybrid_robust_scale', 'median'),
                max_abs_standard_z=('standard_z', lambda s: s.abs().max()),
                max_abs_hybrid_z=('hybrid_robust_z', lambda s: s.abs().max()),
            )
            print(scale_check.to_string())

            output_columns = [
                'left_minus_right_si_um', 'top_minus_bottom_si_um',
                'center_minus_edge_si_um', 'selectivity_ratio_of_means',
                'cv_si_nonuniformity_pct', 'mean_si_etch_um', 'mean_oxide_etch_um',
            ]
            correlations = kpis[output_columns].corr(method='pearson')
            print()
            print('Key dependencies')
            print('Selectivity vs mean SiO2:', correlations.loc['selectivity_ratio_of_means', 'mean_oxide_etch_um'])
            print('Center-Edge vs mean Si:', correlations.loc['center_minus_edge_si_um', 'mean_si_etch_um'])
            print('Center-Edge vs CV:', correlations.loc['center_minus_edge_si_um', 'cv_si_nonuniformity_pct'])
        """),
        7: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: percentile을 확률로 부르지 않는다

            `97.7 percentile`은 같은 지표의 상대 이탈 순위가 높다는 뜻입니다. 불량일 확률 97.7%나 통계적 신뢰도 97.7%가 아닙니다. 95 이상은 자동 제거가 아니라 원시 trace와 Wafer Map을 먼저 볼 엔지니어 검토 표시입니다.
        """),
        8: ("code", """
            plot_data = selected.sort_values('deviation_percentile')
            label_map = {
                'left_minus_right_si_um': 'Left - Right',
                'top_minus_bottom_si_um': 'Top - Bottom',
                'center_minus_edge_si_um': 'Center - Edge',
                'selectivity_ratio_of_means': 'Selectivity',
                'cv_si_nonuniformity_pct': 'Uniformity (CV)',
                'mean_si_etch_um': 'Mean Si etch',
                'mean_oxide_etch_um': 'Mean SiO2 etch',
            }
            plot_data = plot_data.assign(plot_label=plot_data.metric_key.map(label_map))
            colors = np.where(plot_data.deviation_percentile >= 95, '#E74646', '#176B87')
            fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
            ax.barh(plot_data.plot_label, plot_data.deviation_percentile, color=colors)
            ax.axvline(95, color='#E74646', linestyle='--', linewidth=1.3)
            ax.set(xlim=(0, 102), xlabel='Deviation percentile', title='Seven-metric profile: 2024-07-09_02')
            ax.grid(axis='x', alpha=.18)

            candidates = pd.read_csv(TABLE_DIR / 'process_deviation_candidates.csv')
            phase_deviations = pd.read_csv(PROCESSED_DIR / 'process_phase_deviation_profiles.csv.gz')
            selected_candidates = candidates.loc[
                candidates.wafer_id.eq('2024-07-09_02') &
                candidates.reference_scope.eq('conditioning')
            ].sort_values('rank')
            print(selected_candidates[[
                'rank', 'process_sensor', 'phase_label_ko', 'summary_label',
                'observed_value', 'reference_median', 'logger_resolution',
                'hybrid_robust_scale', 'practical_floor', 'effective_scale',
                'practical_effect_signed', 'deviation_percentile', 'status'
            ]].to_string(index=False))
        """),
        9: ("markdown", """
            공정 후보는 `동일 Conditioning leave-one-out → Passivation/Etch 분리 → robust scale과 센서 해상도 중 큰 분모 → 센서별 대표 조합 한 개 → 센서 내 empirical percentile` 순서로 만듭니다. 이는 결과 프로파일을 확인한 뒤 살펴볼 **후속 점검 순서**이며, 큰 값도 Lot 교란과 다중 탐색이 있으므로 인과 원인으로 확정하지 않습니다.
        """),
        10: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 정리: 숫자 하나보다 판단 가능한 근거 구조

            - 동일 conditioning과 전체 분포를 분리했습니다.
            - 선택 웨이퍼를 자기 기준에서 제외했습니다.
            - 공정 센서에는 작은 표준편차의 영향을 막는 logger 해상도 floor를 추가했습니다.
            - 7개 지표의 방향·크기·percentile을 보존했습니다.
            - 상관된 지표는 독립 증거처럼 합산하지 않았습니다.
            - 공정 센서는 Passivation/Etch를 분리하고 센서당 한 번만 후보에 남겼습니다.
            - 후보는 자동 원인 확정이 아니라 엔지니어의 다음 확인 항목으로 남겼습니다.
        """),
    }
    for index, (kind, source) in replacements.items():
        replace_cell(notebook, index, kind, source)


def update_13(notebook: dict) -> None:
    replacements = {
        0: ("markdown", """
            # 13. 대시보드 인계와 재현 체크리스트

            첫 화면에 **BOSCH Plasma Etch Process Intelligence** 프로젝트명을 표시하고, 단일 점수 대신 7개 지표별 이탈도 프로파일을 기본 탭으로 제공합니다.
        """),
        1: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 먼저 생각하기: 화면이 계산 결과와 같은가?

            대시보드는 그림 모음이 아니라 검증된 산출물의 창구입니다. 대표 KPI, 1,232행 프로파일, 기준 WF 수, 앱 입력 파일이 기대값과 일치하는지 먼저 회귀 테스트합니다.
        """),
        3: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: KPI와 진단 프로파일을 별도로 검증

            KPI 회귀 테스트는 측정 산식이 바뀌지 않았음을 보장합니다. 프로파일 검증은 88 WF × 7 지표 × 2 기준 모드가 중복 없이 생성됐는지 확인합니다. 두 검증을 분리해야 화면 변경이 원 계산을 조용히 바꾸지 않습니다.
        """),
        4: ("code", """
            kpis = pd.read_csv(PROCESSED_DIR / 'wafer_kpis.csv')
            profiles = pd.read_csv(PROCESSED_DIR / 'output_metric_deviation_profiles.csv')
            selected = kpis.loc[kpis.wafer_id == '2024-07-09_02'].iloc[0]
            checks = {
                'mean_si_etch_um': 43.90555393258427,
                'mean_oxide_etch_um': 0.6032920311348315,
                'selectivity_ratio_of_means': 72.77661839821597,
                'center_minus_edge_si_um': -4.621143181818184,
                'left_minus_right_si_um': 0.46992051282052927,
                'top_minus_bottom_si_um': -1.2312615384615313,
            }
            for key, expected in checks.items():
                actual = float(selected[key])
                assert abs(actual - expected) < 1e-9, (key, actual, expected)
            assert profiles.shape[0] == 88 * 7 * 2
            assert profiles[['wafer_id', 'metric_key', 'reference_scope']].duplicated().sum() == 0
            assert profiles.deviation_percentile.between(0, 100).all()
            print('KPI regression: PASS')
            print('Metric profile integrity: PASS', profiles.shape)
        """),
        5: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: 대시보드 입력의 데이터 계보

            앱은 화면에서 가중치나 순위를 다시 계산하지 않고 검증된 CSV를 읽습니다. `output_metric_deviation_profiles.csv`는 결과 진단, `process_phase_deviation_profiles.csv.gz`는 Phase별 산정 근거, `process_deviation_candidates.csv`는 센서별 후보 순위의 단일 출처입니다.
        """),
        6: ("code", """
            outputs = [
                PROCESSED_DIR / 'output_metric_deviation_profiles.csv',
                PROCESSED_DIR / 'diagnostic_context.csv',
                PROCESSED_DIR / 'process_cycle_qa.csv',
                PROCESSED_DIR / 'process_phase_profiles.csv.gz',
                PROCESSED_DIR / 'process_phase_deviation_profiles.csv.gz',
                TABLE_DIR / 'process_sensor_resolution.csv',
                TABLE_DIR / 'process_deviation_candidates.csv',
                TABLE_DIR / 'model_feature_set_comparison.csv',
                TABLE_DIR / 'oes_prototype_validation.json',
                FIGURE_DIR / 'output_metric_deviation_top15.png',
                PROJECT_ROOT / 'app.py',
            ]
            for path in outputs:
                assert path.exists(), path
                print(path.relative_to(PROJECT_ROOT), 'bytes=', path.stat().st_size)
        """),
        7: ("markdown", """
            <!-- learning-guide:v2 -->
            ## 학습 해설: 사용자가 화면에서 따라갈 판단 순서

            대시보드는 프로젝트명 → 선택 WF와 기준 집단 → 7개 지표 카드 → Wafer Map → Process cycle → 센서별 공정 후보 → 선택 센서의 Passivation/Etch heatmap 순으로 읽습니다. 95 이상 표시는 자동 Fail이 아니라 다음 확인 순서를 제시합니다.
        """),
        8: ("markdown", """
            ## 로컬 실행

            ```bash
            python -m pip install -r requirements.txt
            python scripts/run_full_pipeline.py --skip-oes
            streamlit run app.py
            ```

            대시보드만 확인할 때는 포함된 가공 결과를 사용하므로 `streamlit run app.py`만 실행해도 됩니다.
        """),
        9: ("markdown", """
            <!-- learning-guide:v2 -->
            ## GitHub 아카이빙 체크리스트

            - 프로젝트명과 문제 정의를 README 첫 부분에 명시
            - `DATA_ATTRIBUTION.md`와 Zenodo DOI 유지
            - `.venv`, `data/raw/Day_*.nc`, `models/*.joblib` 제외
            - `output_metric_deviation_profiles.csv`와 방법론 문서 포함
            - `process_phase_profiles.csv.gz`와 센서 해상도 표 포함
            - 13개 노트북의 실행 상태 PASS 확인
            - percentile을 신뢰도·불량확률로 표현하지 않기
        """),
    }
    for index, (kind, source) in replacements.items():
        replace_cell(notebook, index, kind, source)


def main() -> None:
    updates = {
        "04_spatial_kpi_engineering.ipynb": update_04,
        "06_cycle_segmentation.ipynb": update_06,
        "07_process_cycle_feature_engineering.ipynb": update_07,
        "12_anomaly_root_cause.ipynb": update_12,
        "13_dashboard_handoff.ipynb": update_13,
    }
    for filename, updater in updates.items():
        path = NOTEBOOK_DIR / filename
        notebook = json.loads(path.read_text(encoding="utf-8"))
        updater(notebook)
        notebook.setdefault("metadata", {})["metric_profile_revision"] = "v3_phase_resolution"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
        print("updated", path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
