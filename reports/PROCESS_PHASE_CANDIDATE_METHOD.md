# Phase·센서 해상도 기반 공정 이탈 후보 산정법

## 1. 왜 기존 robust z 순위를 바꿨는가

기존 표는 전체 88 WF에서 aggregate process feature별 중앙값과 robust scale을 구한 뒤 `|robust z|`가 큰 열 5개를 선택했습니다. 따라서 다음 문제가 있었습니다.

- 표준편차와 robust scale이 매우 작은 센서에서는 미세한 차이가 큰 수치가 될 수 있습니다.
- 동일한 센서의 `mean`, `std`, `drift`가 후보 5개 중 여러 자리를 차지할 수 있습니다.
- Conditioning regime과 Etch/Passivation Phase가 섞여 공정 맥락이 약했습니다.
- 큰 z는 통계적 유의성·신뢰도·인과성을 뜻하지 않는데 숫자가 그렇게 읽힐 위험이 있었습니다.

## 2. Phase 정의

원문은 한 BOSCH Cycle을 `SF₆ Etch 4.5초 + C₄F₈ Passivation 1.5초`로 설명합니다. 본 프로젝트는 반복되는 Gas4 rising edge에 6초 grid를 정렬하고 다음 시간 창을 사용합니다.

| Phase | Cycle 상대 시간 | 근거 |
|---|---:|---|
| Passivation | 0–1.5초 | 문서의 C₄F₈ 1.5초 구간과 정렬 |
| Etch | 1.5–6.0초 | 문서의 SF₆ 4.5초 구간과 정렬 |

이는 **시간 길이 기반 매핑**입니다. 공개 변수명이 `Gas4Flow`, `Gas5Flow`만 제공되므로 Gas4 또는 Gas5가 어느 가스인지 따로 단정하지 않습니다.

각 WF·센서·Phase에서 포함 가능한 Cycle만 사용해 다음 네 요약값을 만듭니다.

1. `phase_mean`: Phase별 Cycle 평균의 전체 평균
2. `cycle_to_cycle_std`: Phase별 Cycle 평균의 Cycle 간 표준편차
3. `last10_minus_first10`: 마지막 10 Cycle 평균 − 첫 10 Cycle 평균
4. `linear_drift_per_cycle`: Cycle 번호에 대한 선형 기울기

## 3. 비교 기준

선택 WF의 값 \(x_i\)는 자기 자신을 제외한 기준 집단과 비교합니다.

- 기본: 같은 `conditioning_code + conditioning_surface`
- 민감도 확인: 전체 측정 가능 88 WF

기준 중앙값을 \(m_{-i}\)라 하면 방향을 보존한 차이는 다음과 같습니다.

\[
d_i=x_i-m_{-i}
\]

## 4. 분포 scale과 센서 해상도 floor

기준 집단에서 다음 세 robust scale을 계산합니다.

\[
s_{MAD}=1.4826\,MAD, \qquad
s_{IQR}=\frac{Q_{75}-Q_{25}}{1.349}, \qquad
s_{90}=\frac{Q_{95}-Q_{05}}{3.2898}
\]

\[
s_{dist}=\max(s_{MAD},s_{IQR},s_{90})
\]

센서 해상도 \(r\)는 각 WF에서 decoded level의 최소 양의 간격을 구한 뒤 WF 간 중앙값으로 추정합니다. 이는 계측기 교정 불확도가 아니라 이 데이터에서 관측되는 **기록 단위**입니다.

- Phase 평균·Cycle 간 변동·후반−초반: \(s_{floor}=r\)
- Cycle당 drift: \(s_{floor}=r/N_{cycle}\)

최종 분모와 실질 효과는 다음과 같습니다.

\[
s_{effective}=\max(s_{dist},s_{floor}), \qquad
e_i=\frac{d_i}{s_{effective}}
\]

따라서 분포가 지나치게 좁더라도 한 기록 단위보다 작은 변화가 과도하게 확대되지 않습니다. 해상도를 추정할 수 없는 불변 센서는 상위 후보 순위에서 제외하되 Phase 원값은 보존합니다.

## 5. 센서별 하나의 후보와 empirical percentile

한 센서에는 `2 Phase × 4 요약값`이 있습니다. WF별 센서 대표 이탈은 다음 최댓값입니다.

\[
E_{i,sensor}=\max_{phase,summary}|e_i|
\]

이렇게 하면 동일 센서가 상위 5개를 중복 점유하지 않습니다. 대표 Phase와 대표 요약값은 최댓값을 만든 조합으로 함께 저장합니다.

마지막으로 같은 센서에서 88 WF의 \(E\)를 작은 순서로 정렬합니다.

\[
P_{i,sensor}=100\times\operatorname{rank}_{pct}(E_{i,sensor})
\]

- 95 이상이며 \(E\ge1\): 우선 검토
- 90 이상이며 \(E\ge1\): 관찰
- 그 외: 참고

이 percentile은 확률·p-value·신뢰구간이 아닙니다. 여러 조합 중 최댓값을 쓰므로 탐색용 우선순위로만 사용하며, 원인 확정에는 원시 trace, recipe log, 장비 상태, 반복 실험 또는 DOE가 필요합니다.

## 6. 산출물

- `data/processed/process_phase_profiles.csv.gz`: 모든 공정 그룹의 센서별 Passivation/Etch 요약
- `reports/tables/process_sensor_resolution.csv`: decoded 값에서 추정한 센서 기록 해상도
- `data/processed/process_phase_deviation_profiles.csv.gz`: WF·센서·Phase·요약값별 산정 근거
- `reports/tables/process_deviation_candidates.csv`: 기준 모드별 상위 5개 **서로 다른 센서**
- `app.py`: 센서 선택 → Phase별 실질 효과 heatmap → 8개 산정 근거 행 조회
