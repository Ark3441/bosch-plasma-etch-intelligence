# 7개 결과 지표별 이탈도 산정 방법

## 1. 바꾼 문제 정의

기존 방식은 여러 KPI에 가중치를 부여한 뒤 하나의 검토 점수로 합쳤습니다. 이 방식은 순위를 빠르게 만들 수 있지만, 다음 두 문제가 있습니다.

1. 서로 다른 물리 현상인 식각량과 공간 형상을 한 숫자에 섞습니다.
2. Selectivity와 평균 SiO₂ 식각처럼 강하게 연결된 지표가 중복 표처럼 반영될 수 있습니다.

따라서 수정본의 질문은 **“이 Wafer의 각 결과 지표가 적절한 기준 분포에서 얼마나 이탈했는가?”**입니다. 최종 산출물은 단일 점수가 아니라 7차원 프로파일입니다.

## 2. 평가 지표

| 계열 | 지표 | 의미 |
|---|---|---|
| 공간 형상 | Left−Right | 좌·우 평균 Si 식각 차이 |
| 공간 형상 | Top−Bottom | 상·하 평균 Si 식각 차이 |
| 공간 형상 | Center−Edge | 중앙·가장자리 평균 Si 식각 차이 |
| 공간 형상 | 균일도(CV) | Si 식각 표준편차 / 평균 × 100 |
| 식각량·재료 | 평균 Si 식각 | 89개 실측점의 평균 Si 식각량 |
| 식각량·재료 | 평균 SiO₂ 식각 | 89개 실측점의 평균 SiO₂ 식각량 |
| 식각량·재료 | Selectivity | 평균 Si 식각 / 평균 SiO₂ 식각 |

## 3. 기준 분포

두 가지 모드를 모두 계산합니다.

- `conditioning`: 같은 `conditioning_code + conditioning_surface`의 다른 Wafer와 비교합니다. 대시보드 기본값입니다.
- `global`: 전체 데이터의 다른 87개 Wafer와 비교합니다. 전체 분포에 대한 민감도 확인용입니다.

선택 Wafer는 기준 통계 계산에서 제외합니다(leave-one-out). 자기 값이 평균·중앙값·표준편차를 끌어당겨 이탈이 작아지는 것을 막기 위해서입니다.

## 4. 평균·중앙값 대비 편차

각 지표의 관측값을 \(x\), 기준 평균을 \(\bar{x}_{ref}\), 기준 중앙값을 \(m_{ref}\)라 하면 다음을 저장합니다.

\[
d_{mean}=x-\bar{x}_{ref}, \qquad d_{median}=x-m_{ref}
\]

부호는 공정 방향을 보존합니다. 예를 들어 Center−Edge가 음수이면 중앙보다 Edge의 식각이 더 크다는 뜻입니다.

## 5. 작은 표준편차에 대한 대응

일반 z는 비교용으로 남깁니다.

\[
z_{standard}=\frac{x-\bar{x}_{ref}}{s_{ref}}
\]

다만 표준편차가 매우 작거나 값이 양자화되어 있으면 z가 크게 부풀 수 있습니다. 이를 완화하기 위해 세 가지 robust scale을 계산합니다.

\[
s_{MAD}=1.4826\,MAD, \quad
s_{IQR}=\frac{Q_{75}-Q_{25}}{1.349}, \quad
s_{90}=\frac{Q_{95}-Q_{05}}{3.2898}
\]

그리고 가장 큰 값을 분모로 선택합니다.

\[
s_{hybrid}=\max(s_{MAD},s_{IQR},s_{90})
\]

\[
z_{hybrid}=\frac{x-m_{ref}}{s_{hybrid}}
\]

이는 z를 “신뢰도”로 바꾸는 방법이 아닙니다. 분산이 작을 때 단일 scale 추정치가 지나치게 민감해지는 것을 줄이는 안전장치입니다.

## 6. 화면에 표시하는 이탈 percentile

같은 지표·같은 기준 모드에서 모든 Wafer의 \(|z_{hybrid}|\)를 작은 순서로 정렬해 percentile을 계산합니다.

\[
P_i=100\times\operatorname{rank}_{pct}(|z_{hybrid,i}|)
\]

- 95 이상: 우선 검토
- 90 이상 95 미만: 관찰
- 90 미만: 일반 범위

이 값은 **기준 분포 대비 이탈 순위**입니다. 97.7 percentile은 “불량일 확률 97.7%” 또는 “97.7% 신뢰도”가 아닙니다.

## 7. 엔지니어 판단 순서

1. 7개 지표 중 95 이상인 항목을 찾습니다.
2. 공간 형상과 식각량·재료 중 어느 계열에서 나타났는지 구분합니다.
3. Selectivity–평균 SiO₂처럼 수식·상관으로 연결된 지표를 중복 증거로 세지 않습니다.
4. Wafer Map과 radial profile에서 실제 공간 패턴을 확인합니다.
5. Process cycle과 공정 이탈 후보를 확인합니다.
6. 장비 이상인지 공정 조건의 정상 효과인지 엔지니어가 최종 판정합니다.

## 8. 주요 산출물

- `data/processed/output_metric_deviation_profiles.csv`: 88 WF × 7 지표 × 2 기준 모드
- `data/processed/diagnostic_context.csv`: KPI·OOF 잔차·공정 이탈의 병합 정보(가중합 없음)
- `reports/figures/output_metric_deviation_top15.png`: 상위 Wafer의 7개 지표 heatmap
- `app.py`: 지표별 프로파일을 첫 탭에 둔 Streamlit 대시보드

결과 계측 지표는 규격 상·하한이나 최소 유의 변화량이 공개되지 않았으므로 hard-spec 위반으로 표시하지 않습니다. 공정 센서는 원시 decoded 값에서 기록 해상도를 확인할 수 있어 별도의 resolution floor를 적용했습니다.

## 9. 공정 센서 후보는 별도 기준을 사용

공정 후보는 이 문서의 7개 결과 지표와 다른 목적을 갖습니다. 31개 공통 센서를 Passivation(0–1.5초)과 Etch(1.5–6초)로 분리하고, 동일 Conditioning leave-one-out 비교에 센서 기록 해상도 floor를 추가합니다. 동일 센서의 여러 요약값 중 하나만 대표로 남겨 상위 5개가 중복 센서로 채워지는 문제도 막습니다.

자세한 산식과 한계는 `reports/PROCESS_PHASE_CANDIDATE_METHOD.md`를 참조합니다.
