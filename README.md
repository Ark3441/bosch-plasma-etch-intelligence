# BOSCH Plasma Etch Process Intelligence

**7개 결과 지표별 이탈도·OES·장비 시계열 기반 Wafer Process Diagnosis**

Zenodo의 공개 BOSCH 플라즈마 식각 실험 데이터를 사용한 재현 가능한 분석 프로젝트입니다. Wafer Map을 보여주는 데서 끝나지 않고, 원본 검증 → Cycle 분리 → OES chunk 디코딩 → Lot 단위 모델 검증 → **7개 결과 지표의 개별 이탈도** → 공정 후보 → 대시보드까지 연결합니다.

## 데이터 출처와 범위

- Sayyed et al., *A Multi-Model Dataset for BOSCH Plasma-Etching: Optical Emission Spectra, Process Parameters, and Wafer Measurements for Data-Driven Plasma Modeling*
- DOI: https://doi.org/10.5281/zenodo.17122442
- License: CC BY 4.0
- 장비/recipe: 200 mm wafer, 1 s ignition, 100 × (SF₆ 4.5 s + C₄F₈ 1.5 s)

이 데이터는 연구용 실험 데이터입니다. 본 프로젝트의 percentile·모델·95 이상 플래그는 통계적 신뢰확률이나 양산 불량 확률, 자동 합격/불합격 판정이 아닙니다.

## 완료된 분석

| 단계 | 결과 |
|---|---|
| 원본 검증 | 핵심 8개 파일 크기·MD5 검증, 원본 불변 보존 |
| 측정 품질 | 89-point 7,832행·88 wafer, 9-point 식별자 누락 9행 격리 |
| Spatial KPI | 평균 식각, 균일도, Center−Edge, LR/TB를 Wafer 단위로 계산 |
| Process | 96개 그룹 디코딩; 86개는 31변수, 2024-07-02의 10개는 44변수 |
| Cycle | 전 그룹 주기 6.0 s; Gas4 edge 98–99개, Pressure peak 99–100개 |
| Cycle·Phase 특징 | 100-cycle 기준 grid, 부분 RF 경계 제외, 31개 공통 센서의 Passivation/Etch별 drift·안정성 |
| OES prototype | `2024-07-09_02`의 15,064 × 3,648 값을 chunk 디코딩 |
| 모델 | 88 wafer·10 lot, nested GroupKFold OOF benchmark |
| 결과 진단 | 7개 지표를 가중합하지 않고 동일 Conditioning/전체 기준 이탈도로 각각 평가 |
| 공정 탐색 | 동일 Conditioning·센서 해상도·Phase를 반영해 센서별 상위 후보를 제시(원인 확정 아님) |
| UI | 프로젝트명을 첫 화면에 표시한 로컬 Streamlit 대시보드 |

## 핵심 결과

### 기준 웨이퍼 `2024-07-09_02`

| 지표 | 검증값 |
|---|---:|
| 평균 Si 식각 | 43.905554 μm |
| 평균 SiO₂ 식각 | 0.603292 μm |
| Selectivity | 72.776618 |
| CV 비균일도 | 8.200% |
| Range 비균일도 | 14.600% |
| Center−Edge | −4.621143 μm |
| Left−Right | +0.469921 μm |
| Top−Bottom | −1.231262 μm |

친구 화면의 `균일도 12.74%`는 공개 데이터의 고유 열이 아니라 별도 사용자 산식입니다. 이 프로젝트는 산식이 다른 값을 섞지 않고 CV와 Range를 함께 표시합니다.

### 7개 결과 지표별 이탈도

하나의 가중 점수는 어떤 물리 현상이 문제인지 가릴 수 있고, 상관된 지표를 중복 반영할 수 있습니다. 따라서 다음 지표를 각각 보존합니다.

- 공간 형상: Left−Right, Top−Bottom, Center−Edge, 균일도(CV)
- 식각량·재료: 평균 Si 식각, 평균 SiO₂ 식각, Selectivity

각 Wafer는 자기 자신을 제외한 기준 분포와 비교합니다. 기본 화면은 같은 `Conditioning code + surface`의 다른 Wafer를 사용하고, 전체 88 WF 비교는 민감도 확인용으로 제공합니다. 평균·중앙값 대비 편차, 일반 z, 보수적 z, 절대 이탈 percentile을 함께 저장합니다.

표준편차가 작은 데이터에서 z가 과도하게 커질 수 있으므로 보수적 z의 분모는 `1.4826×MAD`, `IQR/1.349`, `(P95−P05)/3.2898` 중 가장 큰 값을 사용합니다. 최종 화면은 z 자체를 확률처럼 쓰지 않고, 지표별 절대 이탈의 상대 순위인 percentile을 중심으로 보여줍니다. Selectivity와 평균 SiO₂처럼 강하게 연결된 지표는 서로 독립적인 두 표로 합산하지 않습니다.

### Lot-group OOF 모델

Cycle 추가 모델의 최적 OOF 결과입니다.

| 목표 | 최적 모델 | OOF MAE | OOF R² | 중앙값 baseline 대비 MAE 개선 |
|---|---|---:|---:|---:|
| 평균 Si 식각 | Ridge | 0.133 μm | 0.748 | 61.6% |
| CV 비균일도 | Random Forest | 0.091 %p | 0.465 | 34.0% |
| Center−Edge | Ridge | 0.095 μm | 0.623 | 39.1% |
| Selectivity | Ridge | 2.933 | 0.389 | 17.2% |

Aggregate-only 대비 Cycle 특징은 평균 Si 식각 MAE를 약 20.8%, Center−Edge를 약 10.7% 줄였습니다. Selectivity는 거의 개선되지 않았습니다.

### Cycle 품질 관측

- 모든 96개 공정 그룹의 추정 주기: 정확히 6.0 s
- Gas4 rising edge: 93개 그룹에서 99개, 3개 그룹에서 98개
- Pressure peak: 72개 그룹에서 100개, 24개 그룹에서 99개
- 특징 계산에 포함된 RF-active cycle: 98개 3그룹, 99개 83그룹, 100개 10그룹

문서의 `100 cycles`와 로그에서 관측된 edge/peak 수는 다른 개념입니다. 100개로 강제 분할한 뒤 경계의 비활성 구간을 정상 cycle처럼 평균하지 않습니다.

### 공정 후보: z-score 단독 순위에서 Phase·해상도 기반 순위로 개선

이전 후보 표는 각 aggregate feature의 robust z 절댓값을 정렬했습니다. 이 방식은 동일한 `Gas7Flow`가 평균·표준편차·기울기로 여러 번 등장할 수 있고, 분포가 매우 좁거나 값이 양자화된 센서는 작은 차이도 크게 보일 수 있었습니다.

수정본은 다음 순서로 후보를 계산합니다.

1. 공개 recipe의 6초 Cycle을 Gas4 rising edge에 정렬한 뒤 `0–1.5초=C₄F₈ Passivation`, `1.5–6초=SF₆ Etch` 시간 창으로 나눕니다. 이는 문서의 시간 길이에 근거한 Phase 매핑이며 Gas4·Gas5의 실제 가스명을 임의로 확정하지 않습니다.
2. 모든 공통 센서에 대해 Phase 평균, Cycle 간 변동, 후반10−초반10, Cycle당 drift를 계산합니다.
3. 선택 WF를 제외하고 같은 Conditioning의 다른 WF와 비교합니다. 전체 88 WF 기준은 민감도 확인용으로 별도 저장합니다.
4. 원시 decoded level에서 센서별 기록 해상도를 추정합니다. 최종 분모는 `robust 분포 scale`과 `실질 변화 floor` 중 큰 값입니다.
5. 센서 하나에서 2 Phase × 4 요약값을 비교하되, 가장 큰 값을 그 센서의 대표값으로 삼아 **센서당 한 번만** 후보 표에 넣습니다.
6. 같은 센서 안에서 88 WF의 대표 이탈 크기 순위를 percentile로 바꿔 상위 5개 센서를 제시합니다.

기록 해상도는 `각 WF의 최소 양의 decoded step → WF 간 중앙값`으로 추정한 실질 변화 floor입니다. 교정 정확도나 통계적 표준오차가 아닙니다. `deviation_percentile=96.6` 역시 신뢰도 96.6%나 불량확률이 아니라 같은 센서 내 상대 순위입니다. 상세 산식은 `reports/PROCESS_PHASE_CANDIDATE_METHOD.md`에 정리했습니다.

### 실제 OES prototype

`2024-07-09_02` 한 장에 대해 다음을 실제 추출했습니다.

- 15,064 time samples × 3,648 wavelengths
- 185.891–883.967 nm
- 기록 길이 약 658.812 s, 중앙 sampling interval 약 0.04059 s
- 평균 spectrum, 64개 연속 band의 평균·표준편차·last10−first10 drift
- 전체 decoded matrix는 저장하지 않음

강한 파장을 임의 원자/분자 emission line으로 명명하지 않습니다. species assignment에는 별도 장비 보정과 authoritative spectral line 검증이 필요합니다.

## 폴더 구조

```text
bosch_plasma_etch_intelligence/
├─ app.py                         # 로컬 Streamlit 대시보드
├─ data/
│  ├─ raw/                        # 변경하지 않는 Zenodo 원본
│  └─ processed/                  # 측정·Cycle·OES·모델/7개 지표 프로파일
├─ notebooks/                     # 01~13 실행 검증된 Jupyter 노트북
├─ src/bosch_etch/
│  ├─ cycles.py                   # 100-cycle 기준 grid와 QA
│  ├─ oes.py                      # chunk OES 디코딩
│  ├─ modeling.py                 # nested Lot-group CV
│  └─ diagnostics.py              # 지표별 leave-one-out 이탈도·공정 후보
├─ scripts/                       # 다운로드·전체 실행·노트북 생성
├─ models/                        # 전체 학습 demonstration 모델
└─ reports/
   ├─ figures/
   └─ tables/                     # 모든 QA·성능·센서 해상도·검증 표
```

## 빠른 실행

Windows PowerShell/Anaconda Prompt 또는 macOS/Linux 터미널에서 프로젝트 폴더로 이동합니다.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_full_pipeline.py --skip-oes
streamlit run app.py
```

핵심 원본과 가공 결과가 포함되어 있으므로 바로 대시보드를 열 수 있습니다.

## OES 확장 실행

OES 일별 파일 10개의 합계는 약 7.36 GiB입니다. 대용량 원본은 Git/ZIP에서 제외됩니다.

```bash
# 한 날짜만
python scripts/download_core_data.py --oes-day 2024-07-09
python scripts/run_oes_pipeline.py

# 전 날짜
python scripts/download_core_data.py --all-oes
python scripts/run_oes_pipeline.py
```

`run_oes_pipeline.py`는 decoded time×3,648 행렬을 저장하지 않고 다음만 남깁니다.

- `oes_features_binned.csv.gz`
- `oes_mean_spectra.npz`
- `oes_eda_pca_scores.csv`

예측용 PCA는 위 EDA PCA 파일을 그대로 쓰지 않고 각 교차검증 학습 fold 안에서 다시 적합해야 합니다.

## 노트북 순서

| 번호 | 파일 | 핵심 질문 |
|---:|---|---|
| 01 | `01_data_inventory.ipynb` | 파일과 키가 정확히 연결되는가? |
| 02 | `02_measurement_cleaning.ipynb` | 원 결측·식별자 문제를 보존했는가? |
| 03 | `03_wafer_map_eda.ipynb` | 공간 패턴과 기준 화면 수치가 재현되는가? |
| 04 | `04_spatial_kpi_engineering.ipynb` | 88 wafer KPI를 왜 하나의 점수로 합치지 않는가? |
| 05 | `05_process_data_decoding.ipynb` | Process schema 변화가 있는가? |
| 06 | `06_cycle_segmentation.ipynb` | 기대 100회와 관측 edge를 어떻게 구분하는가? |
| 07 | `07_process_cycle_feature_engineering.ipynb` | 반복 안정성과 drift를 어떻게 요약하는가? |
| 08 | `08_oes_decoding.ipynb` | 7.36 GiB OES를 안전하게 어떻게 푸는가? |
| 09 | `09_oes_feature_engineering.ipynb` | spectrum과 band drift를 어떻게 특징화하는가? |
| 10 | `10_modeling_table.ipynb` | 좌표/lot 누수를 어떻게 방지하는가? |
| 11 | `11_model_training.ipynb` | baseline 대비 실제 OOF 개선이 있는가? |
| 12 | `12_anomaly_root_cause.ipynb` | 7개 지표의 이탈을 어떻게 각각 검증하는가? |
| 13 | `13_dashboard_handoff.ipynb` | 화면과 결과를 어떻게 재현하는가? |

## 분석 원칙

1. 원본은 수정하지 않고 `processed`에 사본·파생 열을 만듭니다.
2. 89개 좌표를 독립 학습 표본으로 취급하지 않습니다.
3. 같은 Lot를 train/test에 섞지 않습니다.
4. 보간된 Wafer Map 픽셀을 학습에 쓰지 않습니다.
5. Process/OES scaler·PCA·feature selection은 학습 fold 안에서만 fit합니다.
6. 상관·공정 이탈은 인과 root cause 증거가 아닙니다.
7. conditioning 효과는 추가 DOE 없이 인과효과로 주장하지 않습니다.
8. 서로 다른 물리 의미의 지표를 임의 가중합하지 않고 원래 프로파일을 보존합니다.
9. 이탈 percentile은 상대적 검토 순위이지 신뢰도나 불량확률이 아닙니다.
10. Phase 후보는 센서 해상도 floor를 넘겨도 인과 원인이 아니며 recipe log·장비 상태·추가 DOE로 확인합니다.

## V2: 공정 모니터링·진단 확장

기존 01~13과 결과를 보존한 별도 확장입니다. 14~23 노트북에 SPC, Phase별 FDC,
명목 cycle별 Early VM, 선형 SHAP·잔차, OES 비교 경로, 공간 진단, RCA, coded DOE,
SQLite 가상 MES 및 별도 Streamlit 대시보드를 추가했습니다.

```bash
python scripts/run_v2.py
python scripts/validate_v2.py
streamlit run app_v2.py
```

[실행 결과와 실패·한계](reports/V2_VALIDATION.md) · [방법·재현·PDF 반영](reports/V2_METHODS.md)

88 wafer/10 Lot의 실제 실행 결과를 제공합니다. OES 다중 Lot 비교는 코드 경로만 구현되었으며
이번 검증에서는 일별 원본 다운로드가 완성되지 않아 성능을 보고하지 않습니다.
SPC·FDC는 탐색적 통계 진단이며 양산 판정·실고장 정확도·실제 DOE 성과가 아닙니다.


### 최신 대시보드 UI 및 점검 후보

`app_v2.py`는 어두운 네이비 배경, 밝은 본문, 주황색 강조와 식각맵을 사용합니다.
9개 화면에서 공정 품질, FDC, 조기 품질 예측, 공간 패턴, 점검 후보와 실험 초안을 연결합니다.
선택 웨이퍼의 SPE 기여도 기반 상위 센서와 전체 88개 웨이퍼의 관찰적 상관관계를 구분합니다.
센서별 쉬운 설명과 확인할 사항을 제공하며, 역할이 확인되지 않은 채널의 의미는 추정하지 않습니다.
실험 초안은 변경 인자·고정 조건·측정 결과·3묶음의 실행 순서로 표시합니다.
실제 설정값과 결과는 비어 있으며, 미실행 제안입니다. 선택 웨이퍼는 조사 출발점이지 반복 식각 대상이 아닙니다.

PowerShell에서 저장소 폴더로 이동한 후 실행합니다. 실행 창은 열어 두세요.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app_v2.py --server.address 127.0.0.1 --server.port 8504
```

브라우저: http://127.0.0.1:8504

대시보드 검증:

```powershell
python tests/test_dashboard_ui.py
python tests/test_wafer_recommendations.py
python tests/test_recommendations.py
```

9개 화면·선택 변경·모델 선택, 88개 웨이퍼 기여도 정합성 및 불충분한 자료 처리,
관찰 근거 선정과 9회 실험 초안 구조를 검사합니다. 실제 장비 진단 정확도나 실험 성과 검증은 아닙니다.
