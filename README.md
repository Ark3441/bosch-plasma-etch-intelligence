# BOSCH Plasma Etch Process Intelligence

**OES·장비 시계열 기반 식각 결과 예측 및 Wafer Spatial Anomaly Diagnosis**

Zenodo의 공개 BOSCH 플라즈마 식각 실험 데이터를 사용한 재현 가능한 분석 프로젝트입니다. 친구 화면처럼 Wafer Map을 보여주는 데서 끝나지 않고, 원본 검증 → Cycle 분리 → OES chunk 디코딩 → Lot 단위 모델 검증 → 이상 원인 후보 → 대시보드까지 연결합니다.

웹 대시보드: https://bosch-etch-intelligence.ark3441.chatgpt.site

## 데이터 출처와 범위

- Sayyed et al., *A Multi-Model Dataset for BOSCH Plasma-Etching: Optical Emission Spectra, Process Parameters, and Wafer Measurements for Data-Driven Plasma Modeling*
- DOI: https://doi.org/10.5281/zenodo.17122442
- License: CC BY 4.0
- 장비/recipe: 200 mm wafer, 1 s ignition, 100 × (SF₆ 4.5 s + C₄F₈ 1.5 s)

이 데이터는 연구용 실험 데이터입니다. 본 프로젝트의 점수·모델·상위 5% 플래그는 양산 불량 확률이나 자동 합격/불합격 판정이 아닙니다.

## 완료된 분석

| 단계 | 결과 |
|---|---|
| 원본 검증 | 핵심 8개 파일 크기·MD5 검증, 원본 불변 보존 |
| 측정 품질 | 89-point 7,832행·88 wafer, 9-point 식별자 누락 9행 격리 |
| Spatial KPI | 평균 식각, 두 균일도 산식, Center−Edge, LR/TB, radial slope |
| Process | 96개 그룹 디코딩; 86개는 31변수, 2024-07-02의 10개는 44변수 |
| Cycle | 전 그룹 주기 6.0 s; Gas4 edge 98–99개, Pressure peak 99–100개 |
| Cycle 특징 | 100-cycle 기준 grid, 부분 RF 경계 제외, drift·cycle 안정성 특징 |
| OES prototype | `2024-07-09_02`의 15,064 × 3,648 값을 chunk 디코딩 |
| 모델 | 88 wafer·10 lot, nested GroupKFold OOF benchmark |
| 진단 | 공간 KPI + OOF 잔차 + 공정 이탈의 엔지니어 검토 우선순위 |
| UI | Hosted dashboard와 로컬 Streamlit 앱 |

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
│  └─ processed/                  # 측정·Cycle·OES·모델/진단 테이블
├─ notebooks/                     # 01~13 실행 검증된 Jupyter 노트북
├─ src/bosch_etch/
│  ├─ cycles.py                   # 100-cycle 기준 grid와 QA
│  ├─ oes.py                      # chunk OES 디코딩
│  ├─ modeling.py                 # nested Lot-group CV
│  └─ diagnostics.py              # 잔차·공정 이탈 진단
├─ scripts/                       # 다운로드·전체 실행·노트북 생성
├─ models/                        # 전체 학습 demonstration 모델
└─ reports/
   ├─ figures/
   └─ tables/                     # 모든 QA·성능·검증 표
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
| 04 | `04_spatial_kpi_engineering.ipynb` | 88 wafer KPI를 어떻게 정의하는가? |
| 05 | `05_process_data_decoding.ipynb` | Process schema 변화가 있는가? |
| 06 | `06_cycle_segmentation.ipynb` | 기대 100회와 관측 edge를 어떻게 구분하는가? |
| 07 | `07_process_cycle_feature_engineering.ipynb` | 반복 안정성과 drift를 어떻게 요약하는가? |
| 08 | `08_oes_decoding.ipynb` | 7.36 GiB OES를 안전하게 어떻게 푸는가? |
| 09 | `09_oes_feature_engineering.ipynb` | spectrum과 band drift를 어떻게 특징화하는가? |
| 10 | `10_modeling_table.ipynb` | 좌표/lot 누수를 어떻게 방지하는가? |
| 11 | `11_model_training.ipynb` | baseline 대비 실제 OOF 개선이 있는가? |
| 12 | `12_anomaly_root_cause.ipynb` | 무엇을 먼저 검토하고 왜 그런가? |
| 13 | `13_dashboard_handoff.ipynb` | 화면과 결과를 어떻게 재현하는가? |

## 분석 원칙

1. 원본은 수정하지 않고 `processed`에 사본·파생 열을 만듭니다.
2. 89개 좌표를 독립 학습 표본으로 취급하지 않습니다.
3. 같은 Lot를 train/test에 섞지 않습니다.
4. 보간된 Wafer Map 픽셀을 학습에 쓰지 않습니다.
5. Process/OES scaler·PCA·feature selection은 학습 fold 안에서만 fit합니다.
6. 상관·공정 이탈은 인과 root cause 증거가 아닙니다.
7. conditioning 효과는 추가 DOE 없이 인과효과로 주장하지 않습니다.

