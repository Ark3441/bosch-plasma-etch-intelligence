# V2 실행 검증 보고서

## 변경과 보존

브랜치: `codex/bosch-v2`. 기준: `a28c29e3a1ae991a687a3685ef320df0ac790a66`.
기존 01~13 노트북, 원본·가공 데이터, 분석 결과, 기존 app.py에 변경 없음. README에 V2 안내만 추가.
14~23 신규 노트북, 재사용 분석 모듈, Streamlit V2, 검증 스크립트·테스트·문서를 추가했다.

## 실제 실행

- 원본 계측 7,832점, 88 wafer, 10 lot; 96개 process group 확인.
- Zenodo 메타데이터에 등록된 핵심 원본 8개 MD5 일치 확인.
- 14~23 노트북 10개 실행 완료. 대시보드 최초 렌더와 Lot 선택 테스트 통과.
- 8개 단위·통합 검사: 미래 Trace 변경 불변성, 고정 관리한계, fold 내부 전처리, BH, Lot 분리·SHAP 합산, FDC 기여도 합산, SQL 대조, DOE 미실행 표시.
- Early prefix QA: 352개 wafer/horizon 조합. 88개 모두 10/30/50/100 horizon 비교에 포함.
- SQL: wafer join 88개, 계측 7,832개, foreign key 오류 없음, SQL 평균과 기존 KPI 오차 < 1e-10.

## Early VM 평균 Si 식각량

같은 leave-one-lot-out 분할의 중앙값 기준 MAE는 **0.350770 μm**.

| 명목 cycle | Random Forest MAE (μm) | R² |
|---|---:|---:|
| 10 | 0.292789 | 0.293065 |
| 30 | 0.248793 | 0.456190 |
| 50 | 0.203405 | 0.619312 |
| 100 | 0.177002 | 0.704258 |

![Early VM](v2/early_vm.png)

고정 recipe 시간의 horizon이며 실제 완료 cycle 식별의 검증 결과는 아니다. 100-cycle에서 정보가 늘어 예측이 좋아졌지만 실시간 운영·계측 대체를 입증하지 않는다. V1 nested GroupKFold와 검증 방식이 달라 V1 대비 개선율로 해석하지 않는다.

## 실패와 한계

- Ridge는 특정 미학습 Lot에서 심한 외삽 오류를 보였다. 큰 MAE와 음의 R²를 그대로 저장했다. 훈련 표준화 좌표의 최대 절댓값을 함께 제공하며 실패한 모델을 숨기지 않는다.
- SPC 기준은 Lot별 5개로 작다. 안정 공정 확인이 없으므로 탐색적이며 규격·Cp/Cpk를 만들지 않았다.
- FDC는 정상 보증 집단·실고장 label이 없다. Phase별 PCA/Isolation Forest의 점수·일치율·합성 주입 결과는 실고장 정확도가 아니다.
- RF tree spread는 비보정 모델 분산 지표이며 예측구간 보장을 하지 않는다.
- OES 상태: **insufficient lots for comparative VM**, 계측과 연결된 1 wafer/1 lot. 약 2.3 GiB의 3-Lot pilot 다운로드를 시도했으나 첫 일별 파일이 완성되기 전에 전송을 중단했다. 다중 OES 실제 성능, phase 정렬, species 해석은 미검증이다.
- RCA는 관찰적 부분 상관과 Lot 내 permutation이며 잔차 교환가능성을 가정한다. 인과성을 확정하지 않는다.
- DOE 22 runs는 coded-level 제안으로 실제 물리 수준과 응답은 NULL. 실제 장비 실험·개선 성과 없음.
- SQL은 공개 데이터 기반 가상 MES이며 기업 MES에 연결하지 않았다.

## 재현

`python scripts/run_v2.py` → `python scripts/validate_v2.py` → `streamlit run app_v2.py`.
OES 검증 확대: `python scripts/download_v2_oes.py`, 이어 `python scripts/run_v2.py --step 18`.
방법과 PDF 반영 범위: [V2_METHODS.md](V2_METHODS.md). 수치 원본: `reports/v2/*.csv`.
