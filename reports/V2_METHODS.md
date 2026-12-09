# V2: 공정 모니터링·진단 연구

## 범위와 보존

기준 커밋 `a28c29e`의 01~13 노트북, 원본·가공 데이터, 모델 결과와 기존 `app.py`를 보존한다. 신규 코드는 `src/bosch_etch/v2.py`, 대시보드는 `app_v2.py`, 결과는 `reports/v2/`에 저장한다. V1 성능과 V2 성능은 검증 분할·모델·특징이 다르므로 직접적인 개선율로 비교하지 않는다.

## 실행

```bash
python -m pip install -r requirements.txt
python scripts/run_v2.py
python scripts/validate_v2.py
streamlit run app_v2.py
```

특정 단계만 실행하려면 `python scripts/run_v2.py --step 15`처럼 지정한다. 22번은 15번 FDC 결과가 필요하다. 16번은 최초 실행 시 실제 Process_data.nc에서 prefix 특징을 생성한다. 원본·prefix 함수의 SHA256을 비교하여 변경 시 캐시를 재생성한다. 14~23 노트북도 같은 함수를 호출하며 실행 결과를 포함한다. 검증에는 기존 Jupyter 의존성의 nbclient, nbformat을 사용한다. SHAP은 선형 모델의 정확한 공식을 직접 구현하므로 별도 shap 설치는 필요 없다.

## 실제 입력

- 계측: 88 wafer, 10 lot, wafer당 89점, 총 7,832행. 89점 테이블의 ID 누락은 없음.
- 장비: 96개 원본 group. 86개는 31개 센서, 10개는 44개 센서. 계측 대상은 wafer ID로 one-to-one 연결.
- OES: 저장소에는 1개 wafer의 prototype 요약. 일별 원본 10개는 약 7.36 GiB이며 별도 다운로드 필요.
- 규격 LSL/USL, 실고장 정답, 실제 MES timestamp, 장비·부품 교체 이력, 불량 Die label은 제공되지 않음.
- 파일 해시는 `reports/v2/source_hashes.csv`, 열 형식·결측은 `kpi_schema.csv`, 센서별 가용성은 `sensor_schema.csv`로 확인한다.

## 14: SPC

Lot마다 wafer 번호로 정렬하여 최초 5개를 고정 기준으로 두고 이후 관측만 감시한다. 서로 다른 Conditioning이나 Lot를 한 기준으로 섞지 않는다. I 관리한계는 평균 ± 3×MRbar/1.128, MR UCL은 3.267×MRbar. EWMA λ=0.2, 초기값은 기준 평균이며 유한 시점 분산을 사용한다. 양방향 표준화 CUSUM은 k=0.5, h=5. 기준점 부족 Lot는 제외 사유를 출력한다.

5개는 양산 관리한계를 확정하기에 부족하고 기준 공정 안정성도 입증되지 않았다. 따라서 모든 신호는 **탐색적**이다. wafer 번호는 처리순서 대리 변수이며 MES timestamp가 아니다. 합리적 subgroup와 규격이 없으므로 Xbar/R, Cp/Cpk는 계산하지 않는다.

## 15: FDC

Etch/Passivation별 센서 평균, cycle 간 표준편차, cycle drift를 사용한다. Leave-one-lot-out으로 목표 Lot를 전처리·PCA·Isolation Forest 학습과 한계 계산에서 완전히 제외한다. 훈련셋의 결측 중앙값 대체, 상수·수치적 준상수 제거, 표준화 후 설명분산 90% PCA를 학습한다. T²는 score²/eigenvalue 합, SPE는 복원 잔차 제곱합이다. 각 한계는 훈련 점수의 95분위수이며 보증된 오경보율이 아니다. 전체 reference는 서로 다른 실험 조건을 포함하며 정상 집단으로 인증되지 않았다.

동일 Conditioning의 타 Lot만 사용한 SPE 민감도 표를 별도로 제공한다. 참조가 5 wafer 미만이면 계산하지 않는다. 작은 기준 표본으로부터의 차이도 공정 고장 증거가 아니다. 센서별 SPE 기여도와 알고리즘 간 flag 일치율, 표준화된 한 센서에 +5 SD를 주입한 합성 stress test를 제공한다. 이는 실고장 detection accuracy가 아니다. Phase 매핑은 V1의 문서 시간창 기준을 재사용하며 가스 채널의 화학종을 확정하지 않는다.

## 16: Early VM

원본 Trace에서 **처음 SourceRFLoadPower > 100을 관측한 시점 + 고정 ignition 1초**를 원점으로 정의한다. 이 기준은 사용자 장비에서 검증된 event trigger가 아닌 공개 recipe 기반 연구 설정이다. 이후 6초×10/30/50/100의 명목 horizon까지만 평균·표준편차·앞뒤 10% drift를 계산한다. 전체 Trace의 분위수, 종료 시점, 후반 cycle edge로 초반 경계를 역추정하지 않는다. 실제 완료 Cycle 개수와 동일하다고 주장하지 않는다. QA는 사용 마지막 시간과 cutoff를 저장한다.

모든 horizon의 공통 wafer 집합을 동일 Leave-one-lot-out 분할로 비교한다. 목표는 평균 Si 식각량과 CV 비균일도. 모델은 훈련 중앙값, 고정 α=100 Ridge, 고정 100-tree Random Forest(min leaf=4, max features=0.7). 파라미터 탐색·최적 모델 선택에 평가 Lot를 사용하지 않는다. RF 10~90% tree spread와 실제 coverage를 제공하지만, 이는 **보정된 예측구간이 아니며** Lot 단위 보장이나 계측 대체 자격을 부여하지 않는다.

일부 센서는 미학습 Lot에서 훈련 분포를 극단적으로 벗어난다. 이를 `max_abs_training_z`에 기록한다. Ridge의 큰 외삽 오류도 성능 표에서 제거하지 않는다. 현실 적용에는 abstention 규칙, 장비 상태 변경 감시, 신규 Lot의 추가 검증과 독립 calibration이 필요하다. 평가 결과를 본 뒤 안정한 모델만 골라 최종 일반화 성능이라고 주장하지 않는다.

## 17: 설명

aggregate 센서 모델을 같은 Lot 분할로 평가한다. Ridge에 대해 φᵢ=βᵢ(xᵢ−E_train[xᵢ]), base=intercept+β·E_train[x]로 정확한 interventional linear SHAP를 구하고 각 wafer에서 합산 일치를 검사한다. 상관된 변수의 conditional SHAP와는 다르다. held-out Lot 내 5회 permutation의 MAE 변화와 Lot별 잔차를 저장한다. 소표본·상관 변수 때문에 중요도는 불안정할 수 있다. 이를 조정할 공정 knob나 인과 효과로 간주하지 않는다.

## 18: OES

`python scripts/download_v2_oes.py`는 7/2·7/5·7/9의 3개 일별 파일만 MD5 검증하여 내려받는 pilot다. 원본은 Git에 넣지 않는다. 이어 `python scripts/run_v2.py --step 18`을 실행한다. 로컬에 검증된 파일이 있으면 기존 memory-bounded decoder를 사용하여 256행 chunk, 16개 연속 파장 band의 평균·std·drift를 추출한다. 3개 이상의 Lot가 있으면 동일 교집합·동일 분할의 sensor/OES/fusion을 비교한다. 그렇지 않으면 1-wafer prototype의 검증 불가능 상태만 표시한다.

**미완료 범위:** OES/장비 timestamp 정렬과 phase별 spectrum의 동기화는 검증되지 않아 구현 결과로 주장하지 않는다. 전체 Trace band 특징만 지원한다. species assignment와 절대 강도 교정도 하지 않는다. OES PCA는 기존 V1 탐색 기능에 있으며 본 비교는 전처리 후 Ridge/RF를 사용한다. 일부 Lot pilot의 결과를 전체 10 Lot 성능으로 확대하지 않는다.

## 19: 공간 진단

wafer별 X/Y를 mm로 변환하고 intercept+x+y+r+r² 회귀로 방향·방사 성분과 국부 잔차 RMS를 계산한다. 6-nearest-neighbor를 대칭화한 인접 행렬로 Moran I, 199회 permutation의 양의 공간 상관 p, wafer 간 BH q를 산출한다. 이웃의 물리 의미와 permutation 가정은 추가 검토가 필요하다. 정상적인 반경 방향 공정 프로파일도 공간 상관을 만들므로 Moran 유의성이 불량을 뜻하지 않는다. 불량 Die map 분류 모델은 사용하지 않는다.

## 20: RCA

목표는 평균 Si 식각량. Lot 고정효과와 wafer 번호로 센서·목표를 각각 residualize한다. Conditioning이 Lot 내 일정하므로 Lot 효과에 흡수되지만, 둘의 독립 인과 효과는 식별할 수 없다. Lot 내 잔차 499회 permutation으로 부분 상관 p를 구하고 검정한 센서 전체에 BH FDR을 적용한다. Lot 내 잔차 교환가능성(미설명 serial dependence 부재)을 가정한다. 관찰적 검정으로 장비 원인을 확정하거나 기존 Gas7 가설 기각을 덮어쓰지 않는다. V1의 검정 변수·산식과 다르면 q값도 직접 비교할 수 없다.

## 21: DOE

Gas Flow/RF Power/Pressure를 **coded level** -1/+1로 둔 2³ factorial에 block당 중심점 3회를 더하고 2개 block 내 순서를 randomize한다(22 runs). 실제 가스 채널, 단위·low/high, 장비 허용범위, 장비 유지보수 block 정의는 엔지니어 검토 전 미정. 물리 수준·응답은 NULL이다. 실행 시 식각량·CV 균일도·선택비를 기록하고 block 및 주효과·2인자 교호작용, 중심점과 factorial 평균 차이를 검정한다. 실험 개선율은 없다.

## 22–23: 가상 MES·대시보드

SQLite의 lots/wafers/metrology/quality/fdc를 PK/FK로 연결하고 wafer_diagnostics view를 제공한다. ETL은 임시 DB를 검증한 후 연결을 닫고 원자적으로 교체한다. FK, wafer join 88개, 원본 계측 7,832개, SQL 평균과 KPI를 대조한다. 실제 존재하지 않는 장비/recipe/시간 이력을 생성하지 않는다. 대시보드는 결과 CSV와 read-only DB를 읽으며 Lot/wafer 선택, 관리도, 점수 기여도, VM·공간·RCA/DOE를 표시한다.

## PDF 반영과 검증 한계

첨부 `반도체데이터분석취업실전가이드 합본.pdf`는 실제 파일 기준 225페이지이며 텍스트 레이어 없는 이미지 PDF다. 전체를 OCR·정밀 검증했다고 주장하지 않는다. 표지·구성 및 관련 페이지를 시각적으로 확인했다. PDF 물리 페이지 62의 Cp/Cpk, 63의 FDC, 87의 식각률·선택비·균일도, 170의 PK/FK 기반 공정·수율 DB 예시를 참고했다. 자료의 예시 성과 수치는 프로젝트에 사용하지 않았다. 87쪽 Range 균일도와 기존 CV 지표를 혼용하지 않았고, 170쪽 수율·장비 필드는 실제 자료에 없어 임의 생성하지 않았다. 사용자 첨부 PDF 자체는 저장소에 배포하지 않는다.

## 포트폴리오용 사실 표현

“Bosch 공개 실험의 88 wafer·10 Lot 데이터를 이용해 Lot 단위 검증을 적용한 SPC/FDC/명목 cycle별 조기 품질 예측과 공간·원인 후보 진단을 구현했다. SQLite 가상 MES와 Streamlit 화면을 연결하고, 외삽 실패·규격 및 고장 라벨 부재·OES 검증 범위를 명시했다.”

양산 수율 향상, 실고장 정확도, 실시간 운영 배포, 실제 DOE 성과, 기업 MES 연동이라고 표현하지 않는다. 실제 실행 수치는 `reports/v2/`를 참조한다.
