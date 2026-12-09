from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
topics={
14:('spc_process_monitoring','Lot별 고정 기준 I-MR, EWMA, CUSUM. 안정 공정·규격이 없으므로 탐색적 분석으로 제한한다.','spc'),
15:('multivariate_fdc','미학습 Lot에서 PCA T²/SPE 및 Isolation Forest를 비교한다. 라벨 없는 점수와 합성 스트레스 실험을 고장 정확도로 해석하지 않는다.','fdc'),
16:('early_virtual_metrology','미래 경계 추정을 사용하지 않는 nominal cycle prefix로 식각량과 균일도를 예측한다. 전처리는 fold 내부에서 학습한다.','vm_metrics'),
17:('model_explainability','Ridge의 정확한 interventional linear SHAP 및 held-out permutation importance를 계산한다. 설명은 인과성이 아니다.','explain_metrics'),
18:('oes_multimodal_analysis','동일 OES 보유 웨이퍼·동일 Lot 분할에서 sensor/OES/fusion을 비교한다. 부족한 Lot과 phase 정렬 한계를 표시한다.','oes_features'),
19:('wafer_spatial_diagnostics','89점 연속 식각량의 방향 gradient, radial 성분, 국부 잔차, Moran I를 계산한다.','spatial'),
20:('root_cause_validation','Lot와 처리순서를 조정하고 Lot 내 permutation 및 BH FDR로 원인 후보를 검토한다.','rca'),
21:('doe_experiment_design','2³ factorial, block당 중심점 3회, 2 blocks를 무작위 순서로 제안한다. 물리 수준과 결과를 만들지 않는다.','doe_plan'),
22:('sql_mes_pipeline','공개 데이터의 key/FK를 검증하고 SQLite 가상 MES를 재현 가능하게 생성한다.','sql_lot_summary'),
23:('dashboard_v2','분석 결과와 한계를 함께 보여주는 Streamlit 화면을 검증한다.','audit.json')}
for n,(name,description,artifact) in topics.items():
    cells=[nbf.v4.new_markdown_cell(f'# {n}. {name}\n\n{description}\n\n기존 01~13은 수정하지 않는다. 방법·한계는 `reports/V2_METHODS.md` 참조.'),
           nbf.v4.new_code_cell("from pathlib import Path\nimport sys, json\nimport pandas as pd\nROOT = Path.cwd() if (Path.cwd()/'src').exists() else Path.cwd().parent\nsys.path.insert(0,str(ROOT/'src'))\nfrom bosch_etch import v2")]
    if n<23:
        cells.append(nbf.v4.new_code_cell(f"result = v2.run({n})\nresult.head(20) if isinstance(result,pd.DataFrame) else result"))
        cells.append(nbf.v4.new_markdown_cell('## 검토 질문\n표본·Lot 범위, 기준 집단, 누수 방지 조건을 확인한다. 결과를 실고장·인과성·양산 개선 성과로 확대하지 않는다.'))
    else:
        cells.append(nbf.v4.new_code_cell("from streamlit.testing.v1 import AppTest\napp = AppTest.from_file(str(ROOT/'app_v2.py')).run(timeout=60)\nassert not app.exception\nprint('Dashboard rendered without exception')"))
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nbf.write(notebook,ROOT/'notebooks'/f'{n}_{name}.ipynb')
