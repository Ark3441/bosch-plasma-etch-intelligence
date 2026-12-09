from pathlib import Path
import json
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parents[1]
app=AppTest.from_file(str(root/'app_v2.py')).run(timeout=60)
assert not app.exception,app.exception
results=[]
for page in app.sidebar.radio[0].options:
    app.sidebar.radio[0].set_value(page).run(timeout=60)
    assert not app.exception,(page,app.exception)
    results.append({'page':page,'status':'passed'})
app.sidebar.selectbox[0].select(2).run(timeout=60)
assert not app.exception,app.exception
app.sidebar.selectbox[1].select(app.sidebar.selectbox[1].options[-1]).run(timeout=60)
assert not app.exception,app.exception
app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[3]).run(timeout=60)
app.multiselect[0].set_value(['Ridge','RandomForest','Median']).run(timeout=60)
assert not app.exception,app.exception
app.multiselect[0].set_value([]).run(timeout=60)
assert not app.exception,app.exception
(root/'reports/dashboard_ui_validation.json').write_text(json.dumps({'pages':results,'lot_wafer_selection':'passed','vm_all_models_and_empty_selection':'passed'},ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS: 9 pages, Lot/Wafer changes, all-model and empty VM selections')
