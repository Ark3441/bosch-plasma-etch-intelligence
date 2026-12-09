from pathlib import Path
import sys
import pandas as pd
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parents[1]
folder=root
sys.path.insert(0,str(folder))
from recommendations import recommend,proposed_runs
d=pd.read_csv(folder/'reports/v2/rca.csv')
cs=recommend(d)
assert [c['feature'] for c in cs]==['SourceRFReflectedPower__mean','Heater2Temp__mean','Gas1Flow__mean']
assert recommend(d.assign(q=1))==[]
for c in cs:
    runs=proposed_runs(c['key'])
    assert len(runs)==9
    assert runs['실제 설정값'].isna().all() and runs['평균 Si 식각량'].isna().all()
    assert runs.groupby('실험 묶음')['제안 수준'].nunique().eq(3).all()
app=AppTest.from_file(str(folder/'app_v2.py')).run(timeout=60)
app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[6]).run(timeout=60)
for c in cs:
    next(w for w in app.selectbox if w.label=='자세히 확인할 후보').set_value(c['key']).run(timeout=60)
    assert not app.exception,app.exception
    text=' '.join(x.value for x in app.markdown)
    assert c['gate'] in text and c['hypothesis'] in text
app.sidebar.toggle[0].set_value(False).run(timeout=60)
assert not app.exception
print('PASS: evidence selection, no-eligible fallback, 9-run structure, empty physical values, all 3 candidate screens, guide toggle')
