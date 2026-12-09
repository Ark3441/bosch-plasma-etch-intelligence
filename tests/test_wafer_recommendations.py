from pathlib import Path
import sys
import pandas as pd
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parents[1]
folder=root
sys.path.insert(0,str(folder))
from recommendations import wafer_candidates
scores=pd.read_csv(folder/'reports/v2/fdc.csv')
contrib=pd.read_csv(folder/'reports/v2/fdc_contributions.csv')
evidence=pd.read_csv(folder/'reports/v2/rca.csv')
signatures=set()
for w in scores.wafer_id:
    result,_=wafer_candidates(w,scores,contrib,evidence)
    signatures.add(tuple(x['sensor'] for x in result))
    for item in result:
        expected=contrib[contrib.wafer_id.eq(w)&contrib.feature.str.split('__').str[1].eq(item['sensor'])].spe_contribution.sum()
        assert abs(expected-item['value'])<1e-8
        assert item['share']>0
    if result: assert sum(x['share'] for x in result)<=100.000001
assert len(signatures)>1
w=scores.wafer_id.iloc[0]
mutated=scores.copy(); mutated.loc[mutated.wafer_id.eq(w),'spe_limit']=1e99
assert wafer_candidates(w,mutated,contrib,evidence)[0]==[]
assert wafer_candidates(w,scores,contrib.iloc[:0],evidence)[0]==[]
bad=contrib.copy(); bad.loc[bad.wafer_id.eq(w),'spe_contribution']*=2
assert wafer_candidates(w,scores,bad,evidence)[0]==[]
app=AppTest.from_file(str(folder/'app_v2.py')).run(timeout=60)
app.sidebar.radio[0].set_value(app.sidebar.radio[0].options[6]).run(timeout=60)
for lot in [1,2,8]:
    app.sidebar.selectbox[0].select(lot).run(timeout=60)
    for wafer in [app.sidebar.selectbox[1].options[0],app.sidebar.selectbox[1].options[-1]]:
        app.sidebar.selectbox[1].select(wafer).run(timeout=60)
        assert not app.exception,app.exception
        expected,_=wafer_candidates(wafer,scores,contrib,evidence)
        local=[x for x in app.selectbox if x.label=='이 웨이퍼에서 자세히 점검할 센서']
        if expected:
            assert local[0].options==[x['sensor'] for x in expected]
            local[0].select(expected[-1]['sensor']).run(timeout=60)
            assert not app.exception
            current_metrics=[m.value for m in app.metric]
            assert all(f"{x['share']:.1f}%" in current_metrics for x in expected)
        else: assert not local
print(f'PASS: all 88 wafers reconciled, {len(signatures)} distinct candidate combinations; 6 UI selections; insufficient-data guards')
