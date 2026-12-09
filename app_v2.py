"""Read-only dashboard for the reproducible V2 research outputs."""
from pathlib import Path
import json
import sqlite3
from contextlib import closing
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/v2'
st.set_page_config(page_title='BOSCH Process Intelligence V2',layout='wide')
st.title('BOSCH Process Intelligence V2')
st.caption('공개 실험 데이터 기반 공정 모니터링 · 진단 연구')
st.warning('탐색적 통계 신호입니다. 관리한계는 제품 규격이 아니며, 이상 점수는 고장 확률이나 원인 확정이 아닙니다.')
if not (OUT/'audit.json').exists():
    st.info('먼저 python scripts/run_v2.py 를 실행하세요.'); st.stop()
audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
for col,key in zip(st.columns(4),['wafers','lots','measurement_rows','process_groups']):
    col.metric(key,audit[key])
k=pd.read_csv(ROOT/'data/processed/wafer_kpis.csv')
lot=st.sidebar.selectbox('Lot',sorted(k.lot_number.unique()))
wafer=st.sidebar.selectbox('Wafer',k.loc[k.lot_number==lot,'wafer_id'])

def table(name):
    path=OUT/(name+'.csv')
    if not path.exists():
        st.info('아직 실행 결과가 없습니다: '+name); return pd.DataFrame()
    frame=pd.read_csv(path)
    st.download_button('CSV 다운로드: '+name,frame.to_csv(index=False),file_name=name+'.csv',key=name)
    return frame

tabs=st.tabs(['SPC','FDC','Early VM','설명·잔차','OES','공간 진단','RCA·DOE','SQL·검증'])
with tabs[0]:
    st.caption('Lot별 초반 5개를 고정 기준으로 사용. 표본이 작고 안정성이 입증되지 않은 탐색적 관리도입니다.')
    d=table('spc')
    if not d.empty:
        target=st.selectbox('품질 지표',d.target.unique())
        d=d[(d.lot_number==lot)&(d.target==target)]
        if d.empty: st.info('이 Lot은 기준 5개 이후의 관측이 부족합니다.')
        else:
            st.plotly_chart(px.line(d,x='wafer_id',y=['value','center','lcl','ucl'],markers=True),width='stretch')
            st.plotly_chart(px.line(d,x='wafer_id',y=['ewma','ewma_lcl','ewma_ucl']),width='stretch')
            st.plotly_chart(px.line(d,x='wafer_id',y=['cusum_plus','cusum_minus','cusum_limit']),width='stretch')
            st.dataframe(d,width='stretch')
with tabs[1]:
    st.caption('미학습 Lot에 대한 PCA T²/SPE 및 Isolation Forest. 훈련 집단은 정상 보증 집단이 아니며 실고장 정확도를 계산하지 않습니다.')
    d=table('fdc')
    if not d.empty:
        st.plotly_chart(px.scatter(d,x='t2',y='spe',color='lot_number',hover_name='wafer_id'),width='stretch')
        st.dataframe(d[d.wafer_id==wafer])
    d=table('fdc_contributions')
    if not d.empty: st.dataframe(d[d.wafer_id==wafer].nlargest(10,'spe_contribution'))
with tabs[2]:
    st.caption('RF 시작 + 고정 recipe 시간으로 정의한 10/30/50/100 nominal cycle. 모든 시점에 공통으로 존재하는 웨이퍼의 Leave-one-lot-out 평가입니다.')
    st.dataframe(table('vm_metrics'),width='stretch')
    st.caption('RF tree_spread는 나무 예측 분산의 10~90% 범위이며, 보정된 예측구간이 아닙니다. max_abs_training_z는 훈련 분포 이탈을 표시합니다. Ridge의 일부 Lot 외삽 실패도 그대로 포함합니다.')
    d=table('vm_oof')
    if not d.empty:
        target=st.selectbox('VM 목표',d.target.unique())
        st.plotly_chart(px.scatter(d[d.target==target],x='observed',y='prediction',color='model',facet_col='feature_set',hover_name='wafer_id'),width='stretch')
with tabs[3]:
    st.caption('훈련 Lot만을 배경으로 계산한 Ridge의 정확한 interventional linear SHAP. 상관된 센서의 인과 효과를 뜻하지 않습니다.')
    d=table('linear_shap')
    if not d.empty:
        d=d[d.wafer_id==wafer].copy(); d['abs_phi']=d.shap_value.abs()
        st.plotly_chart(px.bar(d.nlargest(12,'abs_phi'),x='shap_value',y='feature',orientation='h'),width='stretch')
    st.dataframe(table('permutation_importance'),width='stretch')
    st.dataframe(table('residual_by_lot'),width='stretch')
with tabs[4]:
    if (OUT/'oes_status.json').exists(): st.json(json.loads((OUT/'oes_status.json').read_text()))
    st.caption('OES와 센서의 시간 정렬은 검증되지 않았습니다. 전체 Trace의 band 요약만 사용하며 종(species)을 임의로 명명하지 않습니다.')
    st.dataframe(table('oes_metrics'),width='stretch')
    st.dataframe(table('oes_manifest'),width='stretch')
with tabs[5]:
    m=pd.read_csv(ROOT/'data/raw/Si_Oxide_etch_89_points.csv')
    m=m[m.experiment_key==wafer]
    fig=px.scatter(m,x='X',y='Y',color='si_etch',color_continuous_scale='Viridis',hover_data=['si_etch'])
    fig.update_yaxes(scaleanchor='x',scaleratio=1)
    st.plotly_chart(fig,width='stretch')
    d=table('spatial')
    if not d.empty: st.dataframe(d[d.wafer_id==wafer])
    st.caption('연속 식각량의 공간 구조입니다. 불량 Die 패턴 분류나 물리 원인 판정이 아닙니다.')
with tabs[6]:
    st.caption('Lot 고정효과와 wafer 순서를 조정한 관찰적 가설 검정. 무작위 실험으로 인과성을 검증해야 합니다.')
    st.dataframe(table('rca'),width='stretch')
    st.caption('DOE는 2개 block의 2³ factorial + block당 중심점 3회 제안입니다. 물리 수준과 장비 허용 범위는 미정이며 실행 결과가 없습니다.')
    st.dataframe(table('doe_plan'),width='stretch')
with tabs[7]:
    st.json(audit)
    st.caption('SQLite 가상 MES: 실제 기업 MES 연동·장비 이력·수율 판정은 포함하지 않습니다.')
    if (OUT/'mes.sqlite').exists():
        with closing(sqlite3.connect('file:'+str(OUT/'mes.sqlite')+'?mode=ro',uri=True)) as con:
            st.dataframe(pd.read_sql_query('SELECT * FROM wafer_diagnostics WHERE wafer_id=?',con,params=(wafer,)))
    st.dataframe(table('sql_lot_summary'),width='stretch')
