"""Engineering review workspace for the public Bosch experiment (read only)."""
from pathlib import Path
from html import escape
from contextlib import closing
import json
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recommendations import recommend, proposed_runs, wafer_candidates
from sensor_help import sensor_help
from experiment_view import render_experiment
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(os.environ.get('BOSCH_PROJECT_ROOT', Path(__file__).resolve().parent))
OUT = ROOT / 'reports/v2'
TITLE = 'BOSCH 식각 공정 모니터링·이상 진단'
NAV = ['한눈에 보는 공정', '품질이 달라졌나요? · SPC', '장비 신호가 달라졌나요? · FDC', '결과를 미리 예측할 수 있나요? · VM',
       '예측 이유와 틀린 정도', '어느 위치가 더 깎였나요?', '원인 후보와 확인 실험', '플라즈마 빛으로 보는 공정 · OES', '데이터 출처와 검증']
LABELS = {'mean_si_etch_um':'평균 Si 식각량 (μm)', 'cv_si_nonuniformity_pct':'CV 비균일도 (%)',
          'center_minus_edge_si_um':'중심−가장자리 식각 편차 (μm)', 'selectivity_ratio_of_means':'선택비',
          'mean_oxide_etch_um':'평균 산화막 식각량 (μm)', 'left_minus_right_si_um':'좌−우 식각 편차 (μm)',
          'top_minus_bottom_si_um':'상−하 식각 편차 (μm)'}
COLORS = ['#ffad55','#f5f5f5','#d9a7ff','#ff6b63','#f5db74']
px.defaults.color_discrete_sequence = COLORS
st.set_page_config(page_title=TITLE, page_icon='◉', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
html, body, [data-testid="stApp"] {font-family:"Malgun Gothic","Segoe UI",sans-serif;color:#e6edf7;background:#091425;}
.stApp h1,.stApp h2,.stApp h3 {font-family:"Malgun Gothic","Segoe UI",sans-serif;letter-spacing:-.035em;color:#f0f5ff;}
.block-container {max-width:1600px;padding:2rem 2.6rem 3rem;}
[data-testid="stHeader"] {background:rgba(9,20,37,.96);}
[data-testid="stSidebar"] {background:#0f2036;border-right:1px solid #547397;}
[data-testid="stSidebar"] .block-container {padding:1rem;}
[data-testid="stSidebar"] label {color:#d8e6f5;font-weight:600;}
[data-testid="stMetric"] {background:#142940;border:2px solid #58799e;border-radius:14px;padding:18px 20px;box-shadow:0 3px 10px #142d4505;}
[data-testid="stMetricLabel"] {color:#d6dde7;font-size:14px;}
[data-testid="stMetricValue"] {color:#edf5ff;font-size:30px;font-weight:700;letter-spacing:-.04em;}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:14px;}
[data-testid="stDataFrame"] {border:2px solid #58799e;border-radius:10px;}
[data-testid="stExpander"] {background:#142940;border-color:#58799e;border-radius:10px;}
.stButton button,.stDownloadButton button {border-radius:8px;font-weight:600;}
.hero {background:linear-gradient(110deg,#142238 0%,#22334c 100%);padding:29px 32px;border-radius:18px;color:#fff;margin-bottom:22px;box-shadow:0 8px 24px #edf5ff12;}
.hero .eyebrow {font-size:11px;letter-spacing:.17em;color:#f1e8da;font-weight:700;margin-bottom:12px;}
.hero h1 {color:#fff;font-size:clamp(23px,2.3vw,35px);line-height:1.45;margin:0 0 10px;padding:0;font-weight:750;}
.hero p {font-size:14px;color:#c6dbe7;line-height:1.8;margin:0;}
.hero .pill {display:inline-block;border:1px solid #64859a;padding:4px 10px;border-radius:20px;font-size:11px;color:#e0edf4;margin:18px 8px 0 0;}
.brand {font-weight:800;font-size:22px;letter-spacing:.12em;color:#edf5ff;}
.brand-sub {font-size:11px;letter-spacing:.07em;color:#d6dde7;margin-bottom:22px;}
.section-kicker {font-size:11px;font-weight:700;letter-spacing:.12em;color:#ffad55;margin:8px 0 6px;}
.section-title {font-size:25px;font-weight:750;letter-spacing:-.04em;margin:0;color:#edf5ff;}
.section-desc {font-size:14px;color:#d6dde7;line-height:1.8;margin:7px 0 20px;}
.context {display:flex;flex-wrap:wrap;gap:10px 24px;align-items:center;background:#172d47;border:2px solid #58799e;border-radius:10px;padding:12px 17px;margin:18px 0;color:#edf0f5;font-size:13px;}
.context strong {color:#f0f7ff;}
.note {background:#18334b;border-left:3px solid #ffad55;padding:12px 16px;border-radius:0 8px 8px 0;color:#d4e6f4;font-size:13px;line-height:1.8;margin:16px 0;}
.status {display:inline-block;background:#483518;color:#ffdb91;border:1px solid #b98b3d;padding:5px 10px;border-radius:20px;font-size:12px;font-weight:700;}
.status-neutral {background:#29445f;border-color:#6485a9;color:#d7e7f7;}
.step {display:flex;gap:14px;padding:13px 0;border-bottom:1px solid #486889;}
.step .num {color:#ffad55;background:#173e4a;border-radius:8px;min-width:30px;height:30px;text-align:center;line-height:30px;font-weight:700;}
.step b {font-size:14px;color:#edf5ff;}.step p {font-size:12px;color:#d6dde7;line-height:1.7;margin:4px 0;}
@media(max-width:760px){.block-container{padding:1rem;}.hero{padding:22px 18px;}.hero h1{font-size:23px;}}

/* Explicit panel keys keep borders visible across Streamlit layout variants. */
[class*="st-key-panel_"] {background:#142940;border:2px solid #58799e;border-radius:14px;padding:14px;box-shadow:0 6px 18px #00000020;}
[data-testid="stCaptionContainer"] {color:#d6dde7;}
[data-testid="stMarkdownContainer"] {line-height:1.8;}
[data-testid="stExpander"] {border:2px solid #58799e;}
[data-testid="stMetric"] {border-top:3px solid #ffad55;}
.reading-guide {background:#172f49;border:2px solid #739bc0;border-left:5px solid #ffad55;border-radius:14px;padding:22px 24px;margin:0 0 24px;box-shadow:0 5px 16px #00000020;}
.reading-grid {display:grid;grid-template-columns:1fr;gap:14px;}
.reading-item {display:grid;grid-template-columns:230px minmax(0,1fr);gap:18px;align-items:start;}
.reading-item + .reading-item {border-top:1px solid #58728e;padding-top:14px;}
.reading-item h3 {font-size:18px !important;color:#ffffff !important;line-height:1.6;margin:0 0 6px;padding:0;}
.reading-item p {color:#edf4ff;font-size:16px;line-height:1.85;margin:0;}
.stButton button,.stDownloadButton button {border:1px solid #739bc0;}
.sensor-tags {display:flex;flex-wrap:wrap;gap:7px;margin:10px 0 16px;}
.sensor-tag {display:inline-block;background:#3f3021;border:1px solid #b58a59;border-radius:7px;padding:4px 9px;color:#ffe2b8;font-size:13px;font-weight:600;}
@media(max-width:900px){.reading-grid{grid-template-columns:1fr;gap:18px;}.reading-item{grid-template-columns:1fr;gap:6px;}.reading-item + .reading-item{border-left:0;border-top:1px solid #739bc0;padding-left:0;padding-top:18px;}}

</style>''', unsafe_allow_html=True)

def read(name):
    path=OUT/(name+'.csv')
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def section(kicker,title,description):
    st.markdown(f'<div class="section-kicker">{escape(kicker)}</div><div class="section-title">{escape(title)}</div><div class="section-desc">{escape(description)}</div>',unsafe_allow_html=True)
    if show_guide:
        question,reading,next_step=GUIDES[NAV.index(page)]
        items = [('① 여기서 알 수 있어요',question),('② 이렇게 읽으세요',reading),('③ 다음에 확인하세요',next_step)]
        cards = ''.join(f'<div class="reading-item"><h3>{escape(heading)}</h3><p>{escape(text)}</p></div>' for heading,text in items)
        st.markdown(f'<div class="reading-guide"><div class="reading-grid">{cards}</div></div>',unsafe_allow_html=True)

_panel_number=0
def panel():
    global _panel_number
    _panel_number+=1
    return st.container(border=True,key=f'panel_{_panel_number}')


def note(text):
    st.markdown(f'<div class="note">{escape(text)}</div>',unsafe_allow_html=True)

def chart(fig, key=None, height=400):
    fig.update_layout(template='plotly_dark',height=height,margin=dict(l=18,r=20,t=55,b=45),
                      paper_bgcolor='#142940',plot_bgcolor='#142940',colorway=COLORS,
                      font=dict(family='Malgun Gothic, Segoe UI, sans-serif',size=15,color='#edf0f5'),
                      legend=dict(orientation='h',y=1.16,x=0,title_text='',font=dict(size=14,color='#ffffff')),hoverlabel=dict(bgcolor='#16324c',font_color='white'))
    fig.update_xaxes(gridcolor='#29445f',zerolinecolor='#58799e')
    fig.update_yaxes(gridcolor='#29445f',zerolinecolor='#58799e')
    for trace in fig.data:
        if trace.type == 'scatter':
            trace.line.width = 3
            if trace.marker.size is None: trace.marker.size = 9
    st.plotly_chart(fig,width='stretch',key=key,theme=None,config={'displaylogo':False})

def detail(name, label='분석 원본·CSV 다운로드'):
    d=read(name)
    with st.expander(label):
        if d.empty: st.caption('아직 생성된 결과가 없습니다.')
        else:
            st.dataframe(d,width='stretch',hide_index=True)
            st.download_button('CSV 다운로드',d.to_csv(index=False).encode('utf-8-sig'),name+'.csv',key='download_'+name)

if not (OUT/'audit.json').exists():
    st.error('분석 결과를 찾을 수 없습니다. 프로젝트에서 scripts/run_v2.py를 실행하세요.'); st.stop()
audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))
k=pd.read_csv(ROOT/'data/processed/wafer_kpis.csv')
fdc=read('fdc')
FLAGS=['t2_alert','spe_alert','isolation_alert']
fdc['signal_count']=fdc[FLAGS].astype(bool).sum(axis=1)

with st.sidebar:
    st.markdown('<div class="brand">BOSCH / ETCH</div><div class="brand-sub">PROCESS ENGINEERING WORKSPACE</div>',unsafe_allow_html=True)
    page=st.radio('분석 워크스페이스',NAV,label_visibility='collapsed')
    show_guide=st.toggle('처음 보는 사람을 위한 설명',value=True)
    st.divider()
    st.caption('진단 대상 선택')
    lot=st.selectbox('실험 묶음 (Lot)',sorted(k.lot_number.unique()),format_func=lambda n:f'Lot {n:02d}',help='같은 실험 묶음에 속한 웨이퍼를 함께 살펴봅니다. 다른 Lot는 실험 조건이 다를 수 있습니다.')
    wafer=st.selectbox('확인할 원판 (Wafer)',k.loc[k.lot_number==lot,'wafer_id'],help='웨이퍼는 반도체 공정을 진행하는 얇은 원판입니다. 선택하면 해당 원판의 식각량과 장비 신호를 확인합니다.')
    chosen=k[k.wafer_id==wafer].iloc[0]
    st.caption('실험 전 장비 준비 조건 (Conditioning)')
    st.write(str(chosen.conditioning_code).strip()+' · '+str(chosen.conditioning_surface))
    st.divider()
    st.caption('PUBLIC DATA · RESEARCH MODE')
    st.caption('저장된 실험 결과를 탐색합니다. 실시간 장비 연결이나 양산 합격·불합격 판정이 아닙니다.')
    with st.expander('용어를 몰라도 괜찮아요'):
        st.markdown('''- **식각**: 재료를 깎아내는 공정입니다. 여기서는 얼마나 깎였는지 봅니다.
- **μm**: 길이 단위입니다. 1 μm는 0.001 mm입니다.
- **비균일도(CV)**: 위치마다 깎인 양이 얼마나 다른지 나타냅니다. 작을수록 고르게 깎였다는 뜻이지, 무조건 좋은 제품이라는 뜻은 아닙니다.
- **관리한계**: 비교용 데이터로 만든 통계 기준선입니다. 제품의 합격 기준과 다릅니다.
- **검토 신호**: 기준을 벗어나 다시 살펴볼 필요가 있다는 표시입니다. 고장 판정은 아닙니다.
- **선택비**: 여기서는 평균 Si 식각량을 평균 산화막 식각량으로 나눈 값입니다.
- **학습 / 평가**: 모델을 만드는 데이터 / 모델을 시험하는 별도 데이터입니다.
- **미학습 Lot 평가**: 시험할 Lot 전체를 모델 학습에서 빼고 예측하는 방식입니다.''')

GUIDES = [
    ('어떤 실험 묶음과 웨이퍼를 먼저 살펴볼지 알 수 있습니다.', '노란 막대는 검토 신호가 있는 원판 수입니다. 신호가 없더라도 정상이라고 보장되지는 않습니다.', '왼쪽에서 Lot와 Wafer를 고른 다음 장비 신호와 식각 위치 지도를 함께 보세요.'),
    ('같은 Lot 안에서 깎인 양이나 고른 정도가 이전보다 달라졌는지 봅니다.', '가로축은 웨이퍼 순서, 세로축은 선택한 품질 값입니다. 선 밖의 점은 기준에서 벗어난 관측입니다.', '변화가 생긴 웨이퍼의 장비 신호를 확인하세요. 기준선 자체가 충분히 안정적인지도 검토해야 합니다.'),
    ('여러 장비 센서의 조합이 비교 데이터와 얼마나 다른지 봅니다.', '카드의 1.00배는 비교 기준입니다. 1보다 크면 기준 초과, 2배면 점수가 기준의 두 배라는 뜻입니다. 고장 확률이 아닙니다.', '기여도가 큰 센서를 확인하고 식각 지도·장비 이력과 대조하세요. 자동으로 조건을 바꾸라는 뜻은 아닙니다.'),
    ('공정 초반의 센서 기록으로 최종 식각 결과를 어느 정도 맞힐 수 있는지 봅니다.', 'MAE는 평균적으로 얼마나 빗나갔는지입니다. 작을수록 정확합니다. 회색 기준 모델보다 오차가 줄었는지 비교하세요.', '공정을 일찍 볼 때와 끝에 가까울 때의 오차를 비교하세요. 실제 계측을 대체할 만큼 검증된 것은 아닙니다.'),
    ('모델이 왜 그 값을 예측했는지, 어떤 Lot에서 크게 틀렸는지 봅니다.', '기여도가 양수면 기준 예측보다 높이는 방향, 음수면 낮추는 방향입니다. 잔차 0은 실측과 예측이 같다는 뜻입니다.', '특정 Lot에서 오차가 몰리는지 확인하세요. 예측에 영향이 큰 센서가 실제 원인인 것은 아닙니다.'),
    ('한 원판 안에서 어느 위치가 더 많이 또는 적게 깎였는지 봅니다.', '각 점은 실제 측정 위치입니다. 오른쪽 색상 눈금으로 식각량을 읽으세요. 색 범위는 선택한 원판에 맞춰 바뀝니다.', '중심·가장자리 또는 한 방향으로 치우치는지 보세요. 다른 원판과는 색만 비교하지 말고 수치도 비교하세요.'),
    ('선택 웨이퍼의 장비 신호 중 무엇부터 점검할지 봅니다. 전체 연구 가설은 맨 아래 별도 상세보기입니다.', 'SPE는 기존 센서 관계로 설명되지 않는 차이입니다. 비중은 그 차이에 각 센서가 얼마나 기여했는지이며, 고장 확률이나 원시값의 변화율이 아닙니다.', '후보 센서의 실제 기록을 먼저 확인하세요. 제어 인자와 허용범위가 확인된 경우에만 후속 실험 초안을 검토합니다.'),
    ('플라즈마에서 나온 빛의 기록을 얼마나 확보했는지 확인합니다.', 'OES는 빛을 파장별로 나눠 보는 계측입니다. 현재는 한 웨이퍼의 요약만 있어 일반적인 성능을 말할 수 없습니다.', '여러 Lot의 원본과 센서 시간 정렬을 확보해야 센서만 쓸 때보다 도움이 되는지 비교할 수 있습니다.'),
    ('이 화면의 결과가 어떤 원본과 검사를 바탕으로 만들어졌는지 확인합니다.', '원판 수·계측점 수는 실제 분석 범위입니다. 체크섬 일치는 원본 파일이 바뀌지 않았는지 확인한 결과입니다.', '결과를 보고서에 쓸 때 표본 수, 미제공 정보, 검증 범위를 함께 기록하세요.')
]

st.markdown(f'''<div class="hero"><div class="eyebrow">SEMICONDUCTOR PROCESS ENGINEERING</div>
<h1>{TITLE}</h1><p>얼마나 고르게 깎였을까요? 장비 신호가 달라졌을까요? 실제 실험 기록을 함께 보며 확인합니다.</p>
<span class="pill">공개 실험 데이터</span><span class="pill">Lot 단위 검증</span><span class="pill">분석 결과 탐색 · V2</span></div>''',unsafe_allow_html=True)
st.markdown(f'<div class="context"><span>진단 대상 <strong>LOT {int(lot):02d}</strong></span><span>WAFER <strong>{escape(wafer)}</strong></span><span>{escape(str(chosen.conditioning_code).strip())} · {escape(str(chosen.conditioning_surface))}</span><span>전체 표본 {audit["wafers"]} wafer / {audit["lots"]} lot</span></div>',unsafe_allow_html=True)

def wafer_map():
    m=pd.read_csv(ROOT/'data/raw/Si_Oxide_etch_89_points.csv')
    m=m[m.experiment_key==wafer].copy()
    m['X (mm)']=m.X/1000; m['Y (mm)']=m.Y/1000
    fig=px.scatter(m,x='X (mm)',y='Y (mm)',color='si_etch',color_continuous_scale=['#fff3aa','#ffd048','#ff8c24','#f04424','#a91624'],labels={'si_etch':'Si 식각 (μm)'})
    fig.update_traces(marker=dict(size=16,line=dict(width=1.1,color='white')))
    fig.add_shape(type='circle',x0=-100,y0=-100,x1=100,y1=100,line=dict(color='#a7bdcc',width=1.3))
    fig.update_xaxes(range=[-110,110],showgrid=False); fig.update_yaxes(range=[-110,110],scaleanchor='x',scaleratio=1,showgrid=False)
    fig.update_coloraxes(colorbar=dict(title='Si 식각량 (μm)',thickness=20,tickfont=dict(size=14,color='#ffffff')))
    return fig

if page==NAV[0]:
    section('01 / OVERVIEW','공정 현황과 검토 우선순위','전체 Lot의 통계 신호를 확인한 뒤, 좌측에서 웨이퍼를 선택해 장비·품질 근거를 함께 살펴보세요.')
    a,b,c,d=st.columns(4)
    a.metric('분석 웨이퍼',f'{audit["wafers"]}',f'{audit["lots"]}개 Lot',delta_color='off')
    b.metric('다시 살펴볼 웨이퍼',f'{int((fdc.signal_count>0).sum())} / {len(fdc)}','3가지 검사 중 하나 이상 신호',delta_color='off',help='장비 신호 검사 기준을 하나 이상 넘은 웨이퍼 수입니다. 불량 개수가 아닙니다.')
    c.metric('세 검사 모두 신호',str(int((fdc.signal_count==3).sum())),'우선 검토 대상 · 고장 확정 아님',delta_color='off')
    d.metric('선택 웨이퍼 평균 식각',f'{chosen.mean_si_etch_um:.3f} μm',f'CV 비균일도 {chosen.cv_si_nonuniformity_pct:.2f}%',delta_color='off')
    signals=int(fdc.loc[fdc.wafer_id==wafer,'signal_count'].iloc[0])
    note(f'선택한 원판은 평균 {chosen.mean_si_etch_um:.3f} μm 깎였습니다. 장비 신호 검사 3개 중 {signals}개에서 기준을 넘었습니다. '+('장비 신호 화면에서 어떤 센서가 달라졌는지 먼저 확인해 보세요.' if signals else '이번 검사에서는 기준 초과가 없었습니다. 이것만으로 품질이 정상이라고 판정할 수는 없습니다.'))
    st.write('')
    left,right=st.columns([1,1],gap='medium')
    with left,panel():
        st.subheader('전체 Lot · 검토 신호 분포')
        dist=fdc.assign(상태=np.where(fdc.signal_count>0,'검토 신호 있음','검출 신호 없음'))
        dist=dist.groupby(['lot_number','상태']).size().reset_index(name='웨이퍼 수')
        dist['Lot']=dist.lot_number.map(lambda n:f'{n:02d}')
        chart(px.bar(dist,x='Lot',y='웨이퍼 수',color='상태',color_discrete_map={'검토 신호 있음':'#ffad55','검출 신호 없음':'#e2e5eb'}),height=440)
        st.caption('검사 기준을 하나 이상 넘은 웨이퍼 수입니다. 불량 개수가 아닙니다.')
    with right,panel():
        st.subheader('선택 웨이퍼 · 어디가 더 깎였나요?')
        chart(wafer_map(),height=440)
        st.caption('노랑 → 주황 → 빨강: 식각량 증가. 빨강은 불량 표시가 아닙니다. 선택 원판마다 색 범위가 달라집니다.')
    with panel():
        st.subheader('선택 Lot · 웨이퍼별 검토 목록')
        queue=fdc[fdc.lot_number==lot].merge(k[['wafer_id','mean_si_etch_um','cv_si_nonuniformity_pct']],on='wafer_id').sort_values(['signal_count','wafer_id'],ascending=[False,True])
        queue['검토 신호']=queue.signal_count.map(lambda n:f'{n}개 검사에서 신호')
        st.dataframe(queue[['wafer_id','검토 신호','mean_si_etch_um','cv_si_nonuniformity_pct']].rename(columns={'wafer_id':'웨이퍼',**LABELS}),hide_index=True,width='stretch',column_config={'평균 Si 식각량 (μm)':st.column_config.NumberColumn(format='%.3f'),'CV 비균일도 (%)':st.column_config.NumberColumn(format='%.2f')})
        st.caption('신호 수 순으로 정렬했습니다. 왼쪽 Wafer 선택에서 확인할 원판을 바꾸세요.')
        with st.expander('검사별 상세 신호 보기'):
            st.dataframe(queue[['wafer_id','t2_alert','spe_alert','isolation_alert']].rename(columns={'wafer_id':'웨이퍼','t2_alert':'T²','spe_alert':'SPE','isolation_alert':'Isolation Forest'}),hide_index=True,width='stretch')
    with st.expander('다음 단계 · 엔지니어링 검토 순서'):
        st.write('① 품질 변화 확인 → ② 장비 신호와 식각 지도 대조 → ③ 원인 후보 검토와 후속 실험')
        st.caption('OES 다중 Lot 검증은 아직 대기 상태입니다.')
    note('관리한계는 제품 규격이 아닙니다. 기준 공정의 안정성과 실제 고장 라벨이 확보되지 않았으므로 통계 신호를 점검 근거로 사용하세요.')

elif page==NAV[1]:
    section('02 / STATISTICAL PROCESS CONTROL','품질 변동을 시간 순서로 읽기','선택 Lot의 초반 5개를 고정 기준으로 사용합니다. 이후 웨이퍼의 변동을 세 관리도로 비교합니다.')
    d=read('spc'); target=st.selectbox('관찰할 품질 지표',list(d.target.unique()),format_func=lambda v:LABELS.get(v,v))
    d=d[(d.lot_number==lot)&(d.target==target)].copy()
    if d.empty: note('이 Lot은 기준 5개 이후의 관측이 부족하여 관리도를 표시하지 않습니다.')
    else:
        d['Wafer']=d.wafer_id.str[-2:]
        note(f'이 Lot의 기준 이후 웨이퍼 {len(d)}개 중 {int(d.i_alert.sum())}개가 개별값 관리도의 기준을 벗어났습니다. 초반 5개는 비교 기준을 만드는 데 사용했으며, 이 그래프의 감시 대상에는 포함하지 않았습니다.')
        cols=st.columns(3)
        for col,flag,label in zip(cols,['i_alert','ewma_alert','cusum_alert'],['I 관리도','EWMA','CUSUM']): col.metric(label+' 신호',f'{int(d[flag].sum())} / {len(d)}')
        with panel():
            st.subheader('개별값 · I 관리도')
            fig=go.Figure()
            for c,label,color,dash in [('value','관측값','#ffad55','solid'),('center','기준 평균','#e2e5eb','dot'),('lcl','하한','#f2bc68','dash'),('ucl','상한','#f2bc68','dash')]:
                fig.add_trace(go.Scatter(x=d.Wafer,y=d[c],name=label,mode='lines+markers' if c=='value' else 'lines',line=dict(color=color,dash=dash,width=2)))
            fig.update_yaxes(title=LABELS.get(target,target)); chart(fig)
        a,b=st.columns(2)
        with a,panel():
            st.subheader('작은 평균 변화 · EWMA')
            chart(px.line(d,x='Wafer',y=['ewma','ewma_lcl','ewma_ucl'],labels={'value':'EWMA','variable':'계열'}),height=280)
        with b,panel():
            st.subheader('누적 변화 · CUSUM')
            chart(px.line(d,x='Wafer',y=['cusum_plus','cusum_minus','cusum_limit'],labels={'value':'누적 점수'}),height=280)
        with st.expander('이동범위 · MR 관리도'):
            chart(px.line(d,x='Wafer',y=['mr','mr_ucl']))
        if show_guide:
            st.caption('I: 한 번의 값이 크게 달라졌는지 · EWMA: 최근 값에 더 비중을 두어 서서히 변하는지 · CUSUM: 작은 변화가 같은 방향으로 쌓이는지 · MR: 바로 앞 웨이퍼와의 차이가 커졌는지')
    note('5개 기준점은 안정 공정 인증에 부족합니다. wafer 번호는 처리순서의 대리 변수이며, 본 관리도는 탐색적 분석입니다.')
    detail('spc')

elif page==NAV[2]:
    section('03 / FAULT DETECTION','장비 신호의 이탈과 기여 센서','목표 Lot를 학습에서 제외한 PCA·Isolation Forest 결과입니다. 각 점수와 훈련 기준의 비율을 비교합니다.')
    selected=fdc[fdc.wafer_id==wafer].iloc[0]
    if show_guide:
        st.caption('T²: 여러 센서 조합의 위치가 다른지 · SPE: 기존 센서 관계로 설명되지 않는 부분이 큰지 · Isolation Forest: 다른 기록과 쉽게 구분될 만큼 특이한지')
    for col,score,limit,label in zip(st.columns(3),['t2','spe','isolation_score'],['t2_limit','spe_limit','isolation_limit'],['T² · 상관구조 내 이탈','SPE · 복원 잔차','Isolation Forest']):
        ratio=selected[score]/selected[limit] if selected[limit]>0 else np.nan
        col.metric(label,f'{ratio:.2f} ×', '훈련 기준 초과' if ratio>1 else '훈련 기준 이내',delta_color='off')
    a,b=st.columns([1.1,1])
    with a,panel():
        st.subheader('전체 웨이퍼 · 다변량 이탈')
        plot=fdc.copy(); plot['T² / 기준']=plot.t2/plot.t2_limit; plot['SPE / 기준']=plot.spe/plot.spe_limit
        fig=px.scatter(plot,x='T² / 기준',y='SPE / 기준',color='signal_count',hover_name='wafer_id',log_x=True,log_y=True,color_continuous_scale=['#87a9c9','#f2bc68'],labels={'signal_count':'신호 수'})
        fig.add_vline(x=1,line_dash='dash',line_color='#9caebe'); fig.add_hline(y=1,line_dash='dash',line_color='#9caebe')
        chart(fig)
        st.caption('로그 축 · 점선은 훈련 점수의 95분위수입니다. 실고장 경계나 확률이 아닙니다.')
    with b,panel():
        st.subheader('선택 웨이퍼 · SPE 기여 상위 10개')
        d=read('fdc_contributions'); d=d[d.wafer_id==wafer].nlargest(10,'spe_contribution').sort_values('spe_contribution')
        d['센서·Phase']=d.feature.str.replace('__',' · ',regex=False)
        chart(px.bar(d,x='spe_contribution',y='센서·Phase',orientation='h',labels={'spe_contribution':'SPE 기여도'}))
    detail('fdc_conditioning_sensitivity','같은 Conditioning 기준의 민감도 확인')
    detail('fdc','점수·학습 Lot·기준값 원본')
    note('기여도는 이상 설명의 후보입니다. 센서 점검과 장비 이력 확인 없이 원인으로 확정하지 마세요.')

elif page==NAV[3]:
    section('04 / VIRTUAL METROLOGY','공정 초반 데이터로 최종 품질 예측','동일한 88개 웨이퍼를 10/30/50/100 명목 cycle에서 비교한 미학습 Lot 평가입니다.')
    d=read('vm_metrics'); target=st.selectbox('예측 품질 지표',d.target.unique(),format_func=lambda v:LABELS.get(v,v))
    models=st.multiselect('비교 모델',list(d.model.unique()),default=['Median','RandomForest'],format_func=lambda m:{'Median':'단순 기준 · 학습값의 중앙값','RandomForest':'센서 기반 예측 · Random Forest','Ridge':'선형 예측 · Ridge'}[m])
    if show_guide:
        st.caption('명목 cycle은 공개 공정 시간표로 계산한 진행 시점입니다. 실제 완료 횟수를 직접 확인한 값은 아닙니다. R²는 별도 원본 표에서 볼 수 있으며, 음수이면 평가 데이터의 평균값 예측보다도 오차가 큽니다.')
    horizon=st.selectbox('비교할 관측 시점',[10,30,50,100],index=3,format_func=lambda n:f'{n} 명목 cycle')
    a,b=st.columns([1,1])
    with a,panel():
        st.subheader('관측 시점별 예측 오차')
        plot=d[(d.target==target)&d.model.isin(models)].copy(); plot['명목 cycle']=plot.feature_set.str.replace('prefix_','').astype(int); plot=plot.sort_values('명목 cycle')
        if plot.empty: note('비교할 모델을 선택하세요.')
        else: chart(px.line(plot,x='명목 cycle',y='mae',color='model',line_dash='model',markers=True,labels={'mae':'평균 예측 오차 (MAE)','model':'모델'},color_discrete_map={'Median':'#e2e5eb','RandomForest':'#ffad55','Ridge':'#f2bc68'}))
    with b,panel():
        st.subheader('실측값과 예측값')
        p=read('vm_oof')
        p=p[(p.target==target)&(p.feature_set==f'prefix_{horizon}')&p.model.isin(models)]
        if not p.empty:
            fig=px.scatter(p,x='observed',y='prediction',color='model',symbol='model',hover_name='wafer_id',labels={'observed':'실제로 측정한 값','prediction':'모델이 예상한 값','model':'모델'},color_discrete_map={'Median':'#e2e5eb','RandomForest':'#ffad55','Ridge':'#f2bc68'})
            low=min(p.observed.min(),p.prediction.min()); high=max(p.observed.max(),p.prediction.max())
            fig.add_shape(type='line',x0=low,y0=low,x1=high,y1=high,line=dict(color='#e2e5eb',dash='dash'))
            chart(fig)
            st.caption('점선은 실측과 예측이 같은 위치입니다. 선보다 위면 과대 예측, 아래면 과소 예측입니다.')
    rf=d[(d.target==target)&(d.model=='RandomForest')&(d.feature_set==f'prefix_{horizon}')]
    if not rf.empty:
        unit='μm' if target=='mean_si_etch_um' else '%p'
        note(f'{horizon} 명목 cycle의 Random Forest는 미학습 Lot에서 평균 {rf.mae.iloc[0]:.3f} {unit}만큼 빗나갔습니다. 이는 전체 평가 표본의 평균 오차이며, 모든 원판의 오차가 이 범위 안이라는 뜻은 아닙니다.')
    note('Ridge는 일부 미학습 Lot에서 큰 외삽 오류를 보입니다. 비교 모델에서 Ridge를 선택하거나 원본 표에서 실패 수치를 확인할 수 있습니다. RF 나무 예측 분산은 보정된 예측구간이 아닙니다.')
    detail('vm_metrics','모든 모델의 MAE·R²·분산 범위 포함률')
    detail('vm_oof','웨이퍼별 예측·잔차·훈련 분포 이탈')

elif page==NAV[4]:
    section('05 / MODEL EXPLANATION','예측에 영향을 준 신호와 Lot별 잔차','선택 웨이퍼의 선형 SHAP와 평가 Lot의 오차를 함께 검토합니다.')
    a,b=st.columns([1.2,1])
    with a,panel():
        st.subheader('선택 웨이퍼 · 예측 기여')
        d=read('linear_shap'); d=d[d.wafer_id==wafer].copy(); d['abs']=d.shap_value.abs()
        d=d.nlargest(12,'abs').sort_values('shap_value'); d['방향']=np.where(d.shap_value>=0,'예측 증가','예측 감소')
        chart(px.bar(d,x='shap_value',y='feature',color='방향',orientation='h',color_discrete_map={'예측 증가':'#ffad55','예측 감소':'#f2bc68'},labels={'shap_value':'기여도 (μm)','feature':'센서 특징'}),height=430)
    with b,panel():
        st.subheader('Lot별 모델 잔차')
        d=read('explain_oof')
        chart(px.box(d,x='lot_number',y='residual',color='model',labels={'lot_number':'Lot','residual':'실측 − 예측 (μm)','model':'모델'}),height=430)
    note('훈련 집단을 배경으로 한 interventional linear SHAP입니다. 상관된 센서의 인과 효과나 조정해야 할 공정 조건을 뜻하지 않습니다.')
    detail('permutation_importance','평가 Lot 내 permutation 중요도')
    detail('residual_by_lot')

elif page==NAV[5]:
    section('06 / SPATIAL DIAGNOSTICS','웨이퍼 안에서 식각 편차의 방향 찾기','연속 식각량 89점을 기반으로 방향 기울기·반경 패턴·국부 잔차를 확인합니다.')
    a,b=st.columns([1.2,1])
    with a,panel():
        st.subheader(wafer+' · Si 식각 맵'); chart(wafer_map(),height=540)
        st.caption('노랑은 적게, 빨강은 많이 깎인 위치입니다. 빨강 자체가 불량을 뜻하지 않습니다.')
    with b:
        st.metric('중심 − 가장자리',f'{chosen.center_minus_edge_si_um:+.3f} μm')
        st.caption('양수: 중심이 더 많이 깎임 · 음수: 가장자리가 더 많이 깎임')
        c,d=st.columns(2); c.metric('좌 − 우',f'{chosen.left_minus_right_si_um:+.3f} μm'); d.metric('상 − 하',f'{chosen.top_minus_bottom_si_um:+.3f} μm')
        st.caption('좌−우가 양수면 왼쪽, 상−하가 양수면 위쪽이 더 많이 깎였습니다.')
        spatial=read('spatial'); s=spatial[spatial.wafer_id==wafer].iloc[0]
        st.metric('국부 잔차 RMS',f'{s.local_residual_rms:.3f} μm')
        st.caption('큰 방향·반경 패턴을 설명한 뒤에도 남는 위치별 차이의 크기입니다. 합격 기준은 아닙니다.')
        note('방향 편차는 장비·열·가스 분포와 계측 편차를 함께 검토할 근거입니다. 공간 상관이나 패턴만으로 불량·원인을 확정하지 않습니다.')
    detail('spatial','공간 기울기·Moran I·다중검정 결과')

elif page==NAV[6]:
    section('07 / ROOT CAUSE REVIEW','선택 웨이퍼의 점검 후보와 전체 연구 가설','위쪽은 선택에 따라 바뀌는 개별 FDC 근거, 아래쪽은 전체 88개 웨이퍼의 고정된 관계 분석입니다.')
    st.subheader('1. 지금 선택한 웨이퍼 · '+wafer)
    score=fdc[fdc.wafer_id==wafer].iloc[0]
    a,b,c=st.columns(3)
    a.metric('SPE / 비교 기준',f'{score.spe/score.spe_limit:.2f}배' if score.spe_limit>0 else '계산 불가')
    b.metric('평균 Si 식각량',f'{chosen.mean_si_etch_um:.3f} μm')
    c.metric('CV 비균일도',f'{chosen.cv_si_nonuniformity_pct:.2f}%')
    note(f"비교 대상: 이 Lot를 제외한 {int(score.training_n)}개 웨이퍼로 학습한 PCA입니다. 학습 Lot: {score.training_lots}. 서로 다른 실험 조건이 섞여 있으며 정상 인증 집단은 아닙니다.")
    local,reason=wafer_candidates(wafer,fdc,read('fdc_contributions'),read('rca'))
    st.write(reason)
    if not local:
        note('개별 추천 근거 부족 · '+reason)
    else:
        for rank,(col,item) in enumerate(zip(st.columns(len(local)),local),1):
            with col,panel():
                st.markdown(f'### 점검 후보 {rank}')
                explanation=sensor_help(item['sensor'])
                st.markdown('**'+explanation['title']+'**')
                st.code(item['sensor'],language=None,wrap_lines=True)
                st.markdown('<div class="sensor-tags">'+''.join('<span class="sensor-tag">'+escape(t)+'</span>' for t in explanation['tags'])+'</div>',unsafe_allow_html=True)
                st.write(explanation['meaning'])
                st.caption('명칭 기반 설명 · 정확한 위치·단위는 장비 문서 확인 필요')
                st.divider()
                st.metric('이 원판의 SPE 중 차지하는 비중',f"{item['share']:.1f}%")
                st.caption(f"기여도 합계 {item['value']:.3f} · 센서별 평균·변동·drift와 두 Phase의 잔차를 합산")
                stat,sensor,phase=item['feature'].split('__')
                st.write('가장 큰 기여: '+{'phase_mean':'단계 평균','cycle_to_cycle_std':'cycle 간 변동','linear_drift_per_cycle':'cycle 진행에 따른 변화'}.get(stat,stat)+' / '+{'etch':'식각 단계','passivation':'보호막 형성 단계'}.get(phase,phase))
                if item['q'] is None:
                    st.caption('전체 식각량 상관분석: 대응하는 평균 센서 결과 없음')
                else:
                    st.caption(f"별도 전체 연구 근거: 평균 센서 r={item['r']:+.3f}, q={item['q']:.4f}. 개별 추천 순위에는 사용하지 않습니다.")
        with st.expander('선정 방법과 해석 범위'):
            st.write('선택 웨이퍼의 SPE가 훈련 95분위수 기준을 넘을 때만, 해당 웨이퍼의 센서별 잔차 제곱 기여도를 합산해 상위 3개를 표시합니다. RF·온도·가스로 후보를 강제하지 않습니다.')
            st.write('비중은 SPE 안에서의 비율이며 고장 확률이 아닙니다. 원시 센서값의 부호 정보는 없어 증가·감소를 판단하지 않습니다. 같은 센서가 여러 웨이퍼에서 반복될 수도 있습니다. 개별 센서의 유의성이나 추천 안정성은 검증되지 않았습니다.')
        sensor=st.selectbox('이 웨이퍼에서 자세히 점검할 센서',[i['sensor'] for i in local],key='local_candidate_'+wafer)
        item=next(i for i in local if i['sensor']==sensor)
        st.subheader('2. 선택 센서의 점검과 조건부 후속 실험')
        with panel():
            st.markdown('### '+sensor+' · 먼저 기록 확인')
            explanation=sensor_help(sensor)
            st.markdown('**핵심 점검 키워드**')
            st.write(explanation['check'])
            st.write(item['family']['check'] if item['family'] else '센서의 실제 의미·단위·교정 상태와 원본 Trace를 먼저 확인하세요. 같은 시점의 recipe·장비 이력을 대조해야 합니다.')
            st.caption('해석 주의: '+explanation['caution'])
            st.caption('이 센서가 식각 편차의 원인이라고 확인된 것은 아닙니다. 먼저 기록상 변화가 재현되는지 확인하세요.')
        if item['family']:
            family=item['family']
            note('실험 제안 적용 전: '+family['gate'])
            with st.expander('장비 확인 후 검토할 실험 초안 · 자동 실행 조건 아님'):
                runs=proposed_runs(family['key'])
                runs.insert(0,'점검 센서',sensor); runs.insert(0,'검토 출발 웨이퍼',wafer)
                render_experiment(family,wafer,sensor,runs)
        else:
            note('이 센서에 대응하는 제어 인자와 실험안이 정의되지 않았습니다. RF·온도·가스 실험을 임의로 연결하지 않으며, 현재는 점검만 제안합니다.')
    st.divider()
    with st.expander('3. 전체 88개 웨이퍼의 연구 가설 · Lot/Wafer 선택과 무관',expanded=False):
        note('분석 범위: 전체 88개 웨이퍼의 평균 Si 식각량입니다. 왼쪽에서 선택한 한 웨이퍼의 고장 원인을 추천하는 화면은 아닙니다. 실험 제안은 엔지니어링 검토용 초안입니다.')
        evidence=read('rca')
        candidates=recommend(evidence)
        st.subheader('1. 우선 확인할 후보')
        st.caption('RF · 온도 · 가스의 세 묶음별 대표입니다. 카드 순서는 원인 가능성 순위가 아닙니다.')
        if not candidates:
            note('현재 기준을 통과한 후보가 없습니다. 추천을 억지로 생성하지 않습니다.')
        else:
            for col,candidate in zip(st.columns(len(candidates),gap='medium'),candidates):
                with col,panel():
                    st.markdown('### '+candidate['title'])
                    st.caption('관찰된 대표 센서')
                    st.code(candidate['feature'].replace('__mean',''),language=None,wrap_lines=True)
                    direction='많아지는' if candidate['r']>0 else '적어지는'
                    st.write(f"센서값이 높을수록 식각량이 {direction} 경향이 관찰됐습니다.")
                    st.markdown(f"**관계 r = {candidate['r']:+.3f}** · q = {candidate['q']:.4f}")
                    st.caption('Lot·처리순서 조정 후의 관계이며, 원인 확정이나 개선 효과가 아닙니다.')
            with st.expander('왜 이 후보가 추천됐나요? · 선정 기준'):
                st.write('미리 정한 RF·히터·가스 묶음마다 q ≤ 0.05인 센서 중 |부분 상관 r|이 가장 큰 센서 하나를 선택했습니다. 해당 기준을 통과한 센서가 없는 묶음은 표시하지 않습니다.')
                st.write('전체 센서의 원인 확률 순위가 아닙니다. 예를 들어 압력·헬륨 등 이 세 묶음 밖의 신호는 아래 전체 근거 표에서 확인할 수 있습니다. 대표 센서 선택의 재현성은 별도 검증되지 않았습니다.')
                st.write('q값은 여러 센서를 동시에 검사한 점을 반영한 값입니다. 원인일 확률을 뜻하지 않습니다. 검정은 Lot 내 잔차를 바꿔 놓을 수 있다는 가정을 사용합니다.')
            st.subheader('2. 후보를 선택해 점검과 실험을 이어 보세요')
            selected_key=st.selectbox('자세히 확인할 후보',[c['key'] for c in candidates],format_func=lambda key:next(c['title'] for c in candidates if c['key']==key))
            selected=next(c for c in candidates if c['key']==selected_key)
            with panel():
                st.markdown('### 먼저 할 일 · 실제 장비 기록 확인')
                st.write(selected['check'])
                st.caption(selected['limitation'])
            st.subheader('3. 선택 후보에 맞춘 후속 실험 제안')
            note('실행 전 확인 필요: '+selected['gate'])
            with panel():
                st.markdown('### 확인할 질문')
                st.write(selected['hypothesis'])
                left,right=st.columns(2,gap='large')
                with left:
                    st.markdown('**바꿀 조건 — 한 번에 하나**')
                    st.write(selected['factor'])
                    st.markdown('**같게 유지하고 기록할 조건**')
                    st.write(selected['fixed'])
                with right:
                    st.markdown('**측정할 결과**')
                    st.write('평균 Si 식각량, CV 비균일도, 선택비. 가능하면 동일한 89점 위치에서 측정합니다.')
                    st.markdown('**함께 남길 장비 기록**')
                    st.write(selected['extra'])
            a,b,c=st.columns(3)
            a.metric('초기 검증 설계','3수준 × 3묶음')
            b.metric('선택 후보의 제안 횟수','9회')
            c.metric('실행 상태','미실행')
            st.write('각 실험 묶음에서 낮음·기준·높음 조건을 한 번씩 무작위 순서로 수행하는 초안입니다. 모든 후보에 9회를 무조건 수행하라는 뜻은 아닙니다.')
            st.caption('실제 수치·단위·묶음 정의는 장비 검토 후 확정합니다. 9회가 충분한지는 측정 반복성, 기대 변화와 실험 비용을 보고 따로 판단해야 합니다. 이 초기 설계로 여러 인자의 교호작용을 검증할 수는 없습니다.')
            runs=proposed_runs(selected_key)
            with st.expander('선택 후보의 9회 실험 순서 · 아직 설정값 없음'):
                st.dataframe(runs,hide_index=True,width='stretch')
                st.download_button('선택 후보 실험표 다운로드',runs.to_csv(index=False).encode('utf-8-sig'),f"proposed_{selected_key}_9_runs.csv",key='selected_doe_download')
            with panel():
                st.markdown('### 실험 후에는 이렇게 판단하세요')
                st.write('① 같은 조건의 반복 결과가 얼마나 흔들리는지 먼저 확인합니다. ② 조건 간 차이가 반복 측정의 흔들림보다 일관되게 큰지 평가합니다. ③ 식각량뿐 아니라 비균일도·선택비가 함께 나빠지지 않았는지 확인합니다.')
                st.caption('목표값·규격이 없으므로 여기서 합격이나 최적 조건을 정하지 않습니다. 일관된 차이가 없다면 해당 가설을 보류하고 다른 후보를 검토합니다.')
        st.divider()
        st.subheader('상세 근거와 별도 일반 실험안')
        detail('rca','전체 센서의 통계 근거 · r / p / q / 표본 수')
        with st.expander('기존 22회 DOE — 위 후보의 맞춤 추천과 별개'):
            st.write('가스 유량·RF Power·압력을 함께 검토하는 일반 2³ factorial 설계입니다. 8개 조합과 중심점 3회를 두 묶음에서 수행하도록 제안한 22회 계획이며, 위 후보별 9회 초기 실험과는 별개의 초안입니다.')
            st.caption('선택 후보와 자동으로 연결된 계획이 아닙니다. 인자 식별·허용범위·물리 수준은 미정이며 실험은 수행하지 않았습니다.')
            plan=read('doe_plan')
            st.dataframe(plan,hide_index=True,width='stretch')
            st.download_button('일반 22회 설계안 다운로드',plan.to_csv(index=False).encode('utf-8-sig'),'general_22_runs.csv',key='general_doe_download')

elif page==NAV[7]:
    section('08 / OPTICAL EMISSION','플라즈마 광방출 분석의 데이터 준비 상태','검증된 데이터 범위와 아직 확보되지 않은 분석을 명확히 구분합니다.')
    status=json.loads((OUT/'oes_status.json').read_text(encoding='utf-8'))
    a,b,c=st.columns(3); a.metric('계측과 연결된 OES',f'{status["wafers"]} wafer'); b.metric('연결 Lot',str(status['lots'])); c.metric('비교 실행 기준','3개 이상 Lot')
    st.markdown('<br><span class="status status-neutral">다중 Lot 검증 대기</span>',unsafe_allow_html=True)
    note('현재는 prototype 요약만 확인됐습니다. 다중 Lot의 센서/OES 융합 성능, Phase 시간 정렬 및 화학종 지정은 미검증입니다.')
    st.subheader('일별 원본 확보 현황')
    m=read('oes_manifest'); st.dataframe(m[['date','size_mib','local_file_present','local_size_matches']].rename(columns={'date':'실험 날짜','size_mib':'파일 크기 (MiB)','local_file_present':'원본 존재','local_size_matches':'크기 일치'}),hide_index=True,width='stretch')
    detail('oes_features','확보된 OES 특징 원본')
    detail('oes_metrics','다중 Lot 비교 결과 · 확보 시 표시')

else:
    section('09 / DATA & VALIDATION','분석 출처와 검증 이력','공개 원본 → 특징 → Lot 검증 → 진단 결과의 연결을 확인합니다.')
    a,b,c,d=st.columns(4)
    for col,label,value in [(a,'분석 웨이퍼',audit['wafers']),(b,'Lot',audit['lots']),(c,'계측점',f'{audit["measurement_rows"]:,}'),(d,'공정 Trace 그룹',audit['process_groups'])]: col.metric(label,value)
    st.subheader('선택 웨이퍼 · 가상 MES 조회')
    if (OUT/'mes.sqlite').exists():
        with closing(sqlite3.connect('file:'+str(OUT/'mes.sqlite')+'?mode=ro',uri=True)) as con:
            st.dataframe(pd.read_sql_query('SELECT * FROM wafer_diagnostics WHERE wafer_id=?',con,params=(wafer,)),width='stretch',hide_index=True)
    note('SQLite는 공개 데이터 기반 가상 MES입니다. 실제 기업 MES·장비 이력과 연동되어 있지 않습니다.')
    detail('source_hashes','원본 파일·체크섬 검증')
    detail('sql_lot_summary','Lot별 SQL 집계')
    with st.expander('분석 실행 검사 기록'):
        path=OUT/'validation.json'
        if path.exists(): st.json(json.loads(path.read_text(encoding='utf-8')))
    with st.expander('데이터 범위와 미제공 정보'): st.json(audit)

st.divider()
st.caption('BOSCH ETCH / ENGINEERING REVIEW  ·  공개 실험 데이터 기반 연구 시스템  ·  통계 신호 ≠ 고장 판정 ≠ 인과관계')
