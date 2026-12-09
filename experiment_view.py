"""Readable experiment brief; source plan and blank responses remain unchanged."""
from html import escape
import streamlit as st


def render_experiment(family, wafer, sensor, runs):
    st.markdown('''<style>
    .experiment-meta {display:flex;flex-wrap:wrap;gap:12px 28px;background:#0f2036;border:1px solid #739bc0;border-radius:10px;padding:16px 20px;margin-bottom:20px;color:#edf4ff;}
    .experiment-meta small {display:block;color:#d6dde7;margin-bottom:5px;}
    .experiment-grid {display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:16px 0 24px;}
    .experiment-card {background:#142940;border:1px solid #739bc0;border-radius:12px;padding:20px;}
    .experiment-card h4 {color:#fff;font-size:18px;margin:0 0 12px;padding:0;}
    .experiment-card p,.experiment-card li {color:#edf4ff;font-size:16px;line-height:1.8;}
    .experiment-card p {margin:0;}.experiment-card ul {padding-left:20px;margin:0;}
    .experiment-question {border-left:4px solid #ffad55;background:#192e46;padding:18px 22px;border-radius:8px;margin-bottom:18px;color:#fff;line-height:1.8;}
    .experiment-question b {display:block;margin-bottom:6px;color:#ffcf98;}
    .run-grid {display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:14px 0 20px;}
    .run-block {border:1px solid #739bc0;border-radius:12px;padding:18px;background:#101f34;}
    .run-block h4 {color:#fff;font-size:18px;padding:0;margin:0 0 14px;}
    .run-step {display:flex;align-items:center;justify-content:space-between;border-top:1px solid #435970;padding:12px 0;color:#edf4ff;}
    .run-level {font-weight:700;border-radius:6px;padding:4px 14px;border:1px solid #b58a59;background:#3f3021;color:#ffe2b8;}
    @media(max-width:900px){.experiment-grid,.run-grid{grid-template-columns:1fr;}}
    </style>''',unsafe_allow_html=True)
    st.markdown(f'''<div class="experiment-meta"><div><small>검토 출발 웨이퍼</small><b>{escape(wafer)}</b></div><div><small>점검 센서</small><b>{escape(sensor)}</b></div><div><small>현재 상태</small><b>장비 확인 전 · 미실행</b></div></div>
    <div class="experiment-question"><b>이 실험으로 확인할 질문</b>{escape(family['hypothesis'])}</div>''',unsafe_allow_html=True)
    fixed=''.join('<li>'+escape(part.strip())+'</li>' for part in family['fixed'].split(','))
    st.markdown(f'''<div class="experiment-grid">
    <div class="experiment-card"><h4>① 바꿀 조건 · 하나만</h4><p>{escape(family['factor'])}</p><p><strong>낮음 / 기준 / 높음</strong>의 실제 수치·단위는 설정 전입니다.</p></div>
    <div class="experiment-card"><h4>② 같게 유지할 조건</h4><ul>{fixed}</ul></div>
    <div class="experiment-card"><h4>③ 측정할 결과</h4><ul><li>평균 Si 식각량 — 얼마나 깎였는지</li><li>CV 비균일도 — 얼마나 고르게 깎였는지</li><li>선택비 — Si와 산화막이 깎인 양의 비율</li></ul></div>
    <div class="experiment-card"><h4>④ 함께 남길 장비 기록</h4><p>{escape(family['extra'])}</p><p>설정값과 실제 기록이 맞는지 대조합니다.</p></div>
    </div>''',unsafe_allow_html=True)
    st.markdown('#### 진행 순서 · 3가지 조건을 3묶음에서 비교')
    st.caption('총 9회 제안입니다. 각 묶음에서 낮음·기준·높음을 한 번씩 수행하며, 아래 순서는 무작위로 배치한 예시입니다.')
    blocks=[]
    for block,g in runs.groupby('실험 묶음',sort=True):
        steps=''.join(f'<div class="run-step"><span>{int(r["묶음 내 순서"])}번째</span><span class="run-level">{escape(r["제안 수준"])}</span></div>' for _,r in g.sort_values('묶음 내 순서').iterrows())
        blocks.append(f'<div class="run-block"><h4>실험 묶음 {int(block)}</h4>{steps}</div>')
    st.markdown('<div class="run-grid">'+''.join(blocks)+'</div>',unsafe_allow_html=True)
    st.caption('묶음은 실험을 나누는 단위이며, 실제 날짜·Lot·장비 준비 방식은 아직 정하지 않았습니다. 위 웨이퍼를 9번 재식각하라는 뜻이 아닙니다.')
    with st.expander('실행 전에 정할 항목 · 설계의 한계'):
        st.write(family['gate'])
        st.markdown('- 실제 제어 인자와 설정값의 **단위·허용범위**\n- 낮음·기준·높음의 **물리 수치**\n- 사용할 웨이퍼와 실험 묶음의 정의\n- 측정 반복성과 필요한 반복 횟수')
        st.caption('9회는 초기 초안입니다. 충분한 반복 수인지 별도 검토해야 하며, 여러 인자의 교호작용을 검증하는 설계는 아닙니다.')
    with st.expander('전체 기록용 표 · 실제 설정과 측정 결과는 아직 없음'):
        view=runs[['실험 묶음','묶음 내 순서','제안 수준','실제 설정값','평균 Si 식각량','CV 비균일도','선택비']].copy()
        view['실제 설정값']=view['실제 설정값'].fillna('설정 전')
        for name in ['평균 Si 식각량','CV 비균일도','선택비']: view[name]=view[name].fillna('측정 전')
        st.dataframe(view,hide_index=True,width='stretch')
        st.caption('표의 안내 문구와 달리 CSV에는 미정 값을 빈칸으로 저장합니다. 웨이퍼·센서 식별 정보는 다운로드에 포함됩니다.')
    st.download_button('9회 실험 기록표 다운로드 (CSV)',runs.to_csv(index=False).encode('utf-8-sig'),f'{wafer}_{sensor}_proposed.csv',key='local_doe')
