"""Transparent review suggestions, not causal findings or executable recipes."""
import numpy as np
import pandas as pd

FAMILIES = [
    dict(key='rf', title='RF 전달·매칭 상태', prefix=('SourceRF','PlatenRF'),
         why='전력 관련 신호들을 한 묶음으로 보고 먼저 확인할 대표 센서를 골랐습니다.',
         check='입사·반사 전력 기록을 함께 확인하고, 매칭 상태·센서 교정·recipe 변경 시점을 대조하세요. 반사 전력이 달라진 구간이 실제로 있는지 먼저 확인합니다.',
         hypothesis='RF 전달 상태와 식각량의 관계가 재현되는지 확인합니다. 현재 데이터는 인과관계를 입증하지 않습니다.',
         factor='엔지니어가 확인한 RF 전력 설정값 1개',
         gate='해당 센서가 어느 RF 계통인지 확인하고, 조절 가능한 설정값과 허용범위를 먼저 확정해야 합니다. 반사 전력·커패시터 계측값을 그대로 실험 설정값으로 사용하지 않습니다.',
         fixed='가스 recipe, 압력, 공정 시간·cycle, 웨이퍼 조건, 장비 준비 절차',
         extra='입사·반사 전력과 매칭 상태 기록',
         limitation='여러 RF 신호가 서로 연관될 수 있습니다. 대표 센서의 관계가 다른 신호의 영향을 대신 보여줄 수도 있습니다.'),
    dict(key='thermal',title='온도·열적 안정 상태',prefix=('Heater',),
         why='히터 센서들을 한 묶음으로 보아 비슷한 온도 후보가 중복 나열되지 않도록 했습니다.',
         check='센서 위치·교정 상태, 설정값과 실제 온도의 차이, 공정 전 대기 시간과 온도 안정화 기록을 확인하세요.',
         hypothesis='확인된 열적 조건을 바꿨을 때 식각량과 원판 내 편차가 재현성 있게 달라지는지 확인합니다.',
         factor='선택 센서에 대응하는 온도 설정값 1개',
         gate='센서 위치와 설정값의 대응 관계, 독립 제어 가능 여부를 확인해야 합니다. 독립 조절이 불가능하면 이 실험안을 적용하지 않습니다.',
         fixed='RF 설정, 가스 recipe, 압력, 공정 시간, 온도 안정화 절차, 웨이퍼 조건',
         extra='실제 온도와 안정화 시간 기록',
         limitation='장비 온도 센서값은 웨이퍼 표면 온도와 같지 않을 수 있습니다. 여러 히터의 효과를 독립적으로 구분한 결과도 아닙니다.'),
    dict(key='gas',title='가스 유량·채널 상태',prefix=('Gas',),
         why='가스 유량 신호 중 통계 기준을 통과한 대표 후보를 제시합니다. 채널 번호로 가스 종류를 단정하지 않습니다.',
         check='해당 채널의 실제 가스 종류·MFC 역할·단위와 설정값/실측값을 확인하세요. 어느 공정 단계에서 사용되는지도 확인합니다.',
         hypothesis='확인된 가스 채널의 유량 설정을 바꿨을 때 식각량과 균일도가 재현성 있게 달라지는지 확인합니다.',
         factor='선택 채널에 대응하는 확인된 가스 유량 설정값 1개',
         gate='가스 종류, 채널 연결, 단위와 사용 단계가 확인되기 전에는 실험 조건을 정하지 않습니다. Gas1을 SF₆ 등 특정 가스로 간주하지 않습니다.',
         fixed='다른 가스 설정, RF 설정, 압력 제어 방식, 공정 시간·cycle, 장비 준비 절차',
         extra='설정·실측 유량 및 압력 추종 기록',
         limitation='유량 변화는 압력 등 다른 조건도 바꿀 수 있습니다. 실제로 함께 변한 값을 기록해야 해석할 수 있습니다.')
]

def recommend(frame):
    """One representative per predeclared family; q<=.05 then largest |r|."""
    selected=[]
    for family in FAMILIES:
        candidates=frame[frame.feature.str.startswith(family['prefix']) & frame.q.le(.05)].copy()
        if candidates.empty: continue
        candidates['magnitude']=candidates.partial_r.abs()
        row=candidates.sort_values(['magnitude','q','feature'],ascending=[False,True,True]).iloc[0]
        selected.append({**family,'feature':row.feature,'r':float(row.partial_r),'q':float(row.q),'n':int(row.n)})
    return selected

def proposed_runs(key):
    """Illustrative 3-level single-factor plan; physical values and responses absent."""
    rng=np.random.default_rng(42)
    rows=[]
    for block in range(1,4):
        for order,level in enumerate(rng.permutation([-1,0,1]),1):
            rows.append({'후보':key,'실험 묶음':block,'묶음 내 순서':order,'제안 수준':{-1:'낮음',0:'기준',1:'높음'}[int(level)],
                         '실제 설정값':None,'평균 Si 식각량':None,'CV 비균일도':None,'선택비':None,'상태':'미실행 · 장비 확인 전'})
    return pd.DataFrame(rows)


def wafer_candidates(wafer_id, scores, contributions, evidence):
    """Rank all sensor SPE residual contributions for this held-out wafer only."""
    score=scores[scores.wafer_id.eq(wafer_id)]
    if len(score)!=1: return [], '해당 웨이퍼의 FDC 결과가 없거나 중복되어 있습니다.'
    row=score.iloc[0]
    if not np.isfinite(row.spe) or not np.isfinite(row.spe_limit) or row.spe_limit<=0:
        return [], 'SPE 점수 또는 비교 기준이 유효하지 않습니다.'
    if row.spe<=row.spe_limit:
        return [], 'SPE 기준 초과가 없어 SPE 기여도로 개별 점검 후보를 추천하지 않습니다. 다른 FDC 신호가 있다면 장비 이상 화면에서 별도로 확인하세요.'
    c=contributions[contributions.wafer_id.eq(wafer_id)].copy()
    if c.empty or not np.isfinite(c.spe_contribution).all() or (c.spe_contribution<0).any():
        return [], '유효한 웨이퍼별 센서 기여도가 부족합니다.'
    parts=c.feature.str.split('__')
    if not parts.map(len).eq(3).all(): return [], '센서 특징 형식을 확인할 수 없습니다.'
    c['sensor']=parts.str[1]
    total=c.spe_contribution.sum()
    if total<=0 or not np.isclose(total,row.spe,rtol=1e-5,atol=1e-7):
        return [], '기여도 합계와 SPE 점수가 일치하지 않아 추천을 보류합니다.'
    ranked=c.groupby('sensor').spe_contribution.sum().reset_index().sort_values(['spe_contribution','sensor'],ascending=[False,True]).head(3)
    results=[]
    for item in ranked.itertuples():
        if item.spe_contribution<=0: continue
        leading=c[c.sensor.eq(item.sensor)].sort_values(['spe_contribution','feature'],ascending=[False,True]).iloc[0]
        family=next((f for f in FAMILIES if item.sensor.startswith(f['prefix'])),None)
        research=evidence[evidence.feature.eq(item.sensor+'__mean')]
        results.append(dict(sensor=item.sensor,value=float(item.spe_contribution),share=float(item.spe_contribution/total*100),
                            feature=leading.feature,family=family,
                            r=None if research.empty else float(research.iloc[0].partial_r),
                            q=None if research.empty else float(research.iloc[0].q)))
    return results, '선택 웨이퍼의 SPE 잔차를 많이 설명하는 센서 순서입니다. 원인 확률이나 실제 센서값의 증가·감소를 뜻하지 않습니다.'
