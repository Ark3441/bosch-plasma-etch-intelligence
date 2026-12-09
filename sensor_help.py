"""Plain-language labels based on exported channel names, not a hardware manual."""
import re

def sensor_help(sensor):
    scope='Source' if sensor.startswith('Source') else 'Platen'
    area='소스 RF 계통' if scope=='Source' else '플래튼 RF 계통'
    if re.fullmatch(r'Gas\d+Flow',sensor):
        number=re.search(r'\d+',sensor).group()
        return dict(title=f'{number}번 가스 채널 유량',tags=['가스 공급','유량 기록','채널 확인'],
                    meaning='해당 가스 채널에서 기록된 유량 신호입니다.',check='설정 유량 · 실제 기록 · 사용 공정 단계',
                    caution='번호만으로 가스 종류를 알 수 없습니다. SF₆ 등으로 임의 해석하지 않습니다.')
    if re.fullmatch(r'Heater\d+Temp',sensor):
        number=re.search(r'\d+',sensor).group()
        return dict(title=f'{number}번 히터 온도',tags=['온도 상태','안정화','센서 위치'],
                    meaning='해당 히터 채널에서 기록된 온도 신호입니다.',check='설정 온도 · 안정화 시간 · 센서 교정',
                    caution='센서 위치를 확인해야 합니다. 웨이퍼 표면 온도와 같다고 볼 수 없습니다.')
    if sensor.endswith('ReflectedPower'):
        return dict(title=area+' · 반사 전력',tags=['되돌아온 전력','RF 상태','매칭 점검'],
                    meaning='RF 계통에서 반사 전력으로 기록된 신호입니다.',check='부하 전력과 함께 비교 · 매칭 기록 · 교정 상태',
                    caution='값 하나로 전달 효율이나 고장을 확정하지 않습니다. 실제 계통 연결을 확인해야 합니다.')
    if sensor.endswith('LoadPower'):
        return dict(title=area+' · 부하 전력',tags=['전력 기록','설정값 대조','RF 계통'],
                    meaning='RF 계통의 부하 전력 채널에 기록된 값입니다.',check='설정값 · 반사 전력 · 공정 단계별 변화',
                    caution='채널 정의를 확인하기 전에는 순수 전달 전력이나 플라즈마 흡수 전력으로 간주하지 않습니다.')
    if sensor.endswith('PeakToPeak'):
        return dict(title=area+' · 피크 간 신호',tags=['파형 크기','최대−최소','단위 확인'],
                    meaning='이름상 파형의 최대·최소 사이 크기를 나타내는 채널입니다.',check='측정 위치 · 단위 · RF 전력과 동시 변화',
                    caution='정확한 측정량과 RF2의 의미는 장비 채널 정의 확인이 필요합니다.')
    if sensor.endswith('Capacitor'):
        return dict(title=area+' · 커패시터 기록',tags=['RF 조정','매칭 기록','장비 정의 확인'],
                    meaning='RF 조정 계통의 커패시터 관련 기록입니다.',check='매칭 로그 · 반사 전력 · 설정 변경 시점',
                    caution='실제 용량인지 위치·제어값인지 미확인입니다. 단위나 직접 조절 가능한 인자로 단정하지 않습니다.')
    known={
      'PlatenDcBias':dict(title='플래튼 DC 바이어스',tags=['직류 바이어스','전극 상태','RF 기록 대조'],meaning='플래튼 계통의 DC 바이어스 채널 값입니다.',check='RF 설정 · 공정 단계 · 측정 기준',caution='이 값만으로 입자 에너지나 식각 원인을 확정하지 않습니다.'),
      'Pressure':dict(title='공정 압력',tags=['압력 기록','설정값 추종','가스와 비교'],meaning='공정 압력으로 기록된 센서값입니다.',check='설정 압력 · 유량 변화 · 센서 위치와 단위',caution='정확한 압력 측정 위치와 단위는 장비 정의를 확인해야 합니다.'),
      'ForeLinePressure':dict(title='포어라인 압력 채널',tags=['배기계통 확인','압력 변화','측정 위치'],meaning='ForeLinePressure라는 이름으로 제공된 압력 기록입니다.',check='배기계통 연결 · 압력 추이 · 다른 압력 채널',caution='측정 위치와 장비 연결을 확인하기 전에는 펌프 고장 등으로 해석하지 않습니다.'),
      'HeliumBPFlow':dict(title='헬륨 BP 유량 채널',tags=['헬륨 유량','BP 정의 확인','압력과 비교'],meaning='헬륨 BP 계통의 유량 기록입니다.',check='BP 계통 정의 · 설정값 · 헬륨 압력 기록',caution='BP의 정확한 의미·연결 위치는 미확인입니다. 냉각 성능이나 누설을 단정하지 않습니다.'),
      'HeliumBPPressure':dict(title='헬륨 BP 압력 채널',tags=['헬륨 압력','BP 정의 확인','유량과 비교'],meaning='헬륨 BP 계통의 압력 기록입니다.',check='BP 계통 정의 · 설정값 · 헬륨 유량 기록',caution='BP의 정확한 의미·연결 위치는 미확인입니다. 냉각 성능이나 누설을 단정하지 않습니다.'),
      'moriInnerCurrent':dict(title='내부 전류 채널 · 역할 미확인',tags=['전류 기록','채널 역할 미확인','문서 확인 우선'],meaning='이름에 Current가 포함된 기록이며, moriInner의 장비상 역할은 확인되지 않았습니다.',check='센서 사전 · 단위 · 배선/계통 정의',caution='코일·플라즈마 전류 등 특정 부품의 전류로 추정하지 않습니다.')
    }
    return known.get(sensor,dict(title='역할 확인이 필요한 센서',tags=['설명 미등록','장비 문서 확인'],meaning='이 채널의 정확한 역할을 아직 확인하지 못했습니다.',check='센서 사전 · 단위 · 연결 위치',caution='센서명만으로 장비 원인이나 조절 조건을 추정하지 않습니다.'))
