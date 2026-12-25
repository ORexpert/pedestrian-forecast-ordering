# 보행자 경로 후보 순서 연구 자료

처음 접하는 경우 [결과표](../Direct_Ordering/analysis/locked_tests.csv)와 [영문 설명](../README.md)을 먼저 읽고, 원본을 보존한 채 별도 복사본에서 실행합니다. 평가 단위는 후보를 5개에서 20개까지 늘릴 때 종점 오차가 최소인 경로의 평균 오차가 앞선 어느 시점보다 10cm 넘게 증가하는 사건입니다. 양의 개선량은 비교 방법보다 급증률이 낮다는 뜻입니다.

## 빠른 재현

Python 3.11 환경에서 아래 명령을 저장소 최상위에서 실행합니다. CPU만으로 분석할 수 있습니다.

~~~sh
python -m pip install -r requirements.txt
python -B verify_primary.py
python -B replay_costs.py
python -B verify_continuations.py
python -B verify_tables.py
python -B Direct_Ordering/verify.py
~~~

- 공개 평가 자료는 후보별 두 가지 오차, 녹화 단위 번호, 후보 순열로 구성됩니다. 평가 결과를 선택기의 입력에 사용하면 안 됩니다.
- Fresh는 에든버러 새 날짜, Newsite는 뒤셀도르프 BaSiGo입니다. 시드 17, 31, 43의 결과는 같은 관측 구간에서 얻었습니다. 사람 수나 독립 표본 수를 세 배로 늘리지 않습니다.
- 최종 제안 방법의 식별자는 guard입니다. 예전 실험의 Proposed는 이전 대조군입니다. HYPER_FPS는 같은 후보 20개에 적용한 논문의 선택 규칙을 뜻합니다.
- 별도 CUDA 추론에는 Direct_Ordering/selector가 필요합니다. 학습과 원 예측기 재실행에는 릴리스의 준비 자료와 제공처의 원본을 추가합니다. 접근 권한과 이용 조건은 각 원본 제공처를 따릅니다.
- 원본 관측 좌표와 영상, 외부 모델 가중치는 제공처에서 취득합니다. 원고에 사용한 개별 에든버러 예시도 원래 좌표를 확보한 뒤 재생성할 수 있습니다.
- [학습 및 검산 순서](../Direct_Ordering/REPRODUCE.md)와 [데이터 출처](../DATA_SOURCES.md)를 참고하세요. 과거 단계의 여러 압축 파일은 이번 릴리스에서 하나의 준비 자료로 합쳤습니다.
