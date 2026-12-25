# 실험 검증과 실행

IVC_Direct_Experiments.zip을 풀고 Direct_Ordering 디렉터리에서 아래 명령을 실행한다. Python 3.11, NumPy 및 pandas가 필요하다. GPU, 개인별 이력, 기존 프로젝트는 필요 없다. 체크섬, 30개 학습 기록과 새 검증의 검사 기록을 확인하고 임시 폴더에서 집계와 구간을 다시 계산한다.

    python -B verify.py

독립 추론은 IVC_Direct_Selector.zip 또는 실험 묶음 안의 selector 폴더를 쓴다. CUDA와 Triton이 필요하다. selector/README.md를 참조한다.

## 처음부터 실행

원본 보존을 위해 별도 작업 복사본을 사용한다. 전체 실험은 이전 단계 프로젝트와 원 예측기, 각 데이터셋 파일에 의존한다. IVC_Stable_Experiments.zip 및 IVC_Robust_Experiments.zip과 이전 단계의 REPRODUCE.md를 참조한다. 이번 폴더와 Stable_Ordering, Robust_Ordering 등은 같은 상위 경로에 두고 52개 Stable_Ordering/local 캐시와 Robust_Ordering의 ALL 가중치, 과거 2개 패널을 준비한다. 공개 모델 원 가중치, 개별 이력 및 예측 캐시, 제3자 데이터는 이 파일에 재배포하지 않았다. Guarded_Ordering/External에 PCCSNet 준비 기록이 있으며 MTR 코드는 Correction/ref/fetch.sh를 사용한다. 이번 단계 자료의 취득과 전처리는 Fresh/README.md, Newsite/README.md를 참조한다. 두 자료 각각의 run.sh가 필요하다.

실제 환경은 B200 네 장, PyTorch 2.9.1+cu130, NumPy 1.26.4, Triton 3.5.1이다. run.sh가 사용할 가상환경의 Python 경로는 PY로 지정할 수 있다. 취득 시간과 체크포인트 해시가 달라질 수 있어 재실행용 폴더에 새 해시를 만든다. 원래 규약 파일과 결과의 해시는 보존한다.

    mkdir -p local results logs weights analysis
    bash fit.sh
    bash four.sh code/fit_coordinate.py
    bash four.sh code/panels_direct.py
    bash four.sh code/development.py
    python -B code/report.py previous dev
    sha256sum plans/decision.md plans/decision.utc code/{decision,motion,mixture,frontier,search,fit_motion}.py weights/{ALL,VRU,DUT,ETH,SDD,JRDB}_*.pt {Fresh,Newsite}/inventory.csv results/*_ref.json >plans/decision.sha256
    sha256sum code/{transfer_direct,panels_direct,fit_coordinate,coordinate}.py >plans/evaluation.sha256
    bash four.sh code/transfer_direct.py make
    bash unlock.sh
    bash four.sh code/mechanism.py
    python -B code/post_analysis.py
    python -B code/diagnostics.py

결정 규칙을 정하기 전 개발 자료에서 진행한 단일 시드 탐색은 pilot.sh, mix.sh, front.sh에 있다. *_effects.csv의 lo, hi는 95% 구간, lo9875, hi9875는 98.75% 구간이다. 표에서 양수는 비교군보다 제안 방법의 급증률 또는 오차가 더 낮다는 뜻이다. 주 판정은 analysis/locked_tests.csv의 네 행에 해당한다. analysis/diagnostics.csv의 부호 검정과 analysis/cap_control.csv는 사후 검산이다. 6개 이하의 묶음이 있는 개발 자료에서는 복원 추출의 순서 있는 조합을 전부 사용한다. 자료마다 공식 시험 분할을 그대로 재현한 결과로 읽어서는 안 된다.

독립 검산 명령은 아래와 같다. 새로 학습했다면 selector/weights의 ALL 가중치를 같은 실행으로 맞춘다.

    bash run.sh checks/check.py
    bash run.sh checks/frontier_check.py
    bash run.sh checks/gradtest.py
    bash four.sh checks/selector_check.py
    bash run.sh checks/latency.py
    python -B validation/cpu.py
