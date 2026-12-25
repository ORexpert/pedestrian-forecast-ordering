# 급증 항 추가 검증을 위한 선행연구 점검

2026-12-25 내부 기록. 문헌과 공식 평가 코드에서 확인한 범위다. 주된 구별점은 **좌표가 고정된 한 후보 순열에서 예산 5~20의 임의 두 시점 사이에 종점 승자의 ADE가 10 cm 넘게 커지는 사건을 한 번만 세고, 그 위험을 순서 결정에 반영하는 것**이다. 이 결합과 동일한 방법은 아래 자료에서 찾지 못했다. 분야 최초라고 단정할 근거는 부족하다.

| 가까운 연구 | 선행하는 내용과 이번 실험의 해석 |
|---|---|
| [Argoverse 평가 코드](https://github.com/argoverse/argoverse-api/blob/master/argoverse/evaluation/eval_forecasting.py#L98-L104), [Huang 외, HYPER §IV-D](https://mers-papers.csail.mit.edu/Conference/2022/ICRA_Huang/Xin_Huang_ICRA22.pdf#page=4) | Argoverse는 최저 FDE 후보의 ADE를 읽으며 종점 동점일 때 먼저 등장한 후보를 유지한다. 이 연구의 원 ID 우선은 별도 규칙이다. HYPER는 최고 우도로 시작해 종점 거리 기준 FPS를 적용한다. 다른 예측기의 후보·신뢰도에 이 규칙을 이식한 결과로 비교 범위를 한정한다. |
| [Gu 외, DenseTNT 식 5–6](https://arxiv.org/pdf/2108.09640#page=5), [Knoche 외, TraDiE 식 4–6](https://arxiv.org/pdf/2607.01133#page=8) | 가장 가까운 의사결정 선례다. 종점 분포를 이용해 고정 크기 집합의 기대 최소 종점 오차를 최적화한다. 미래 표본을 사용한 지표 최적화 자체는 이미 존재한다. 이번에는 하나의 순열을 여러 예산이 공유하며 급증은 두 예산에 걸친 사건이다. |
| [Zhou 외, ModeSeq](https://arxiv.org/abs/2411.11911), [Wu 외, WTA와 GMM](https://arxiv.org/abs/2606.26424) | 모드의 순차 생성과 가변 개수 예측, 기존 모드의 확률 보정이 각각 선행한다. 재순위화나 가변 예산 자체에 독창성을 두기 어렵다. |
| [Yan 외, TrajFlow 식 6–7](https://arxiv.org/pdf/2506.08541#page=4), [Liu 외, RankFormer v4 식 32–33](https://arxiv.org/pdf/2604.07126v4#page=6) | TrajFlow는 정답과의 거리순 한 순열에 대한 Plackett–Luce 음의 로그우도를, RankFormer는 정규화 ADE의 연성 표적 분포에 대한 교차 엔트로피를 사용한다. 둘 다 후보별 정답 적합도를 학습한다. |
| [Oosterhuis, PL-Rank](https://arxiv.org/abs/2105.00855), [Fainekos와 Pappas, 시간 논리의 강건성](https://georgejpappas.org/papers/J46.pdf#page=2) | 순열 분포 위 기대 지표의 기울기 추정과 논리식의 만족 여유를 이용한 강건성 분석이 선행한다. 기존 내부 연구의 고정 앞부분 아래 정확한 PL 급증 확률, 고정 미래 아래 실수 점수에서 급증까지의 거리, 이번 조건부 미래 표본에서 얻는 사건 빈도는 서로 다른 양이다. |
| [Misra 외, Best-of-N 비단조성](https://arxiv.org/abs/2612.37479), [Shebly 외, PAMR](https://arxiv.org/abs/2612.09020) | 전자는 대리 점수와 실제 보상의 불일치로 인한 기대 보상의 방향 전환을, 후자는 교차 구역에 여러 에이전트가 진입하는 순서의 오류를 다룬다. 비단조성의 발견이나 부적절한 승자 선택의 교정 자체는 선행한다. |

**기여 검증 기준.** 조건부 미래 분포와 표본, 후보, 탐색 예산, 동점 규칙을 고정하고 급증 항의 가중치만 0으로 바꾼 비교를 별도로 본다. 동일한 유한 순열 목록에서 평균 비용과 가중 급증 빈도의 합을 정확히 최소화하면 가중치를 높일수록 그 표본의 급증 빈도는 증가하지 않는다. 두 가중치에서 얻은 최적성 부등식을 더하면 바로 나온다. 목록이 가중치에 따라 달라지거나 근사 탐색만 하면 이 결론은 보장되지 않는다. 어느 경우든 성능 기여를 판단하는 기준은 독립적으로 관측한 실제 미래에서의 급증률과 평균 오차다. 분포를 우도로 학습하고 추론 시에만 급증 항을 쓰면 검증 대상은 의사결정 비용의 효과다.

추가 학습 실험에서 사용한 가우스 평활화 및 좌표별 부분적분은 [Ustimenko와 Prokhorenkova의 StochasticRank, ICML 2020](https://proceedings.mlr.press/v119/ustimenko20a.html)에 직접적인 선례가 있다. 이 추정법 자체에 최초성을 두지 않는다. 신경망에 적용한 대상은 모든 예산 쌍에 대한 경로 오차 급증의 합집합이다. ICML 논문의 부스팅 모델 전체를 재현한 결과로 해석하지 않는다.
