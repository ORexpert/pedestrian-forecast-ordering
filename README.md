# Ordering pedestrian forecasts to limit path error increases across candidate budgets

This repository contains the evaluation data, training and inference code, fitted models and analysis for a study of **one ordering of twenty pedestrian forecasts**. Each prefix exposes between five and twenty candidates. As additional candidates arrive, the path with the nearest endpoint can change. A jump occurs when the mean displacement error of that winner rises by more than 10 cm between any two budgets in ascending order.

[Versioned release](https://github.com/ORexpert/pedestrian-forecast-ordering/releases/tag/v1.0.0) · [Data sources](DATA_SOURCES.md) · [File and field guide](docs/FILES.md) · [한국어 안내](docs/README_KO.md)

## Main comparisons

The selector evaluates changes of winner on 1,024 simulated futures. It minimizes mean error plus twice the simulated jump probability, with a cap on simulated mean error. The unit of the multiplier is metres. The input consists of observed positions, predictions and their original scores. The recorded future is used for evaluation.

| Held-out panel | Windows | Endpoint FPS | Error only | Proposed | Gain vs. FPS, pp [98.75% CI] | Gain vs. error only, pp [98.75% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Edinburgh, 21 recording days | 4,518 | 8.41% | 7.99% | 6.63% | 1.79 [1.44, 2.21] | 1.37 [1.13, 1.64] |
| BaSiGo, 39 experimental runs | 13,437 | 6.23% | 4.59% | 3.50% | 2.73 [2.39, 3.17] | 1.09 [0.90, 1.29] |

Gains use unrounded rates. Each comparison keeps the same twenty PCCSNet trajectories. FPS transfers the endpoint farthest-point rule from HYPER to these candidates. The error-only choice uses the same search list and simulations. The original HYPER generator and its full benchmark are outside this comparison.

The five predictor fits and three selector seeds share the same windows. Paired intervals resample days or runs, with 20,000 draws and a Bonferroni adjustment across four comparisons. The [local protocol](Direct_Ordering/plans/decision.md) and [full precision estimates](Direct_Ordering/analysis/locked_tests.csv) document the design. The protocol was recorded locally before outcome evaluation.

The error-only choice had lower average path error by 6.6 mm in Edinburgh. A transferred TrajFlow ranking loss produced a lower jump rate at BaSiGo. The [continuous-cost comparison](Direct_Ordering/analysis/cap_control.csv) and the [training-loss controls](Direct_Ordering/analysis/test_effects.csv) limit claims about a general advantage for binary jump penalties.

## Verify on a CPU

The tagged checkout contains the inputs for these checks. Use Python 3.11 with assertions enabled. All checks run offline once NumPy and pandas are installed.

~~~sh
git clone --branch v1.0.0 --depth 1 https://github.com/ORexpert/pedestrian-forecast-ordering.git
cd pedestrian-forecast-ordering
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify_primary.py
python -B replay_costs.py
python -B verify_continuations.py
python -B verify_tables.py
python -B Direct_Ordering/verify.py
~~~

| Program | What it checks |
|---|---|
| [verify_primary.py](verify_primary.py) | Recomputes the four primary contrasts and four fixed-prefix contrasts from group observations, including seed effects and paired intervals. |
| [replay_costs.py](replay_costs.py) | Scores 9,157,050 permutations of forecast candidates, validates their original hashes and checks 30,600 group records using scalar errors alone. |
| [verify_continuations.py](verify_continuations.py) | Checks the two recursions for random continuation probabilities, the sharp bounds and changes of event status. |
| [verify_tables.py](verify_tables.py) | Regenerates all four main and eight additional numeric tables in a temporary directory. Checks exact probability formulas by exhaustive enumeration on small inputs. |
| [Direct_Ordering/verify.py](Direct_Ordering/verify.py) | Checks study manifests and the 30 final-stage fits, then rebuilds the analysis tables from recorded groups. |

## Use the data or run a selector

The [candidate metrics](candidate_metrics) are ready for independent analyses of budget effects. Each file contains scalar path and endpoint errors and the order of the twenty original candidate identifiers for each rule. The data exclude video, observed and future coordinates, per-person identifiers and forecast paths. These files are evaluation outcomes and must be kept separate from training and order selection.

~~~python
import numpy as np
with np.load("candidate_metrics/Fresh_eth.npz", allow_pickle=False) as z:
    order = z["guard.free.17"]
    ids = np.argsort(z["fde"], axis=1, kind="stable")
    ranks = np.argsort(ids, axis=1)
    row = np.arange(len(ids))[:, None]
    winner = ids[row, np.minimum.accumulate(ranks[row, order], axis=1)[:, 4:]]
    curve = z["ade"][row, winner]
    jump = (curve - np.minimum.accumulate(curve, axis=1)).max(axis=1) > 0.10
    print("One fit and one seed, jump rate in percent", 100 * jump.mean())
~~~

For new inputs see the [standalone CUDA selector](Direct_Ordering/selector/README.md). It includes fits for seeds 17, 31 and 43. For regeneration from upstream data, extract [preparation-and-controls-v1.0.0.zip](https://github.com/ORexpert/pedestrian-forecast-ordering/releases/download/v1.0.0/preparation-and-controls-v1.0.0.zip) in a private copy of the repository root. Follow [DATA_SOURCES.md](DATA_SOURCES.md), the [SDD alignment instructions](SDD_bridge/README.md) and the staged guides. The complete upstream prediction pipeline requires separate access to datasets and pretrained predictors.

## Scope and attribution

The held-out comparisons concern one predictor and two recording contexts. Development results across other predictors and collections are reported separately. The analysis concerns endpoint-selected path error. It makes no claim about downstream planning safety.

![Development estimates across predictor and dataset combinations, with paired cluster intervals](docs/development.png)

Please cite the study and the underlying data providers relevant to your analysis. The held-out metrics use [Majecka, Edinburgh, 2009](https://homepages.inf.ed.ac.uk/rbf/FORUMTRACKING/IM090734.pdf) and the BaSiGo [corridor](https://doi.org/10.34735/ped.2013.5) and [crossing](https://doi.org/10.34735/ped.2013.4) experiments. [Source references](IVC_Direct_Manuscript/Reference_checks.csv) include the published models and evaluation conventions. This research archive does not grant additional rights to third-party material. The version tag identifies the experiment snapshot and does not imply acceptance or publication by a journal.
