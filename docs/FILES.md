# File and field guide

## Data

| Path | Contents |
|---|---|
| [candidate_metrics](../candidate_metrics) | Ten compressed NumPy files. Two panels times five frozen PCCSNet checkpoints. |
| [Direct_Ordering/results](../Direct_Ordering/results) | The test, previous and development CSVs retain group observations for each method. JSONs document training traces and array hashes. |
| [Direct_Ordering/analysis](../Direct_Ordering/analysis) | Summary rows, paired intervals, subgroup results, model sensitivities and all four primary comparisons. |
| [Direct_Ordering/plans](../Direct_Ordering/plans) | Original decision record, chronology and manifests. |
| [Direct_Ordering/weights](../Direct_Ordering/weights) | Eighteen motion-density models and twelve neural ranking controls. The standalone selector carries three copies of the all-source motion models. |
| [HYPER_Selector_Check](../HYPER_Selector_Check) | Replay script and recorded checks of native-score ties, FPS choices and performance at budget six. Reconstructing the initial ranking from scratch requires the original prediction banks. |
| [IVC_Direct_Manuscript/facts](../IVC_Direct_Manuscript/facts) | Exact continuation probabilities, paired transitions, source counts and independent mathematical checks. The source audit itself needs original prediction arrays. |
| [Direct_Ordering/checks](../Direct_Ordering/checks) | GPU latency samples, implementation and selector comparisons. |

## Candidate arrays

Open a file with NumPy using allow_pickle=False. Each row describes one application of a forecast model. The prefix Fresh denotes Edinburgh on held-out dates and Newsite denotes BaSiGo. Suffixes eth, hotel, univ, zara1 and zara2 identify which PCCSNet fit produced the candidate set. Row positions align across fits of a panel. Candidate identifiers are local to the row and fit.

| Key | Shape and type | Meaning |
|---|---|---|
| ade | N × 20, float64 | Arithmetic mean of twelve Euclidean displacement errors, in metres |
| fde | N × 20, float64 | Euclidean error of the final position, in metres |
| unit | N, uint8 | Cluster index for the day or experimental run, local to the panel |
| Remaining 102 keys | N × 20, uint8 each | Permutations of integers 0 through 19, in exposure order |

Use HYPER_FPS, Score and MTR_NMS for the geometric and native controls. A name such as guard.free.17 identifies the proposed rule with seed 17. The suffix free is a serialization label even for fixedguard. The first five positions in fixedguard and fixedsharedOff are held to FPS. The matched comparison sharedOff removes jump risk at the final decision. The off control uses only the error-driven search. Proposed and Previous are historical controls. The TrajFlow-loss control is nllsym.

Metric rows summarize candidate errors without retaining coordinates. Use these outcomes only for evaluation. For each budget k from 5 through 20 select the candidate with minimum fde among the first k, breaking exact ties by lower original column index. C is the mean over budgets of the selected candidate's ade. F is the corresponding mean fde. A independently minimizes ade before averaging. C5, F5 and A5 use only five candidates. pct10 is the fraction in percent whose largest later increase in selected ade is strictly greater than 0.10 m. pct5 and pct20 use 0.05 and 0.20 m. Positive gains are reference minus method in percentage points. Error differences ending in _mm use millimetres.

## Manuscript exhibits

The [table builder](../IVC_Direct_Manuscript/tools/tables.py) maps unrounded estimates to the numerical fragments listed below. Run verify_tables.py for a non-destructive comparison.

| Exhibit | Data |
|---|---|
| Table 1 | analysis/locked_tests.csv and analysis/test_effects.csv |
| Table 2 | analysis/test_rates.csv, Fresh |
| Table 3 | facts/prefix_rates.csv, Fresh |
| Table 4 | analysis/dev_rates.csv |
| S1 and S2 | analysis/test_rates.csv for Newsite and analysis/dev_primary.csv for VRU |
| S3 to S5 | analysis/test_effects.csv and analysis/fold_gain.csv |
| S6 | facts/prefix_rates.csv and facts/prefix_rates_by_unit.csv |
| S7 and S8 | analysis/test_rates.csv and analysis/test_effects.csv |
| Additional checks | analysis/cap_control.csv, analysis/resampled.csv and facts/transition.csv |
| Figure 3 | analysis/dev_primary.csv and analysis/previous_primary.csv |

The analysis directory is under Direct_Ordering. The facts directory is under IVC_Direct_Manuscript. The plotting script uses Matplotlib 3.11.2. Running the command below with that package installed builds Figure 3 from the public data.

~~~sh
python -B IVC_Direct_Manuscript/tools/figures.py
~~~

Figures 1 and 2 and the graphical abstract use Edinburgh window 196, counted from one, checkpoint eth, selector seed 17. They illustrate a deliberately selected change of winner. The two recorded curves can be checked with row 195 of Fresh_eth.npz. The spatial plots require the locally reconstructed forecasts, observations, and simulated futures. In a private copy, after completing the earlier stages and the held-out replay, run the following.

~~~sh
(cd Direct_Ordering && bash run.sh ../IVC_Direct_Manuscript/tools/illustrate.py)
python -B IVC_Direct_Manuscript/tools/figures.py
~~~

The release adapts the continuation and transition scripts to read the published scalar metrics. The exact original Direct_Ordering code and training records are covered by its own manifest. The top-level SHA256SUMS covers the full published checkout except itself. Keep source files on their original line endings.
