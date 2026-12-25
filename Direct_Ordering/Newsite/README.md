# BaSiGo pedestrian trajectory transfer at Düsseldorf

## Scope and source

The [bidirectional corridor](https://doi.org/10.34735/ped.2013.5) and [90-degree crossing](https://doi.org/10.34735/ped.2013.4) are two controlled scenarios at a **single external site**, Messe Düsseldorf Hall 9, Germany. See the [corridor](https://ped.fz-juelich.de/da/doku.php?id=corridor6) and [crossing](https://ped.fz-juelich.de/da/doku.php?id=crossing_90) provider pages for the recording variants. The data archive and experiment-level metadata date the campaign to 2013. Some metadata entries for individual runs list 2023. The grouping relies on run names only. The track timing uses the frame numbers and rate in the trajectory releases. Source and creator details are recorded in basigo.bib. All downloads are pinned in source.sha256.

Both collections have HDF5 and text trajectory files. HDF5 attributes specify 25 Hz and metres for all selected recordings. We included every 25 Hz track file across the two collections. For the crossing these comprise variants A through C. D through G were captured at 16 Hz, incompatible with an exact 0.4-second stride. A11 and B1 have no crossing trajectories in the archive. The text release independently validates every selected window after conversion from centimetres.

| Recording condition | Scenario ID | Group IDs | Runs | Eligible tracks |
|---|---:|---:|---:|---:|
| Bidirectional corridor | 0 | 0–14 | 15 | 7,937 |
| Right-angle crossing | 1 | 15–38 | 24 | 5,500 |

There are 13,437 complete windows and 2,470 short tracks. Each run-local track contributes its earliest eligible window once. Each has 20 positions at ten-frame spacing with 7.6 seconds from the first to last position. All source frames are contiguous within the selected series. No interpolation, speed threshold or outcome-dependent sample selection is used. The analysis is conditional on a track being visible sufficiently long. The first-window rule emphasizes entry into the tracked region. Participants can recur across runs and individual tracks may be fragmented. Group uncertainty by **run**, keeping all five predictor fits together. Interpret intervals conditional on this campaign. The two contexts give a natural subgroup check. A cluster contains 29–827 rows.

## Forecasts and verification

The [PCCSNet release](https://github.com/ApeironY/Modular-Trajectory-Prediction-Toolkit/tree/ebf36773a3051ccff3e8304f6395dc7a4156a8e6) provides five fixed ETH/UCY fits, their mode memory and labels. Model input consists solely of the eight observed positions, aligned by their first-to-last displacement. The source LSTM initial states use the original zero tensors and shapes on CPU. One encoder batch has up to 128 histories. Decoding uses one history at a time and keeps the 20 largest probabilities among 200 modes, without renormalization. There are 67,185 prediction sets on 13,437 common histories. All five predictions were stored and hashed prior to assembly of the twelve target positions, which range from 0.4 to 4.8 seconds after the last observation.

For each of eth, hotel, univ, zara1, zara2, the file banks/{fold}.npz holds history [N,8,2], paths [N,20,12,2], scores [N,20], target [N,12,2], group [N] and block [N]. Positions are expressed relative to the last observation. Group is the integer run key in clips.csv, block is the shared row index, and private/scenario.npy stores the row-level scenario IDs as int64. inventory.csv records array and file digests. checks.json records the independent check against the text release, which rebuilds the roster, coordinate axes and target alignments and verifies the unchanged predictions.

overlap.py compares all 28 pairwise distances between the eight observed positions rounded to millimetres. This fingerprint is invariant to translation, rotation and reflection up to numerical rounding. The 13,437 fingerprints are distinct. There were no matches to the 52 source banks, Edinburgh Independent, October, Winter, Temporal and Fresh panels, or the THÖR Site panel. This check only concerns duplicate histories, with no identity information about participants. See overlap.json.

## Reproduction

Use a separate working copy of the experiment tree. Prepare the predictor workspace described in ../../Correction/PCCSNet/README.md and set W to its path. Keep the weight and source manifests under ../../Guarded_Ordering/External. This run used Python 3.11.11, NumPy 1.26.4, h5py 3.12.1 and PyTorch 2.9.1+cu130 in CPU mode. The local h5py install is only required if missing from the environment. The final overlap check requires the earlier and parallel prediction banks.

~~~sh
sha256sum -c implementation.sha256
sha256sum -c audits.sha256
python -m pip install --no-deps --target private/local h5py==3.12.1
bash run.sh
python -B overlap.py
~~~

Implementation hashes cover preparation and inference. Verification and overlap checks have a separate audit manifest. Original predictions, raw inputs and dependencies stay local in private/, banks/ and logs/. The data providers' terms apply to the original archives. Replays may differ in elapsed times, compressed files and CPU floating-point rounding.
