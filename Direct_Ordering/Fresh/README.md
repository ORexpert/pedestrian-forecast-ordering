# Edinburgh held-out dates, July to 1 August 2010

## Scope and independent unit

This transfer check uses the [University of Edinburgh Informatics Forum Pedestrian Database](https://homepages.inf.ed.ac.uk/rbf/FORUMTRACKING/). Cite [Majecka, 2009](https://homepages.inf.ed.ac.uk/rbf/FORUMTRACKING/IM090734.pdf) as requested by the provider. The study tests additional dates at the same venue. People can reappear on other days. The camera registers tracked detections, which can include false positives and duplicate labels. Conditioning on complete 20-point windows selects a subset of tracks.

The [data selection](protocol.md) includes all provider pairs from July 2010 through 1 August 2010. The [42 source file hashes](source.sha256) cover every one of the 21 available days. All listed totals for track labels and points agree with the downloaded files in the [index audit](index_audit.json). No exact ZIP, unpacked file, raw track of at least 20 points, recording start marker or eight-position history in absolute coordinates recurs from earlier Edinburgh cohorts per [overlap.json](overlap.json).

## Audit inputs

Frame member M and tracked center coordinates have a unique detector match for 2,199,053 of the 2,199,151 points. Omit 98 unmatched or ambiguous points. Require a sequence on consecutive 0.4 s intervals using elapsed time T in deciseconds within one recording section. Use 24.7 mm per pixel, with no interpolation. Among 20,679 day-specific tracked labels, 4,518 have an eligible sequence. Select the earliest complete sequence per label.

Every [frozen PCCSNet fit](https://github.com/ApeironY/Modular-Trajectory-Prediction-Toolkit/tree/ebf36773a3051ccff3e8304f6395dc7a4156a8e6) uses only the eight observed positions. The code records prediction hashes before assembling the remaining twelve positions as targets. Coordinates are oriented by the first-to-last observed displacement, relative to the last observed position. Each bank has paths [4518,20,12,2], scores [4518,20], history [4518,8,2], target [4518,12,2], group [4518] and block [4518]. The [inventory](inventory.csv) checksums cover banks and arrays. The independent [rebuild](verify.py) verifies timestamps and coordinate conversion. No ranking or performance metric is computed by this directory.

Group is the day ID, and block identifies each shared window. The five fits account for 22,590 forecast applications. Keep all applications of each window together and cluster by day. Day sizes range from 1 to 729, detailed in [clips.csv](clips.csv). Use the full cohort for the primary estimate. Two available secondary checks use these observation or metadata masks.

- private/unique_history.npy retains the first label per identical day, clock section, time and eight observed centers, leaving 4,238 rows.
- private/without_jul30.npy leaves 4,139 rows after dropping the 379 rows of group 19. The provider mentions stationary furniture as one possible source of false detections for this date.

## Reproduction

Use a clean workspace. Build the model assets and auxiliary libraries in W following ../../Correction/PCCSNet/README.md. The run verifies the model source and weight digests in ../../Guarded_Ordering/External. For the overlap audit, place the raw cached daily archives and private/observations.npy under each earlier Edinburgh folder (Stable_Ordering/Independent, October and Winter, and Robust_Ordering/Temporal) with the corresponding source.sha256. Private source data, forecast arrays and logs stay local. The default settings run five concurrent predictors sharing one NVIDIA B200.

~~~bash
sha256sum -c selection.sha256
sha256sum -c implementation.sha256
GPU=3 bash run.sh
python -B inspect_data.py
~~~
