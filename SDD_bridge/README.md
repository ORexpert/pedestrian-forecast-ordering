# Rebuild the Stanford Drone Dataset joins

This optional adapter serves the DD-MDN and MoFlow development comparisons. It is independent of the two held-out panels, the grouped-results check and the standalone selector. It requires locally generated replays and permitted access to the source data. The distribution contains no person-level rows or predictor weights. Use private working directories outside version control.

## Inputs

Use Python 3.11 and NumPy 1.26.4. Let IVC point to the directory containing Correction and DDMDN. Set EXT to the private icml27/v7/external directory under the same parent as IVC. The legacy scripts expect the paths below.

- PEC points to [MemoNet's copy of the PECNet roster](https://github.com/MediaBrain-SJTU/MemoNet/tree/a9948530d2bb0ce967d4750b0e83da49b9bd4a91/data), file test_all_4096_0_100.pickle. Use icml27/v4/memonet/upstream/data for compatibility with later checks.
- EXT/nmrf/upstream is [NMRF](https://github.com/AdaCompNUS/NMRF_TrajectoryPrediction/tree/b6e57c45a8193b7fbda53fb03438de59695db92d). Its preprocess/raw_data/sdd/test text files disambiguate duplicate paths by frame and track ID.
- EXT/ddmdn/upstream is [DD-MDN](https://github.com/kav-institute/ddmdn/tree/0726eb14babe78349da03a4d8bdf34fb91612ebc). Obtain the SDD test database and trained weights from the [authors' release](https://drive.google.com/drive/folders/1CVIPTMtpfind3CArV0yvZ_zT_UHOWoTN). Place data/benchmarks/sdd/pkl/sdd_test.pkl under EXT/ddmdn. Run the IVC DDMDN/masks.py procedure first to create DDMDN/masks/sdd.npz. The first native replay should write EXT/ddmdn/capture_rows.npz. CONF points to a second replay with probabilities. The first run supplies reference distances and the second supplies hypotheses and scores. The two archived draws differ slightly, so reusing a single capture will fail the strict historical check.
- EXT/moflow/upstream is [MoFlow](https://github.com/DSL-Lab/MoFlow/tree/f1b89b0e80ce95646214923e271e3c280d305cfa). Put the [teacher weights](https://huggingface.co/fyxfelixfu/moflow/tree/07dfd65a0bae6122cd5eb97e82f107fceff8cdc2/sdd/moflow) in EXT/moflow/sdd/moflow. Use the release's teacher seed 42 and place its three unmodified local sample batches in EXT/moflow/replay/samples. The checkpoints and pickle inputs must come from trusted sources. Only batches matching the digests from Correction/plans/pickles.sha256 are read.

## Replay settings

For DD-MDN, use two disposable copies of the pinned framework. In the benchmark configuration set only the local input, top-view and output paths. Keep the published SDD checkpoint and seed 31, batch size 1, all 1,357 test targets, and 20 hypotheses. Run instrument_dd.py on the original framework/misc/forecast.py with a new destination file. Install that file as framework/misc/forecast.py in the first working copy. For the second run pass --confidence and use the second copy. Each hook writes one file in the current directory immediately after displacement scoring. Use separate, empty working directories. The helper refuses to replace an existing file. The confidence archive may have either probs or weights as its score field. Expected SHA-256 digests follow.

| Asset | SHA-256 |
|---|---|
| DD-MDN SDD test HDF5 | 361dd463ff19779f63068edd7b2e3afbdaeda9f1491dfadeb97980878b3562e9 |
| DD-MDN model_weights_best.pt | 8b433a1ca208bc302683d27abac20709adf0a19272c5355e2e0c9ba6c51238f3 |
| DD-MDN sdd_benchmark.json | d2a8eab6138d240f1c47fd28a4c7292c77315631f977923cf7997a351b11d6bb |
| MoFlow checkpoint_best.pt | cb476e72ae3a29f1be8bc6878ea7588a4c0c7bf93bdea72dcfe0c694e5cdb5b3 |
| MoFlow cor_fm.yml | bc9f739a34ff3f8442a566237ad4ebe127cc9585257deb0d6cd073d04f75ee1a |

For MoFlow run the following from its upstream checkout with the release environment active and an empty replay directory. Set EXT to an absolute path.

~~~sh
dst="$EXT/moflow/replay"
mkdir -p "$dst/models"
ln -s "$EXT/moflow/sdd/moflow/checkpoint_best.pt" "$dst/models/checkpoint_best.pt"
ln -s "$EXT/moflow/sdd/moflow/cor_fm.yml" "$dst/cor_fm_updated.yml"
python eval_sdd.py --ckpt_path "$dst/models/checkpoint_best.pt" --rotate \
  --rotate_time_frame 6 --batch_size 1000 --sampling_steps 100 \
  --solver lin_poly --lin_poly_p 5 --lin_poly_long_step 1000 --save_samples
~~~

## Run the bridge

From this directory, specify a new private directory in OUT.

~~~sh
python -B rebuild_sdd.py --ivc "$IVC" --external "$EXT" \
  --pec "$PEC" --confidence "$CONF" --out "$OUT"
~~~

In a fresh private workspace place the new local_sdd folder under IVC. Place the new access/3_selection/recheck.npz under icml27. This is the two-field version required for the IVC join. Preserve any existing full archive. The full-history MoFlow verification utility also consults NMRF-specific outputs nmrf/tracks.npz, nmrf/match_indices.npz and ddmdn/paired_errors.npz, which this adapter does not generate.

The adapter matches 20-step roster records using frame numbers, IDs and coordinates for offline identity checking. This join does not inform the candidate ordering. It verifies 1,357 unique matched rows in 17 videos and 985 windows after the heading check. On historical inputs all 18 arrays agreed byte for byte with the original values. New GPU replays can yield different values or serialization. A failed digest signals a different run. The helper stops before writing output. Keep new experiments separate and compare their outputs independently. The hook was checked for syntax against the pinned upstream file. The historical numerical test used existing captures and did not rerun the predictors.
