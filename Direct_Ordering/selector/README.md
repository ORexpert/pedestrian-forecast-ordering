# Stand-alone ordering for 20 pedestrian forecasts

For inference use Python, NumPy, PyTorch with CUDA and Triton. Tested on a B200 with PyTorch 2.9.1+cu130 and Triton 3.5.1. The first call compiles GPU kernels. Run inside the selector directory.

    python -B select_order.py input.npz order.npy --seed 17

The NPZ contains paths [B,20,12,2], history [B,8,2] and scores [B,20]. Times are 0.4 s apart. Express past and predicted positions in metres relative to the last observation. The PCCSNet tests rotate by past displacement. Supply nonnegative probabilities with positive row sum. For tied probabilities preserve native candidate IDs and use the PyTorch/CUDA version used in evaluation. The output [B,20] lists the original candidate IDs in exposure order starting from zero. Seeds 17, 31 and 43 are separate fits. No targets, future labels, source dataset identifiers or forecaster weights are required.

The initial options are HYPER §IV-D endpoint FPS, native score order and the 2.5 m suppression rule of MTR. The test used MTR's original batch_nms from https://github.com/sshaoshuai/MTR/blob/a5ba7bdafa09a1a355cc34f8a895499a2b14ddb3/mtr/utils/motion_utils.py. This utility computes its index order independently for nonnegative scores. Across the two external panels the three anchor arrays and 269,325 resulting permutations across the seeds were checked against the archived test orders. See checks/selector*.json in the experiment package.

The rule limits the aggregate mean error on simulated paths. It does not promise lower errors on a particular realized path. This is a postprocessor for metric analysis. Its first five choices may differ from the original ranking.
