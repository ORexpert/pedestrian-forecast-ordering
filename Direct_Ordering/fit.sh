#!/bin/bash
set -eu
cd "$(dirname "$0")"
args=("ALL:17:31:43 DUT:17:31:43" "VRU:17:31:43 SDD:17:31:43" "ETH:17:31:43" "JRDB:17:31:43")
p=()
for j in 0 1 2 3; do
CUDA_VISIBLE_DEVICES=$j bash run.sh code/fit_motion.py ${args[$j]} >logs/fit$j 2>&1 &
p+=($!)
done
for pid in "${p[@]}";do wait "$pid";done
