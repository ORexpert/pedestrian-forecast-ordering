#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
ref=$work/../../Guarded_Ordering/External
if [[ -f implementation.sha256 ]];then sha256sum -c --quiet implementation.sha256;fi
if [[ -z "${W:-}" ]];then W=$(cat ../../Correction/PCCSNet/logs/local_workspace.txt);fi
export W
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONPATH="$W/libs:$work/private/local"
(cd "$W" && sha256sum -c --quiet "$ref/weights.sha256")
(cd "$W/src" && sha256sum -c --quiet "$ref/source.sha256")
mkdir -p private logs banks
python -B fetch.py
python -B prepare.py prepare
export CUDA_VISIBLE_DEVICES=""
worker() {
    for fold in "$@"; do
        python -B -u predict.py "$fold" >"logs/$fold.log" 2>&1 || { tail -25 "logs/$fold.log";return 1; }
        tail -1 "logs/$fold.log"
    done
}
pids=()
for f in eth hotel univ zara1 zara2; do worker "$f" & pids+=($!); done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1; done
test "$status" = 0
python -B prepare.py assemble
if [[ -f verify.py ]];then python -B verify.py;fi
