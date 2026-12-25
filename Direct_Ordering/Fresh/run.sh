#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work=$PWD
ref=$work/../../Guarded_Ordering/External
if [[ -f implementation.sha256 ]];then sha256sum -c --quiet implementation.sha256;fi
if [[ -z "${W:-}" ]];then W=$(cat ../../Correction/PCCSNet/logs/local_workspace.txt);fi
export W
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONPATH="$W/libs"
(cd "$W" && sha256sum -c --quiet "$ref/weights.sha256")
(cd "$W/src" && sha256sum -c --quiet "$ref/source.sha256")
mkdir -p private logs banks
python -B fetch.py
python -B empty.py
python -B prepare.py prepare
python -B audit_index.py
python -B overlap.py

worker() {
    export CUDA_VISIBLE_DEVICES="$1"; shift
    for fold in "$@"; do
        python -B -u predict.py "$fold" >"logs/$fold.log" 2>&1 || { tail -25 "logs/$fold.log";return 1; }
        tail -1 "logs/$fold.log"
    done
}
worker "${GPU:-3}" eth & p=$!
worker "${GPU:-3}" hotel & q=$!
worker "${GPU:-3}" univ & r=$!
worker "${GPU:-3}" zara1 & a=$!
worker "${GPU:-3}" zara2 & b=$!
status=0
for pid in "$p" "$q" "$r" "$a" "$b";do wait "$pid" || status=1;done
test "$status" = 0
python -B prepare.py assemble
python -B verify.py
python -B duplicates.py
python -B dates.py
