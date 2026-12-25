#!/bin/bash
set -eu
cd "$(dirname "$0")"
p=()
for j in 0 1 2 3;do
CUDA_VISIBLE_DEVICES=$j bash run.sh "$@" $j >"logs/$(basename "$1" .py)_${2:-run}_$j" 2>&1 &
p+=($!)
done
status=0
for pid in "${p[@]}";do wait "$pid" || status=1;done
exit "$status"
