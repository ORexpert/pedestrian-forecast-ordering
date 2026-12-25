#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/code:$PWD/../Robust_Ordering/code:$PWD/../Stable_Ordering/code:$PWD/../Completion_Ordering/code:$PWD/../Transfer_Validation:$PWD/../Transfer_Validation/code:$PWD/../Outer_Ordering/code:$PWD/../Outer_Ordering/history:$PWD/../Guarded_Ordering/code:$PWD/../Guarded_Ordering/proof:$PWD/../Prefix_Selection/code:$PWD/../Correction/code:$PWD/../Correction/theory"
PY=${PY:-../../icml27/v7/external/moflow/env/bin/python}
if ! test -x "$PY";then PY=python;fi
exec "$PY" -B -u "$@"
