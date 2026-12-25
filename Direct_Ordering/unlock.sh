#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet plans/{decision,evaluation}.sha256
test "$(ls results/train_grad*.json|wc -l)" = 12
test "$(ls results/*_main.json|wc -l)" = 10
date -u >plans/fitted.utc
sha256sum plans/fitted.utc code/report.py weights/grad*.pt results/train*.json results/*_main.json >plans/networks.sha256
bash four.sh code/transfer_direct.py seal
test "$(ls results/*_orders.json|wc -l)" = 10
sha256sum results/*_orders.json >plans/orders.sha256
date -u >plans/orders.utc
bash four.sh code/transfer_direct.py assess
python -B code/report.py test
python -B validation/cpu.py >logs/cpu_check
