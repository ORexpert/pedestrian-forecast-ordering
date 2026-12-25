#!/bin/bash
set -eu
args=("Temporal:eth Temporal:hotel Temporal:univ Temporal:zara1 Temporal:zara2" "Site:eth Site:hotel Site:univ Site:zara1 Site:zara2" "VRU:primary DUT:eth DUT:univ MoFlow:eth PCCSNet:eth" "MoFlow:hotel MoFlow:univ MoFlow:zara1 MoFlow:zara2")
p=()
for j in 0 1 2 3;do
CUDA_VISIBLE_DEVICES=$j bash run.sh code/pilot3.py ${args[$j]} >logs/front$j 2>&1 &
p+=($!)
done
for pid in "${p[@]}";do wait "$pid";done
