#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
set -euo pipefail
case_name=$1
input_root=$2
output=$3
case "$case_name" in
    step_contract) ;;
    *) echo "Unknown JEPA objective case $case_name" >&2; exit 2 ;;
esac
test -d "$input_root"
mkdir "$output"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=$PWD
IFS=, read -ra devices <<<"${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} == 4 ]]
program=tests/functional_tests/test_cases/jepa_objectives/step_contract.py
pids=()
for lane in 0 1; do
    dest="$output/pair-$lane"
    mkdir "$dest"
    CUDA_VISIBLE_DEVICES="${devices[lane*2]},${devices[lane*2+1]}" \
      python -m torch.distributed.run --standalone --nproc-per-node=2 \
      --log-dir "$dest/workers" --redirects 3 "$program" --audit-output "$dest" \
      --num-layers 1 --hidden-size 16 --num-attention-heads 1 --seq-length 2 \
      --max-position-embeddings 2 --micro-batch-size 1 --global-batch-size 2 \
      --train-iters 3 --lr .01 --min-lr .01 --lr-decay-style constant \
      --weight-decay .01 --clip-grad 0 --dataloader-type external \
      --distributed-timeout-minutes 2 --log-interval 1 --eval-iters 0 > "$dest/launch.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
