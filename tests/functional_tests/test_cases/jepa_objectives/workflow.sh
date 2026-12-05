#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
set -euo pipefail
case_name=$1
input_root=$2
output=$3
test -d "$input_root"
mkdir "$output"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=$PWD
IFS=, read -ra devices <<<"${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} == 4 ]]
four=(python -m torch.distributed.run --standalone --nproc-per-node=4)

prepare() {
    local method=$1 dest=$2 source
    shift 2
    case "$method" in
        ts_jepa_weather) source="$input_root/weather.csv";;
        lejepa_image) source="$input_root/imagenette.tgz";;
        levjepa_video*) source="$input_root/trailer.mp4";;
        *) source="$input_root/uci-household.zip";;
    esac
    python -m examples.jepa.prepare --recipe "$method" --source "$source" --output "$dest" \
        --ffmpeg "${MEGATRON_JEPA_FFMPEG:-ffmpeg}" "$@"
}

train() {
    local profile=$1 input=$2 saved=$3
    shift 3
    "${four[@]}" -m examples.jepa.pretrain --run-config "examples/jepa/configs/${profile}_ci.yaml" \
        --data-manifest "$input" --save "$saved" "$@"
}

restart() {
    local profile=$1 input=$2 dest=$3
    mkdir -p "$dest"
    train "$profile" "$input" "$dest/control" --audit-dir "$dest/control-trace"
    train "$profile" "$input" "$dest/split" --save-interval 3 --exit-interval 3 --audit-dir "$dest/split-trace"
    train "$profile" "$input" "$dest/split" --load "$dest/split" --audit-dir "$dest/split-trace"
    python -m examples.jepa.verify_resume --control "$dest/control" --resumed "$dest/split" \
        --control-trace "$dest/control-trace" --resumed-trace "$dest/split-trace"
    python -m examples.jepa.checkpoint export-encoder --checkpoint "$dest/control" \
        --source online --output "$dest/encoder"
}

case "$case_name" in
    step_contract)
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
        ;;
    train_profiles)
        profiles=(lejepa_image levjepa_video_v1 levjepa_video_v2 ts_jepa_weather lejepa_temporal levjepa_temporal shared_temporal_forecast)
        if [[ -n "${MEGATRON_JEPA_PROFILE:-}" ]]; then profiles=("$MEGATRON_JEPA_PROFILE"); fi
        for profile in "${profiles[@]}"; do
            dest="$output/$profile"
            mkdir "$dest"
            prepare "$profile" "$dest/input"
            train "$profile" "$dest/input/manifest.json" "$dest/train" --audit-dir "$dest/trace"
        done
        ;;
    restart_export|probe_rollout|release_replay)
        profile=${MEGATRON_JEPA_PROFILE:-ts_jepa_weather}
        prepare "$profile" "$output/input"
        manifest="$output/input/manifest.json"
        restart "$profile" "$manifest" "$output/restart"
        if [[ "$case_name" != restart_export ]]; then
            cfg="examples/jepa/configs/${profile}_ci.yaml"
            for mode in frozen full; do
                "${four[@]}" -m examples.jepa.fit --run-config "$cfg" --data-manifest "$manifest" \
                    --encoder "$output/restart/encoder" --encoder-mode "$mode" --save "$output/$mode" --epochs 2
                "${four[@]}" -m examples.jepa.evaluate --run-config "$cfg" --data-manifest "$manifest" \
                    --checkpoint "$output/$mode" --split test --output "$output/$mode.json"
            done
        fi
        ;;
    forecast_composition)
        profile=shared_temporal_forecast
        for timeline in measured irregular; do
            flags=()
            if [[ "$timeline" == irregular ]]; then flags+=(--irregular); fi
            prepare "$profile" "$output/$timeline-input" "${flags[@]}"
            train "$profile" "$output/$timeline-input/manifest.json" "$output/$timeline" \
                --audit-dir "$output/$timeline-trace"
        done
        ;;
    dp_packing)
        "${four[@]}" -m pytest -q -o addopts='' tests/unit_tests/jepa_objectives/test_parallel.py \
            tests/unit_tests/jepa_objectives/test_image.py
        ;;
    *) echo "Unknown JEPA objective case $case_name" >&2; exit 2 ;;
esac
