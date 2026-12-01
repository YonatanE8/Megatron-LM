#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Run each functional product in a fresh, four-GPU workspace.
set -euo pipefail
case_name=$1
archive=$2
out=$3
mkdir -p "$out"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=2 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 NVIDIA_TF32_OVERRIDE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MEGATRON_TEMPORAL_INDEX_DIR="$out/indices"
IFS=, read -ra devices <<<"${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
[[ ${#devices[@]} == 4 ]]
pair_a="${devices[0]},${devices[1]}"
pair_b="${devices[2]},${devices[3]}"
root=tests/functional_tests/test_cases/temporal_jepa
python -m examples.timeseries.prepare --source-format uci-household --source "$archive" --output "$out/input"
common=(--run-config examples/timeseries/configs/smoke.yaml --data-manifest "$out/input/manifest.json" --distributed-timeout-minutes 2)
train=(-m examples.timeseries.pretrain_jepa "${common[@]}")
two=(python -m torch.distributed.run --standalone --nproc-per-node=2)
four=(python -m torch.distributed.run --standalone --nproc-per-node=4)
join() {
    local failed=0 pid
    for pid in "$@"; do wait "$pid" || failed=1; done
    return "$failed"
}
if [[ "$case_name" == restart_transfer ]]; then
    CUDA_VISIBLE_DEVICES="$pair_a" "${two[@]}" "${train[@]}" --save "$out/control" --audit-dir "$out/control-trace" >"$out/control.log" 2>&1 & a=$!
    (
        export CUDA_VISIBLE_DEVICES="$pair_b"
        "${two[@]}" "${train[@]}" --save "$out/split" --save-interval 3 --exit-interval 3 --audit-dir "$out/split-trace" >"$out/three.log" 2>&1
        "${two[@]}" "${train[@]}" --load "$out/split" --save "$out/split" --view-workers 2 --audit-dir "$out/split-trace" >"$out/five.log" 2>&1
    ) & b=$!
    join "$a" "$b"
    CUDA_VISIBLE_DEVICES="${devices[0]}" python -m examples.timeseries.verify_resume --control "$out/control" --resumed "$out/split" \
        --control-trace "$out/control-trace" --resumed-trace "$out/split-trace" >"$out/restart.log" 2>&1 & a=$!
    CUDA_VISIBLE_DEVICES="${devices[1]}" python -m examples.timeseries.checkpoint export-encoder --checkpoint "$out/control" --output "$out/online" >"$out/online.log" 2>&1 & b=$!
    CUDA_VISIBLE_DEVICES="${devices[2]}" python -m examples.timeseries.checkpoint export-encoder \
        --source ema --checkpoint "$out/control" --output "$out/ema" >"$out/ema.log" 2>&1 & c=$!
    CUDA_VISIBLE_DEVICES="${devices[3]}" python "$root/resume_throughput.py" "$out/control.log" "$out/five.log" >"$out/resume-throughput.json" & d=$!
    join "$a" "$b" "$c" "$d"
    fit() {
        local mode=$1
        local args=(-m examples.timeseries.finetune "${common[@]}" --encoder "$out/online" --labels "$out/input/labels.json" --task forecast --encoder-mode "$mode")
        "${two[@]}" "${args[@]}" --save "$out/$mode-control" --audit-dir "$out/$mode-control-audit" >"$out/$mode-control.log" 2>&1
        "${two[@]}" "${args[@]}" --save "$out/$mode-split" --save-interval 3 --exit-interval 3 --audit-dir "$out/$mode-audit" >"$out/$mode-three.log" 2>&1
        "${two[@]}" "${args[@]}" --load "$out/$mode-split" --save "$out/$mode-split" --audit-dir "$out/$mode-audit" >"$out/$mode-five.log" 2>&1
        python -m examples.timeseries.verify_fit --mode "$mode" --control "$out/$mode-control" --resumed "$out/$mode-split" --audit "$out/$mode-audit" --control-audit "$out/$mode-control-audit" >"$out/$mode-verify.log" 2>&1
    }
    CUDA_VISIBLE_DEVICES="$pair_a" fit frozen & a=$!
    CUDA_VISIBLE_DEVICES="$pair_b" fit full & b=$!
    join "$a" "$b"
elif [[ "$case_name" == supervised_tasks ]]; then
    python "$root/supervised_fixture.py" --manifest "$out/input/manifest.json" --config examples/timeseries/configs/smoke.yaml --destination "$out/tasks"
    fit_args=(--run-config "$out/tasks/fit-config.json" --data-manifest "$out/input/manifest.json" --distributed-timeout-minutes 2)
    small=(-m examples.timeseries.pretrain_jepa --run-config examples/timeseries/configs/smoke.yaml --data-manifest "$out/tasks/nine/manifest.json")
    CUDA_VISIBLE_DEVICES="$pair_a" "${two[@]}" "${small[@]}" --save "$out/epoch-control" --audit-dir "$out/epoch-control-trace" >"$out/epoch-control.log" 2>&1 & a=$!
    (
        export CUDA_VISIBLE_DEVICES="$pair_b"
        "${two[@]}" "${small[@]}" --save "$out/epoch-split" --exit-interval 3 --save-interval 3 --audit-dir "$out/epoch-split-trace" >"$out/epoch-three.log" 2>&1
        "${two[@]}" "${small[@]}" --save "$out/epoch-split" --load "$out/epoch-split" --view-workers 2 --audit-dir "$out/epoch-split-trace" >"$out/epoch-five.log" 2>&1
    ) & b=$!
    join "$a" "$b"
    CUDA_VISIBLE_DEVICES="${devices[0]}" python -m examples.timeseries.verify_resume --control "$out/epoch-control" --resumed "$out/epoch-split" \
        --control-trace "$out/epoch-control-trace" --resumed-trace "$out/epoch-split-trace" >"$out/epoch-verify.log" 2>&1 & a=$!
    CUDA_VISIBLE_DEVICES="${devices[1]}" python -m examples.timeseries.checkpoint export-encoder --checkpoint "$out/epoch-control" --output "$out/online" >"$out/online.log" 2>&1 & b=$!
    join "$a" "$b"
    for kind in sequence token forecast; do
        for topology in dense pp cp; do
            case "$topology" in
                dense) flags=();;
                pp) flags=(--pipeline-model-parallel-size 2);;
                cp) flags=(--context-parallel-size 2 --bf16 --attention-backend fused);;
            esac
            for lane in 0 1; do
                modes=(frozen full); pairs=("$pair_a" "$pair_b")
                name="$kind-$topology-${modes[lane]}"
                CUDA_VISIBLE_DEVICES="${pairs[lane]}" "${two[@]}" -m examples.timeseries.finetune "${fit_args[@]}" \
                    --encoder "$out/online" --encoder-mode "${modes[lane]}" \
                    --task-spec "$out/tasks/$kind-task.json" \
                    --labels "$out/tasks/$kind-labels.json" \
                    --audit-dir "$out/$name" "${flags[@]}" >"$out/$name.log" 2>&1 & pids[lane]=$!
            done
            join "${pids[@]}"
        done
    done
    python "$root/check_supervised.py" "$out"
elif [[ "$case_name" == parallel_parity ]]; then
    check_truncated_reader() {
        local name=$1 ranks=$2 rc=0
        shift 2
        local logs="$out/reader-$name"
        timeout 140 python -m torch.distributed.run --standalone --nproc-per-node="$ranks" \
            --log-dir "$logs" --redirects 3 "$root/reader_failure.py" "${common[@]}" \
            --train-iters 1 "$@" >"$logs.log" 2>&1 || rc=$?
        [[ $rc != 0 && $rc != 124 ]] || return 1
        local matched
        matched=$(find "$logs" -name stderr.log -exec grep -l 'truncated temporal acceptance fixture' {} + | wc -l)
        ((matched == ranks))
    }
    CUDA_VISIBLE_DEVICES="$pair_a" check_truncated_reader tp 2 --tensor-model-parallel-size 2 & a=$!
    CUDA_VISIBLE_DEVICES="$pair_b" check_truncated_reader cp 2 --context-parallel-size 2 --bf16 --attention-backend fused & b=$!
    join "$a" "$b"
    check_truncated_reader pp 4 --pipeline-model-parallel-size 2
    "${four[@]}" "${train[@]}" --train-iters 1 --save "$out/source" >"$out/source.log" 2>&1
    train_shape() {
        local name=$1 ranks=$2
        shift 2
        local dest="$out/$name"
        mkdir -p "$dest"
        python -m torch.distributed.run --standalone --nproc-per-node="$ranks" "$root/parallel_parity/train.py" "${common[@]}" \
            --source-weights "$out/source" --train-iters 2 --save-interval 1 \
            --audit-dir "$dest/trace" --save "$dest/save" "$@" >"$dest/train.log" 2>&1
    }
    for shape in dense tp pp cp; do
        options=()
        case "$shape" in
            tp) options=(--tensor-model-parallel-size 2 --sequence-parallel);;
            pp) options=(--pipeline-model-parallel-size 2);;
            cp) options=(--context-parallel-size 2 --bf16 --attention-backend fused);;
        esac
        train_shape "$shape" 4 "${options[@]}"
    done
    CUDA_VISIBLE_DEVICES="$pair_a" train_shape bf16 2 --bf16 --attention-backend fused & a=$!
    CUDA_VISIBLE_DEVICES="$pair_b" train_shape thd 2 --bf16 --attention-backend fused --micro-batch-size 2 --layout thd & b=$!
    join "$a" "$b"
    for i in 0 1 2 3; do
        names=(tp pp cp thd)
        precision=fp32; base=dense
        if ((i >= 2)); then precision=bf16; base=bf16; fi
        CUDA_VISIBLE_DEVICES="${devices[i]}" python "$root/parallel_parity/compare.py" --reference "$out/$base" --candidate "$out/${names[i]}" \
            --precision "$precision" --output "$out/${names[i]}-comparison.json" >"$out/${names[i]}-comparison.log" 2>&1 & pids[i]=$!
    done
    join "${pids[@]}"
else
    echo "Unknown temporal functional case $case_name" >&2
    exit 2
fi
