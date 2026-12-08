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
ranks=${#devices[@]}
case "$case_name" in
    release_replay|benchmark_only|benchmark_collectives) [[ $ranks == 1 || $ranks == 4 ]];;
    *) [[ $ranks == 4 ]];;
esac
launcher=(python -m torch.distributed.run --standalone --nproc-per-node="$ranks")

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
    "${launcher[@]}" -m examples.jepa.pretrain --run-config "examples/jepa/configs/${profile}_ci.yaml" \
        --data-manifest "$input" --save "$saved" "$@"
}

restart() {
    local profile=$1 input=$2 dest=$3 encoder_source=online
    if [[ "$profile" == levjepa_video_v16 ]]; then encoder_source=ema; fi
    mkdir -p "$dest"
    train "$profile" "$input" "$dest/control" --audit-dir "$dest/control-trace"
    train "$profile" "$input" "$dest/split" --save-interval 3 --exit-interval 3 --audit-dir "$dest/split-trace"
    train "$profile" "$input" "$dest/split" --load "$dest/split" --audit-dir "$dest/split-trace" --view-workers 2
    python -m examples.jepa.verify_resume --control "$dest/control" --resumed "$dest/split" \
        --control-trace "$dest/control-trace" --resumed-trace "$dest/split-trace"
    python -m examples.jepa.checkpoint export-encoder --checkpoint "$dest/control" \
        --source "$encoder_source" --output "$dest/encoder"
}

terminal_fit() {
    local cfg=$1 manifest=$2 dest=$3
    python -m examples.jepa.checkpoint export-encoder --checkpoint "$dest/full" --output "$dest/full-encoder"
    "${launcher[@]}" -m examples.jepa.fit --run-config "$cfg" --data-manifest "$manifest" \
        --encoder "$dest/full-encoder" --encoder-mode frozen --save "$dest/full-probe"
    "${launcher[@]}" -m examples.jepa.evaluate --run-config "$cfg" --data-manifest "$manifest" \
        --checkpoint "$dest/full-probe" --split test --output "$dest/full-metrics.json"
}

verify_video() {
    local manifest=$1 fit=$2 metrics=$3 result=$4
    python tests/functional_tests/test_cases/jepa_objectives/verify_video_probe.py \
        --manifest "$manifest" --checkpoint "$fit" --metrics "$metrics" --output "$result"
}

fit_video_pixels() {
    local cfg=$1 manifest=$2 encoder=$3 dest=$4
    shift 4
    "${launcher[@]}" -m examples.jepa.fit --run-config "$cfg" --data-manifest "$manifest" \
        --encoder "$encoder" --encoder-mode frozen --task pixel_forecast --save "$dest/pixels" "$@"
    python tests/functional_tests/test_cases/jepa_objectives/verify_fit_state.py \
        --fit "$dest/pixels" --encoder "$encoder" --mode frozen --output "$dest/pixels-state.json"
    "${launcher[@]}" -m examples.jepa.evaluate --run-config "$cfg" --data-manifest "$manifest" \
        --checkpoint "$dest/pixels" --split test --output "$dest/pixels.json"
    verify_video "$manifest" "$dest/pixels" "$dest/pixels.json" "$dest/pixels-oracle.json"
}

benchmark_configs() {
    local stem="${1}_bf16"
    if [[ "$1" == ts_jepa_weather ]]; then stem+=_fp32_predictor; fi
    control_cfg="${MEGATRON_JEPA_BENCHMARK_CONTROL:-examples/jepa/configs/${stem}_control.yaml}"
    local candidate=${stem}_candidate
    if [[ "$1" == lejepa_image ]]; then
        candidate=${stem}_prepass_candidate
    elif [[ "$1" == levjepa_video_v1 || "$1" == levjepa_video_v2 ]]; then
        candidate=${stem}_patches_candidate
    fi
    candidate_cfg="${MEGATRON_JEPA_BENCHMARK_CANDIDATE:-examples/jepa/configs/${candidate}.yaml}"
}

prepare_benchmark() {
    if [[ -n ${MEGATRON_JEPA_WEATHER_TRAIN_STRIDE:-} ]]; then
        set -- "$@" --weather-train-stride "$MEGATRON_JEPA_WEATHER_TRAIN_STRIDE"
    fi
    prepare "$@"
}

case "$case_name" in
    step_contract|step_overflow)
        program=tests/functional_tests/test_cases/jepa_objectives/step_contract.py
        options=(--train-iters 5)
        if [[ "$case_name" == step_overflow ]]; then
            options=(--train-iters 2 --force-overflow --fp16 --initial-loss-scale 32 --hysteresis 1)
        fi
        pids=()
        for lane in 0 1; do
            dest="$output/pair-$lane"
            mkdir "$dest"
            CUDA_VISIBLE_DEVICES="${devices[lane*2]},${devices[lane*2+1]}" \
                python -m torch.distributed.run --standalone --nproc-per-node=2 \
                --log-dir "$dest/workers" --redirects 3 "$program" --audit-output "$dest" \
                --num-layers 1 --hidden-size 16 --num-attention-heads 1 --seq-length 2 \
                --max-position-embeddings 2 --micro-batch-size 1 --global-batch-size 2 \
                "${options[@]}" --lr .01 --min-lr .01 --lr-decay-style constant \
                --weight-decay .01 --clip-grad 0 --dataloader-type external \
                --distributed-timeout-minutes 2 --log-interval 1 --eval-iters 0 > "$dest/launch.log" 2>&1 &
            pids+=("$!")
        done
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        exit "$failed"
        ;;
    train_profiles)
        profiles=(lejepa_image levjepa_video_v1 levjepa_video_v2 levjepa_video_v16 ts_jepa_weather lejepa_temporal levjepa_temporal shared_temporal_forecast)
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
                "${launcher[@]}" -m examples.jepa.fit --run-config "$cfg" --data-manifest "$manifest" \
                    --encoder "$output/restart/encoder" --encoder-mode "$mode" --save "$output/$mode" --epochs 2
                python tests/functional_tests/test_cases/jepa_objectives/verify_fit_state.py \
                    --fit "$output/$mode" --encoder "$output/restart/encoder" --mode "$mode" \
                    --output "$output/$mode-state.json"
                "${launcher[@]}" -m examples.jepa.evaluate --run-config "$cfg" --data-manifest "$manifest" \
                    --checkpoint "$output/$mode" --split test --output "$output/$mode.json"
                if [[ "$profile" == levjepa_video* ]]; then
                    verify_video "$manifest" "$output/$mode" "$output/$mode.json" "$output/$mode-oracle.json"
                fi
            done
            if [[ "$profile" == levjepa_video* ]]; then
                fit_video_pixels "$cfg" "$manifest" "$output/restart/encoder" "$output" --epochs 2
            fi
        fi
        ;;
    weather_scaling)
        : "${MEGATRON_JEPA_DEVICE:?set the exact GPU model}"
        : "${MEGATRON_JEPA_DENSE_BF16_TFLOPS:?set the dense BF16 TFLOPs per GPU}"
        : "${MEGATRON_JEPA_PEAK_SOURCE:?identify the peak specification}"
        prepare ts_jepa_weather "$output/input" --weather-train-stride 32
        manifest="$output/input/manifest.json"
        python -m examples.jepa.weather_scaling prepare "$output" --devices "$ranks"
        for size in reference larger; do
            for batch in 4 8 16 32; do
                cell="$output/$size-$batch"
                for arm in control candidate; do
                    "${launcher[@]}" -m examples.jepa.pretrain --data-manifest "$manifest" \
                        --run-config "$cell/$arm.yaml" --save "$cell/eight-$arm" \
                        --audit-dir "$cell/trace-$arm" --save-interval 8 --exit-interval 8 \
                        > "$cell/eight-$arm.log" 2>&1
                done
                diff -qr "$cell/trace-control" "$cell/trace-candidate"
                comparison=0
                python -m examples.jepa.compare_layouts --precision bf16 --report-rejection \
                    --control "$cell/eight-control" --candidate "$cell/eight-candidate" \
                    --output "$cell/parity.json" > "$cell/parity.log" 2>&1 || comparison=$?
                if [[ $comparison != 0 && $comparison != 3 ]]; then exit "$comparison"; fi
                "${launcher[@]}" -m examples.jepa.pretrain --data-manifest "$manifest" \
                    --run-config "$cell/candidate.yaml" --save "$cell/timed" \
                    --benchmark-output "$cell/timing.json" > "$cell/timing.log" 2>&1
            done
        done
        python -m examples.jepa.weather_scaling report "$output" --devices "$ranks" \
            --device "$MEGATRON_JEPA_DEVICE" --peak "$MEGATRON_JEPA_DENSE_BF16_TFLOPS" \
            --peak-source "$MEGATRON_JEPA_PEAK_SOURCE"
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
    validation_aggregation)
        "${launcher[@]}" --log-dir="$output/ranks" --tee 3 -m pytest -q -o addopts='' \
            tests/unit_tests/jepa_objectives/test_validation.py::test_fixed_batch_validation_aggregation
        ;;
    validation_isolation)
        profile=shared_temporal_forecast
        prepare "$profile" "$output/input"
        manifest="$output/input/manifest.json"
        train "$profile" "$manifest" "$output/train-control" --audit-dir "$output/trace-control" \
            > "$output/control.log" 2>&1
        "${launcher[@]}" tests/functional_tests/test_cases/jepa_objectives/permute_validation.py \
            --run-config "examples/jepa/configs/${profile}_ci.yaml" --data-manifest "$manifest" \
            --save "$output/train-perturbed" --audit-dir "$output/trace-perturbed" \
            > "$output/perturbed.log" 2>&1
        python -m examples.jepa.verify_resume --control "$output/train-control" \
            --resumed "$output/train-perturbed" --control-trace "$output/trace-control" \
            --resumed-trace "$output/trace-perturbed" > "$output/state.log"
        python - "$output" <<'PY'
import json
import math
import sys
from pathlib import Path

directory = Path(sys.argv[1])


def metric(path):
    reports = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    return [row["terms"]["forecast_power"] for row in reports if "forecast_power" in row.get("terms", {})][-1]

control = metric(directory / "control.log")
perturbed = metric(directory / "perturbed.log")
assert control["count"] == perturbed["count"] > 0
assert not math.isclose(control["value"], perturbed["value"], abs_tol=1e-6, rel_tol=0)
(directory / "validation.json").write_text(json.dumps({"control": control, "permuted": perturbed}) + "\n")
PY
        ;;
    dp_packing)
        "${launcher[@]}" -m pytest -q -o addopts='' tests/unit_tests/jepa_objectives/test_parallel.py \
            tests/unit_tests/jepa_objectives/test_image.py
        ;;
    tensor_optimizer)
        profile=${MEGATRON_JEPA_PROFILE:-lejepa_temporal}
        layouts=tests/unit_tests/jepa_objectives/test_tensor_layout.py
        suffix=
        case "$profile" in
            lejepa_image) test=test_weight_aligned_image_fp32_affines;;
            levjepa_video_v1) test=test_weight_aligned_video_v1_fp32_backbone;;
            lejepa_temporal|levjepa_temporal) test="test_weight_aligned_temporal_fp32_affines[$profile]";;
            levjepa_video_v2) test=test_weight_aligned_video_v2_fp32_backbone;;
            ts_jepa_weather) test=test_weight_aligned_weather_fp32_layout;;
            shared_temporal_forecast) suffix=_raw; test="test_weight_aligned_temporal_fp32_affines[$profile]";;
            *) echo "no TP2 qualification preset for $profile" >&2; exit 2;;
        esac
        "${launcher[@]}" -m pytest -q -o addopts='' "$layouts::$test"
        prepare "$profile" "$output/input"
        manifest="$output/input/manifest.json"
        python - "$profile" "$suffix" "$output" <<'PY'
import sys
from pathlib import Path

import yaml

from examples.jepa.config import read_profile

profile, suffix, output = sys.argv[1:]
configs = Path("examples/jepa/configs")
variants = {
    mode: read_profile(configs / f"{profile}_{mode}{suffix}_ci.yaml")
    for mode in ("tp2", "tp2_sp", "tp2_sp_sharded")
}
variants["dense"] = dict(variants["tp2"], tensor_parallel=1, sequence_parallel=False)
for mode, preset in variants.items():
    (Path(output) / f"{mode}.yaml").write_text(yaml.safe_dump(preset), encoding="utf-8")
PY
        two=(python -m torch.distributed.run --standalone --nproc-per-node=2)
        aligned=tests/functional_tests/test_cases/jepa_objectives/train_aligned.py
        weights="$output/initial"
        "${two[@]}" "$aligned" --alignment write --initial-weights "$weights" \
            --run-config "$output/dense.yaml" --data-manifest "$manifest" --save "$output/dense" \
            --audit-dir "$output/dense-trace" --save-interval 8 --exit-interval 8
        failed=0
        for mode in tp2 tp2_sp tp2_sp_sharded; do
            cfg="$output/$mode.yaml"
            "${launcher[@]}" "$aligned" --alignment read --initial-weights "$weights" \
                --run-config "$cfg" --data-manifest "$manifest" --save "$output/$mode" \
                --audit-dir "$output/$mode-trace" --save-interval 8 --exit-interval 8
            diff -r "$output/dense-trace" "$output/$mode-trace"
            if ! python -m examples.jepa.compare_layouts --report-rejection --control "$output/dense" \
                --candidate "$output/$mode" --precision bf16 --output "$output/$mode-parity.json"; then
                failed=1
                continue
            fi
            "${launcher[@]}" "$aligned" --alignment read --initial-weights "$weights" \
                --run-config "$cfg" --data-manifest "$manifest" --save "$output/$mode-split" \
                --audit-dir "$output/$mode-split-trace" --save-interval 3 --exit-interval 3
            "${launcher[@]}" -m examples.jepa.pretrain --run-config "$cfg" --data-manifest "$manifest" \
                --load "$output/$mode-split" --save "$output/$mode-split" \
                --audit-dir "$output/$mode-split-trace" --save-interval 8 --exit-interval 8 --view-workers 2
            python -m examples.jepa.verify_resume --control "$output/$mode" \
                --resumed "$output/$mode-split" --control-trace "$output/$mode-trace" \
                --resumed-trace "$output/$mode-split-trace"
            python -m examples.jepa.checkpoint export-encoder --checkpoint "$output/$mode-split" \
                --output "$output/$mode-encoder"
            if [[ "$profile" == shared_temporal_forecast ]]; then
                python -m examples.jepa.checkpoint export-forecast-head --head power_5m \
                    --checkpoint "$output/$mode-split" --encoder "$output/$mode-encoder" \
                    --output "$output/$mode-forecast-head"
            fi
        done
        exit "$failed"
        ;;
    pipeline)
        "${launcher[@]}" -m pytest -q -o addopts='' \
            tests/unit_tests/jepa_objectives/test_transport.py::test_pipeline_multiview_transport
        prepare levjepa_temporal "$output/input"
        "${launcher[@]}" tests/functional_tests/test_cases/jepa_objectives/pipeline_gradients.py \
            --manifest "$output/input/manifest.json" --checkpoint "$output/aligned"
        "${launcher[@]}" tests/functional_tests/test_cases/jepa_objectives/pipeline_gradients.py \
            --manifest "$output/input/manifest.json" --checkpoint "$output/aligned-frozen" \
            --frozen-downstream
        restart levjepa_temporal_pp2_raw "$output/input/manifest.json" "$output/restart"
        ;;
    context)
        "${launcher[@]}" -m pytest -q -o addopts='' \
            tests/unit_tests/jepa_objectives/test_transport.py::test_context_readout_ownership \
            tests/unit_tests/jepa_objectives/test_tensor_layout.py::test_weight_aligned_context_fp32_affines
        prepare lejepa_temporal "$output/input"
        manifest="$output/input/manifest.json"
        family=lejepa_temporal_context_bf16_fp32_affines
        two=(python -m torch.distributed.run --standalone --nproc-per-node=2)
        for scope in pure raw; do
            suffix=
            if [[ "$scope" == raw ]]; then suffix=_raw; fi
            "${two[@]}" -m examples.jepa.pretrain \
                --run-config "examples/jepa/configs/${family}_control${suffix}_ci.yaml" \
                --data-manifest "$manifest" --save "$output/$scope-control" \
                --audit-dir "$output/$scope-control-trace" --save-interval 8 --exit-interval 8
            "${launcher[@]}" -m examples.jepa.pretrain \
                --run-config "examples/jepa/configs/${family}_cp2${suffix}_ci.yaml" \
                --data-manifest "$manifest" --save "$output/$scope-cp" \
                --audit-dir "$output/$scope-cp-trace" --save-interval 8 --exit-interval 8
            diff -r "$output/$scope-control-trace" "$output/$scope-cp-trace"
            python -m examples.jepa.compare_layouts --report-rejection --control "$output/$scope-control" \
                --candidate "$output/$scope-cp" --precision bf16 --output "$output/$scope-parity.json"
        done
        restart "${family}_cp2" "$manifest" "$output/restart-pure"
        restart "${family}_cp2_raw" "$manifest" "$output/restart-raw"
        python -m examples.jepa.checkpoint export-forecast-head \
            --checkpoint "$output/restart-raw/control" --head power_5m \
            --encoder "$output/restart-raw/encoder" --output "$output/restart-raw/forecast-head"
        ;;
    benchmark_collectives)
        profile=${MEGATRON_JEPA_PROFILE:-ts_jepa_weather}
        prepare_benchmark "$profile" "$output/input"
        manifest="$output/input/manifest.json"
        benchmark_configs "$profile"
        for variant in control candidate; do
            cfg=$control_cfg
            if [[ "$variant" == candidate ]]; then cfg=$candidate_cfg; fi
            "${launcher[@]}" -m examples.jepa.pretrain --run-config "$cfg" --data-manifest "$manifest" \
                --save "$output/$variant" --benchmark-output "$output/$variant.json" \
                --collective-trace "$output/$variant-collectives"
        done
        ;;
    benchmark_only|benchmark_full)
        profile=${MEGATRON_JEPA_PROFILE:-ts_jepa_weather}
        peak=(--device "${MEGATRON_JEPA_DEVICE:?set the measured CUDA device name}"
            --dense-bf16-tflops "${MEGATRON_JEPA_DENSE_BF16_TFLOPS:?set the SKU-specific dense peak per GPU}"
            --peak-source "${MEGATRON_JEPA_PEAK_SOURCE:?set the hardware specification source}")
        prepare_benchmark "$profile" "$output/input"
        manifest="$output/input/manifest.json"
        benchmark_configs "$profile"
        for variant in control candidate; do
            cfg=$control_cfg
            if [[ "$variant" == candidate ]]; then cfg=$candidate_cfg; fi
            "${launcher[@]}" -m examples.jepa.pretrain --run-config "$cfg" --data-manifest "$manifest" \
                --save "$output/parity-$variant" --audit-dir "$output/trace-$variant" \
                --exit-interval 8 --save-interval 8
        done
        diff -r "$output/trace-control" "$output/trace-candidate"
        python -m examples.jepa.compare_layouts --report-rejection --control "$output/parity-control" \
            --candidate "$output/parity-candidate" --precision bf16 --output "$output/parity.json"
        paths=()
        for pair in 0 1 2; do
            order=(control candidate)
            if ((pair == 1)); then order=(candidate control); fi
            for variant in "${order[@]}"; do
                cfg=$control_cfg
                if [[ "$variant" == candidate ]]; then cfg=$candidate_cfg; fi
                "${launcher[@]}" -m examples.jepa.pretrain --run-config "$cfg" --data-manifest "$manifest" \
                    --save "$output/pair-$pair-$variant" --benchmark-output "$output/pair-$pair-$variant.json"
            done
            python -m examples.jepa.compare_layouts --report-rejection --control "$output/pair-$pair-control" \
                --candidate "$output/pair-$pair-candidate" --precision bf16 \
                --output "$output/pair-$pair-parity.json"
            paths+=("$output/pair-$pair-control.json" "$output/pair-$pair-candidate.json")
        done
        python -m examples.jepa.benchmark_report "${paths[@]}" "${peak[@]}" > "$output/paired.json"
        winner=$(python -c 'import json,sys; print("candidate" if json.load(open(sys.argv[1]))["performance_threshold_met"] else "control")' "$output/paired.json")
        if [[ "$winner" == control && ( "$case_name" == benchmark_only || "$profile" == levjepa_video* || ${MEGATRON_JEPA_REQUIRE_OPTIMIZATION:-0} == 1 ) ]]; then
            exit 3
        fi
        cfg=$control_cfg
        if [[ "$winner" == candidate ]]; then cfg=$candidate_cfg; fi
        printf '%s\n' "$cfg" > "$output/config-name"
        if [[ "$case_name" == benchmark_only || "$profile" == levjepa_video* ]]; then exit 0; fi
        "${launcher[@]}" -m examples.jepa.pretrain --run-config "$cfg" --data-manifest "$manifest" \
            --save "$output/full"
        terminal_fit "$cfg" "$manifest" "$output"
        [[ "$winner" == candidate ]] || exit 3
        ;;
    full_dense)
        profile=${MEGATRON_JEPA_PROFILE:-ts_jepa_weather}
        if [[ "$profile" == levjepa_video* ]]; then
            echo "Video qualification uses the compact release_replay case." >&2
            exit 2
        fi
        prepare "$profile" "$output/input"
        manifest="$output/input/manifest.json"
        cfg=${MEGATRON_JEPA_FULL_CONFIG:-examples/jepa/configs/$profile.yaml}
        if [[ $(python -c 'import sys; from examples.jepa.config import read_profile; print(read_profile(sys.argv[1])["profile"])' "$cfg") == levjepa_video* ]]; then
            echo "Video qualification uses the compact release_replay case." >&2
            exit 2
        fi
        printf '%s\n' "$cfg" > "$output/config-name"
        "${launcher[@]}" -m examples.jepa.pretrain --run-config "$cfg" --data-manifest "$manifest" \
            --save "$output/full"
        terminal_fit "$cfg" "$manifest" "$output"
        ;;
    representation_quality)
        profile=${MEGATRON_JEPA_PROFILE:-ts_jepa_weather}
        terminal=${MEGATRON_JEPA_TERMINAL:?set MEGATRON_JEPA_TERMINAL to the completed full run}
        cfg=${MEGATRON_JEPA_FULL_CONFIG:-examples/jepa/configs/$profile.yaml}
        manifest="$terminal/input/manifest.json"
        quality=tests/functional_tests/test_cases/jepa_objectives/representation_quality.py
        "${launcher[@]}" "$quality" --data-manifest "$manifest" --output "$output/initial" initialize \
            --reference "$terminal/full-encoder" --run-config "$cfg"
        for source in initial trained; do
            encoder="$output/initial"
            if [[ "$source" == trained ]]; then encoder="$terminal/full-encoder"; fi
            "${launcher[@]}" "$quality" --data-manifest "$manifest" --output "$output/$source-spectrum.json" \
                spectrum --encoder "$encoder"
        done
        "${launcher[@]}" -m examples.jepa.fit --run-config "$cfg" --data-manifest "$manifest" \
            --encoder "$output/initial" --encoder-mode frozen --save "$output/initial-probe"
        "${launcher[@]}" -m examples.jepa.evaluate --run-config "$cfg" --data-manifest "$manifest" \
            --checkpoint "$output/initial-probe" --split test --output "$output/initial-metrics.json"
        ;;
    *) echo "Unknown JEPA objective case $case_name" >&2; exit 2 ;;
esac
