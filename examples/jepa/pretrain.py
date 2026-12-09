# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Train a versioned JEPA recipe through ordinary Megatron pretraining."""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from examples.jepa.benchmark import Benchmark
from examples.jepa.checkpoint import bind_run
from examples.jepa.config import read_profile
from examples.jepa.shared_training import SharedProfile, SharedTraining
from examples.jepa.trainer import run_dense
from examples.jepa.weather_training import WeatherProfile, WeatherTraining
from examples.timeseries.checkpoint import encoder_options
from examples.timeseries.data import digest


def main():
    """Resolve a Weather or shared-view recipe before launching collectives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--load", type=Path)
    parser.add_argument("--exit-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--ckpt-step", type=int)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--benchmark-output", type=Path)
    parser.add_argument("--collective-trace", type=Path)
    parser.add_argument("--view-workers", type=int, default=0)
    parser.add_argument("--latent-encoder", type=Path)
    args = parser.parse_args()
    raw = read_profile(args.run_config)
    weather = raw.get("profile") == "ts_jepa_weather"
    video_scaling = raw.get("profile") == "levjepa_video_v16"
    profile = WeatherProfile(**raw) if weather else SharedProfile(**raw)
    if video_scaling:
        from megatron.core.optimizer.emerging_optimizers import HAVE_EMERGING_OPTIMIZERS

        if not HAVE_EMERGING_OPTIMIZERS:
            raise RuntimeError("LeVJEPA 1.6 requires the pinned Emerging Optimizers dependency")
    if weather and args.latent_encoder is not None:
        raise ValueError("Weather uses its own masked teacher")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    runner = (
        WeatherTraining(args.data_manifest, profile)
        if weather
        else SharedTraining(args.data_manifest, profile, latent_encoder=args.latent_encoder)
    )
    runner.audit_dir = args.audit_dir
    if args.audit_dir is not None:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
    decay = 0.01 if weather else profile.decay
    video = not weather and profile.modality == "video"
    benchmark = None
    attempts = runner.attempts
    if args.collective_trace is not None and args.benchmark_output is None:
        parser.error("--collective-trace requires --benchmark-output")
    if args.benchmark_output is not None:
        if args.load is not None or args.exit_interval is not None:
            raise ValueError("matched timing requires fresh uninterrupted runs")
        if profile.tensor_parallel != 1 or (
            not weather and (profile.context_parallel != 1 or profile.pipeline_parallel != 1)
        ):
            raise ValueError("this benchmark measures one data-parallel group")
        identity = asdict(profile)
        if weather and not profile.predictor_fp32:
            del identity["predictor_fp32"]
        if weather and not profile.layout_fp32:
            del identity["layout_fp32"]
        if not weather and not profile.muon_source_ranks:
            del identity["muon_source_ranks"]
        if not weather and not video_scaling:
            del identity["warmup_updates"], identity["decay_updates"]
        if not weather and not profile.image_fp32_reductions:
            del identity["image_fp32_reductions"]
        if not weather and not profile.image_fp32_affines:
            del identity["image_fp32_affines"]
        if not weather and not profile.video_fp32_backbone:
            del identity["video_fp32_backbone"]
        if not weather and not profile.temporal_fp32_affines:
            del identity["temporal_fp32_affines"]
        if not weather and not profile.context_fp32_projections:
            del identity["context_fp32_projections"]
        if not weather and not profile.context_fp32_attention:
            del identity["context_fp32_attention"]
        if not weather and not profile.context_fp32_slots:
            del identity["context_fp32_slots"]
        if not weather and not profile.context_fp32_affines:
            del identity["context_fp32_affines"]
        for variant in (
            "compile_sigreg",
            "sigreg_chunk_size",
            "compile_video_rope",
            "shape_batching",
            "batch_image_prepass",
            "distributed_stats",
            "vectorized",
            "three_patch_attention",
            "reuse_media_source",
            "prefetch_video_views",
            "pack_video_patches",
            "reuse_temporal_features",
            "cache_temporal_prefixes",
            "reuse_single_forward",
            "rank_ordered_video_dp",
            "rank_ordered_dp",
        ):
            identity.pop(variant, None)
        identity = {
            "profile": identity,
            "manifest_sha256": digest(args.data_manifest),
            "objective_sha256": runner.program.digest,
        }
        benchmark = Benchmark(
            args.benchmark_output, identity, collective_trace=args.collective_trace
        )
        runner.benchmark = benchmark
        attempts = benchmark.warmup + benchmark.measured
        if runner.attempts < attempts:
            raise ValueError("benchmark needs a profile with at least 120 attempts")
    save_interval = attempts if benchmark else args.save_interval or min(500, runner.epoch_attempts)
    if type(save_interval) is not int or save_interval < 1:
        raise ValueError("save interval must be positive")
    pipelined = not weather and profile.pipeline_parallel == 2
    context_parallel = not weather and profile.context_parallel == 2
    local_optimizer_metadata = pipelined or (
        not weather
        and (profile.context_fp32_affines or profile.temporal_fp32_affines)
        and not profile.distributed_optimizer
        and bool(runner.program.heads)
    )
    if pipelined:
        sequence = profile.pipeline_capacity * len(runner.roles)
    else:
        sequence = 12 if context_parallel else 10
    flags = [
        "--num-layers",
        str(profile.layers),
        "--hidden-size",
        str(profile.width),
        "--num-attention-heads",
        str(profile.heads),
        "--seq-length",
        str(sequence),
        "--max-position-embeddings",
        str(sequence),
        "--global-batch-size",
        str(profile.global_batch),
        "--micro-batch-size",
        str(profile.micro_batch),
        "--seed",
        str(profile.seed),
        "--train-iters",
        str(attempts),
        "--lr",
        str(profile.lr),
        "--min-lr",
        str(profile.lr / 2),
        "--lr-decay-style",
        "constant",
        "--weight-decay",
        str(decay),
        "--adam-beta2",
        "0.95" if video else "0.999",
        "--clip-grad",
        "1" if video_scaling or (video and profile.profile.endswith("v2")) else "0",
        "--hidden-dropout",
        "0",
        "--attention-dropout",
        "0",
        "--dataloader-type",
        "external",
        "--save",
        str(args.save),
        "--save-interval",
        str(save_interval),
        "--eval-interval",
        str(runner.epoch_attempts),
        "--eval-iters",
        "0" if benchmark else "1",
        "--ckpt-format",
        "torch_dist",
        "--log-interval",
        str(min(10, runner.epoch_attempts)),
    ]
    if args.load is not None:
        flags.extend(("--load", str(args.load)))
    if args.exit_interval:
        flags.extend(("--exit-interval", str(args.exit_interval)))
    if video_scaling or (video and profile.profile.endswith("v1")):
        flags.extend(("--norm-epsilon", "0.000001"))
    if video_scaling:
        flags.extend(
            (
                "--optimizer",
                "muon",
                "--muon-momentum",
                "0.95",
                "--muon-nesterov",
                "--muon-no-split-qkv",
                "--muon-scale-mode",
                "unit_rms_norm",
                "--muon-num-ns-steps",
                "5",
                "--muon-extra-scale-factor",
                "0.2",
                "--muon-scalar-optimizer",
                "adam",
            )
        )
    if profile.precision == "bf16":
        flags.append("--bf16")
    if profile.tensor_parallel > 1:
        flags.extend(("--tensor-model-parallel-size", str(profile.tensor_parallel)))
        if profile.sequence_parallel:
            flags.append("--sequence-parallel")
        if profile.distributed_optimizer:
            flags.extend(("--use-distributed-optimizer", "--dist-ckpt-optim-fully-reshardable"))
    if context_parallel:
        flags.extend(
            (
                "--context-parallel-size",
                str(profile.context_parallel),
                "--attention-backend",
                "fused",
            )
        )
        if profile.context_communication is not None:
            flags.extend(("--cp-comm-type", profile.context_communication))
    if pipelined:
        flags.extend(("--pipeline-model-parallel-size", "2"))
    sys.argv[1:] = flags

    def configure(megatron_args, config):
        if not weather and profile.uses_ordered_dp:
            config.ddp.rank_ordered_grad_reduce = True
            config.ddp.grad_reduce_in_fp32 = True
        config.optimizer.exclude_bias_norm_from_weight_decay = video
        # Keep empty master-parameter groups when native FP32 parameters and
        # BF16 forecast-head parameters occupy different optimizer groups.
        config.optimizer.pipeline_local_checkpoint = local_optimizer_metadata
        if runner.program.heads:
            config.optimizer.conditional_head_groups = list(runner.program.heads)
        lanes = megatron_args.data_parallel_size
        if profile.global_batch % (profile.micro_batch * lanes):
            raise ValueError("global batch must be divisible by local microbatch times DP")
        if (
            not weather
            and profile.reuse_single_forward
            and profile.global_batch != profile.micro_batch * lanes
        ):
            raise ValueError(
                "single-forward readouts require one microbatch per data-parallel lane"
            )
        profile_state = asdict(profile)
        if not weather and not profile.muon_source_ranks:
            del profile_state["muon_source_ranks"]
        if not weather and not profile.batch_image_prepass:
            del profile_state["batch_image_prepass"]
        if not weather and profile.sigreg_chunk_size == SharedProfile.sigreg_chunk_size:
            del profile_state["sigreg_chunk_size"]
        if not weather and not profile.compile_sigreg:
            del profile_state["compile_sigreg"]
        if not weather and not profile.compile_video_rope:
            del profile_state["compile_video_rope"]
        if weather and not profile.predictor_fp32:
            del profile_state["predictor_fp32"]
        if weather and not profile.layout_fp32:
            del profile_state["layout_fp32"]
        if not weather and not video_scaling:
            del profile_state["warmup_updates"], profile_state["decay_updates"]
        if not weather and not profile.image_fp32_reductions:
            del profile_state["image_fp32_reductions"]
        if not weather and not profile.image_fp32_affines:
            del profile_state["image_fp32_affines"]
        if not weather and not profile.video_fp32_backbone:
            del profile_state["video_fp32_backbone"]
        if not weather and not profile.temporal_fp32_affines:
            del profile_state["temporal_fp32_affines"]
        if not weather and not profile.reuse_temporal_features:
            del profile_state["reuse_temporal_features"]
        if not weather and not profile.cache_temporal_prefixes:
            del profile_state["cache_temporal_prefixes"]
        if not weather and not profile.reuse_single_forward:
            del profile_state["reuse_single_forward"]
        if not weather:
            del profile_state["rank_ordered_dp"], profile_state["rank_ordered_video_dp"]
            if profile.uses_ordered_dp:
                # Preserve the descriptor of existing ordered video checkpoints for either spelling.
                profile_state["rank_ordered_video_dp" if video else "rank_ordered_dp"] = True
        if not weather and profile.context_communication is None:
            del profile_state["context_communication"]
        if not weather and not profile.context_fp32_replicated:
            del profile_state["context_fp32_replicated"]
        if not weather and not profile.context_fp32_projections:
            del profile_state["context_fp32_projections"]
        if not weather and not profile.context_fp32_attention:
            del profile_state["context_fp32_attention"]
        if not weather and not profile.context_fp32_slots:
            del profile_state["context_fp32_slots"]
        if not weather and not profile.context_fp32_affines:
            del profile_state["context_fp32_affines"]
        if not weather and not profile.reuse_media_source:
            del profile_state["reuse_media_source"]
        if not weather and not profile.prefetch_video_views:
            del profile_state["prefetch_video_views"]
        if not weather and not profile.pack_video_patches:
            del profile_state["pack_video_patches"]
        if not weather and profile.view_threads == 0:
            del profile_state["view_threads"]
        if weather and not profile.three_patch_attention:
            del profile_state["three_patch_attention"]
        if weather and profile.tensor_parallel == 1:
            for option in ("tensor_parallel", "sequence_parallel", "distributed_optimizer"):
                del profile_state[option]
        descriptor = {
            "format": "jepa_training",
            "version": 2,
            "profile": profile_state,
            "objective_sha256": runner.program.digest,
            "input_sha256": digest(args.data_manifest),
            "prefix_inventory": runner.prefix_inventory(),
            "topology": {
                "dp": lanes,
                "tp": megatron_args.tensor_model_parallel_size,
                "cp": megatron_args.context_parallel_size,
                "pp": megatron_args.pipeline_model_parallel_size,
            },
            "positions": 10,
            "patch_length": 32,
            "train_attempts": attempts,
            "purpose": "benchmark" if benchmark else "training",
            "decay_excludes_bias_norm": video,
            "normalizer": runner.source.document["normalizer"] if weather else None,
            "encoder_options": encoder_options(config.model.transformer),
            "non_homogeneous_layers": config.model.transformer.hetereogenous_dist_checkpoint,
            "backbone": None if weather else runner.backbone(),
            "components": {
                "projector": "projected_views" in runner.program.inputs,
                "heads": list(runner.program.heads),
                "forecast_teacher": not weather and runner.owns_teacher,
            },
        }
        if local_optimizer_metadata:
            descriptor["optimizer_layout"] = "pipeline_local_v1"
        if args.ckpt_step is not None and args.load is None:
            raise ValueError("--ckpt-step requires --load")
        chosen = bind_run(
            args.save, descriptor, load=args.load, step=args.ckpt_step, require_teacher=weather
        )
        if not weather and profile.updates is not None and benchmark is None:
            config.train.successful_update_limit = profile.updates
        if chosen is not None:
            config.checkpoint.ckpt_step = chosen

    iterator = runner.next_train_iterator
    if benchmark is not None:

        def timed_iterator(index, current):
            return benchmark.start(index, iterator, current)

    if args.view_workers < 0:
        raise ValueError("reader worker count may not be negative")
    if args.view_workers:
        from examples.jepa.reader_pool import OrderedReadPool

        runner.reader_pool = OrderedReadPool(args.view_workers)
    try:
        run_dense(
            runner,
            callbacks=(runner, benchmark) if benchmark is not None else (runner,),
            next_train_iterator=timed_iterator if benchmark is not None else iterator,
            run_eval=runner.run_eval,
            configure=configure,
            tensor_parallel=profile.tensor_parallel == 2,
            context_parallel=context_parallel,
            pipeline_parallel=pipelined,
        )

    finally:
        if not weather and runner.prefetch_pool is not None:
            runner.prefetch_pool.shutdown(cancel_futures=True)
        if runner.reader_pool is not None:
            runner.reader_pool.close()
        if not weather and runner.transform_pool is not None:
            runner.transform_pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
