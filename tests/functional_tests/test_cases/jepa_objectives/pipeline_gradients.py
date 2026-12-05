# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare learned pipeline activations against an aligned dense temporal learner."""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from examples.jepa.config import read_profile
from examples.jepa.pretrain import main as pretrain
from examples.jepa.shared_training import SharedProfile, SharedTraining
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig


class EmptyPipelineTargets(SharedTraining):
    """Keep one scheduled query batch while removing its owned raw observations."""

    def next_train_iterator(self, attempt, current):
        self.empty_attempt = attempt == 1
        return super().next_train_iterator(attempt, current)

    def _targets(self, batch, split):
        targets = super()._targets(batch, split)
        if split == "train" and self.empty_attempt:
            return {
                query: (replace(raw, valid=torch.zeros_like(raw.valid)), latent)
                for query, (raw, latent) in targets.items()
            }
        return targets

    def on_train_step_start(self, context):
        super().on_train_step_start(context)
        if self.empty_attempt and self.loss_owner:
            self.head_before = {
                name: value.detach().clone()
                for name, value in self.model.heads.state_dict().items()
            }
            self.clock_before = self.model.head_successful_updates.detach().clone()

    def on_train_step_end(self, context):
        super().on_train_step_end(context)
        if self.empty_attempt:
            assert not context.skipped_iter
            if self.loss_owner:
                assert not self.head_clock.active
                assert torch.equal(self.model.head_successful_updates, self.clock_before)
                assert all(
                    torch.equal(value, self.head_before[name])
                    for name, value in self.model.heads.state_dict().items()
                )
            print(
                f"rank {dist.get_rank()} accepted the shared step with empty raw targets",
                flush=True,
            )


def check_empty_targets(manifest, output):
    args = [
        "pretrain",
        "--run-config",
        "examples/jepa/configs/levjepa_temporal_pp2_raw_ci.yaml",
        "--data-manifest",
        str(manifest),
        "--save",
        str(output),
        "--exit-interval",
        "3",
        "--save-interval",
        "3",
    ]
    with (
        patch("examples.jepa.pretrain.SharedTraining", EmptyPipelineTargets),
        patch.object(sys, "argv", args),
    ):
        try:
            pretrain()
        except SystemExit as exc:
            assert exc.code == 0
    assert (output / "latest_checkpointed_iteration.txt").read_text().strip() == "3"


def check_reader_failure(manifest, output):
    """Inject one reader's I/O error before the ordinary pipeline schedule."""
    rank = int(os.environ["RANK"])
    original = SharedTraining._sample
    fault = "injected public fixture reader failure"

    def sample(runner, split, *args, **kwargs):
        if rank == 0 and split == "train":
            raise OSError(fault)
        return original(runner, split, *args, **kwargs)

    args = [
        "pretrain",
        "--run-config",
        "examples/jepa/configs/levjepa_temporal_pp2_raw_ci.yaml",
        "--data-manifest",
        str(manifest),
        "--save",
        str(output),
    ]
    with patch.object(SharedTraining, "_sample", sample), patch.object(sys, "argv", args):
        try:
            pretrain()
        except ValueError as exc:
            assert str(exc) == f"JEPA input preflight failed: lane 0 OSError: {fault}"
        else:
            raise AssertionError("pipeline continued after a reader failed")
    assert not (output / "latest_checkpointed_iteration.txt").exists()
    dist.barrier()
    print(f"rank {rank} observed the synchronized reader failure", flush=True)


def model_and_inputs(profile, manifest, device):
    runner = SharedTraining(manifest, profile)
    runner.device = device
    groups = ProcessGroupCollection.use_mpu_process_groups()
    first, last = groups.pp.rank() == 0, groups.pp.rank() == groups.pp.size() - 1
    cfg = TransformerConfig(
        num_layers=profile.layers,
        hidden_size=profile.width,
        num_attention_heads=profile.heads,
        hidden_dropout=0,
        attention_dropout=0,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_model_parallel_size=profile.pipeline_parallel,
        pipeline_dtype=torch.bfloat16,
    )
    model_parallel_cuda_manual_seed(17)
    torch.manual_seed(17)
    model = runner.model_provider(
        config=cfg, pg_collection=groups, pre_process=first, post_process=last
    ).to(device)
    model = Float16Module(cfg, model).module
    public = [runner._microbatch("train", ((i, i),), 0, 0) for i in range(2)]
    assert all(
        len(batch.views) == len(runner.roles) and all(v.valid for v in batch.views)
        for batch in public
    )
    return model, public, groups


def score(model, encoded, public, *, local_only):
    readouts = {
        key.ordinal: value.readout for key, value in zip(encoded.keys, encoded.outputs, strict=True)
    }
    if local_only:
        return readouts[1].float()[:8].square().sum()
    latent = sum(row.float()[:8].square().sum() for row in readouts.values())
    prediction = model.heads["power_5m"]({public.samples[0]: readouts[0]}, public.queries).values
    return latent + 0.5 * (prediction.float() - 0.25).square().sum()


def close(actual, expected, name):
    actual, expected = actual.float(), expected.float()
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02, msg=lambda m: f"{name}: {m}")
    diff = (actual - expected).norm().item()
    scale = expected.norm().item()
    if scale >= 1e-2:
        assert diff / scale <= 0.03, (name, diff, scale)
    return (actual - expected).abs().max().item()


def run(profile, manifest, checkpoint, device, *, frozen_downstream=False):
    parallel_state.initialize_model_parallel()
    try:
        dense, batches, dp = model_and_inputs(
            replace(profile, pipeline_parallel=1), manifest, device
        )
        if dist.get_rank() == 0:
            checkpoint.mkdir()
        dist.barrier()
        dist_checkpointing.save(
            dense.sharded_state_dict(metadata={"dp_cp_group": dp.dp_cp}), str(checkpoint)
        )
        if frozen_downstream:
            dense.online.block.layers[-1].requires_grad_(False)
        captured, controls = [], []

        def remember(_layer, _args, output):
            hidden = output if isinstance(output, torch.Tensor) else output[0]
            hidden.retain_grad()
            captured.append(hidden)

        hook = dense.online.block.layers[0].register_forward_hook(remember)
        for i, batch in enumerate(batches):
            captured.clear()
            encoded = dense.encode_views(batch)
            loss = score(dense, encoded, batch, local_only=bool(i))
            loss.backward()
            controls.append(
                (
                    tuple(item.detach()[:, 0] for item in captured),
                    tuple(
                        (item.grad.detach() if item.grad is not None else torch.zeros_like(item))[
                            :, 0
                        ]
                        for item in captured
                    ),
                    loss.detach(),
                )
            )
        hook.remove()
        dense_grad = {
            key: param.grad.detach().clone()
            for key, param in dense.online.named_parameters()
            if param.grad is not None
        }
    finally:
        parallel_state.destroy_model_parallel()

    parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2)
    try:
        stage, batches, groups = model_and_inputs(profile, manifest, device)
        scope = stage.sharded_state_dict(metadata={"dp_cp_group": groups.dp_cp})
        stage.load_state_dict(dist_checkpointing.load(scope, str(checkpoint)), strict=True)
        if frozen_downstream and not stage.first:
            stage.online.block.layers[-1].requires_grad_(False)
        peer = dist.get_global_rank(groups.pp, 1 - groups.pp.rank())
        measurements = []
        failures = []
        for i, (batch, (expected_views, gradients, expected_loss)) in enumerate(
            zip(batches, controls, strict=True)
        ):
            if stage.first:
                outgoing = stage(batch)
                dist.send(outgoing.detach().contiguous(), peer, group=groups.pp)
                incoming = torch.empty_like(outgoing)
                dist.recv(incoming, peer, group=groups.pp)
                outgoing.backward(incoming)
                expected_activation = stage.transport.pack(expected_views)[0]
                expected_gradient = stage.transport.pack(gradients)[0]
                try:
                    measurements.append(
                        {
                            "activation": close(
                                outgoing, expected_activation, f"microbatch {i} packed output"
                            ),
                            "return_gradient": close(
                                incoming, expected_gradient, f"microbatch {i} packed gradient"
                            ),
                        }
                    )
                    if i:
                        parts = incoming.split(stage.transport.capacities)
                        assert parts[0].count_nonzero() == 0
                        assert parts[1].count_nonzero() > 0
                except AssertionError as exc:
                    failures.append(str(exc))
            else:
                shapes = (sum(stage.transport.capacities), 1, profile.width)
                activation = torch.empty(shapes, dtype=torch.bfloat16, device=device)
                dist.recv(activation, peer, group=groups.pp)
                activation.requires_grad_()
                stage.set_input_tensor(activation)
                encoded, _ = stage(batch)
                loss = score(stage, encoded, batch, local_only=bool(i))
                loss.backward()
                dist.send(activation.grad.contiguous(), peer, group=groups.pp)
                try:
                    measurements.append(
                        {"loss": close(loss, expected_loss, f"microbatch {i} loss")}
                    )
                except AssertionError as exc:
                    failures.append(str(exc))
        if stage.first:
            try:
                for name, param in stage.online.named_parameters():
                    close(param.grad, dense_grad[name], name)
            except AssertionError as exc:
                failures.append(str(exc))
        all_ranks = [None] * dist.get_world_size()
        dist.all_gather_object(all_ranks, {"measurements": measurements, "failures": failures})
        if dist.get_rank() == 0:
            print(json.dumps(all_ranks))
        assert not any(row["failures"] for row in all_ranks)
    finally:
        parallel_state.destroy_model_parallel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    scenario = parser.add_mutually_exclusive_group()
    scenario.add_argument("--reader-failure", action="store_true")
    scenario.add_argument("--empty-targets", action="store_true")
    scenario.add_argument("--frozen-downstream", action="store_true")
    args = parser.parse_args()
    if args.reader_failure:
        check_reader_failure(args.manifest, args.checkpoint)
        return
    if args.empty_targets:
        check_empty_targets(args.manifest, args.checkpoint)
        return
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        profile = SharedProfile(
            **read_profile(Path("examples/jepa/configs/levjepa_temporal_pp2_raw_ci.yaml"))
        )
        run(
            profile,
            args.manifest,
            args.checkpoint,
            device,
            frozen_downstream=args.frozen_downstream,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
