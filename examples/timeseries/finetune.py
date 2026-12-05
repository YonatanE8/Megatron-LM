# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Fit an exported encoder and affine forecast head with Megatron."""

import argparse
import hashlib
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch

from examples.timeseries.checkpoint import load_encoder
from examples.timeseries.data import digest
from examples.timeseries.pretrain_jepa import Pretraining, launch, make_encoder
from examples.timeseries.runner import RecipeData, SmokeConfig, hash_arrays
from examples.timeseries.tasks import LabelTable, SupervisedTask
from examples.timeseries.transport import PipelineMetadata, next_windows, share_fields
from megatron.core import parallel_state
from megatron.core.models.jepa.context import ContextLayout
from megatron.core.models.timeseries.encoder import EncodedViewInput
from megatron.core.models.timeseries.heads import (
    PipelineTemporalHead,
    TemporalHead,
    supervised_loss_sum,
)
from megatron.core.utils import unwrap_model
from megatron.temporal_data.features import coordinates, materialize
from megatron.temporal_data.patches import index_patches
from megatron.temporal_data.schema import TemporalBatch
from megatron.training.callbacks import Callback
from megatron.training.global_vars import get_train_state


class FitAudit(Callback):
    """Record named parameter/buffer digests and optimizer membership at both ends of a fit."""

    def __init__(self, directory):
        self.directory = directory

    def capture(self, context, phase):
        """Record trainable state for the frozen or full fitting audit."""
        (model,) = unwrap_model(context.model)
        grouped = {id(p) for group in context.optimizer.param_groups for p in group["params"]}
        direct = {n for n, p in model.named_parameters() if id(p) in grouped}
        digests = {}
        for name, tensor in (*model.named_parameters(), *model.named_buffers()):
            raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
            digests[name] = hashlib.sha256(raw).hexdigest()
        optimizer = context.optimizer.state_dict()
        states = optimizer if isinstance(optimizer, list) else [optimizer]
        record = {
            "step": context.train_state.iteration,
            "phase": phase,
            "encoder_training": model.encoder.training,
            "direct_optimizer_members": sorted(direct),
            "digests": digests,
            "encoder_gradient_bytes": sum(
                g.numel() * g.element_size()
                for p in model.encoder.parameters()
                if (g := getattr(p, "main_grad", None)) is not None
            ),
            "optimizer_moment_bytes": sum(
                value.numel() * value.element_size()
                for part in states
                for state in part.get("optimizer", part).get("state", {}).values()
                if isinstance(state, dict)
                for key, value in state.items()
                if key in ("exp_avg", "exp_avg_sq") and isinstance(value, torch.Tensor)
            ),
        }
        with (self.directory / f"fit-rank-{torch.distributed.get_rank()}.jsonl").open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def on_train_start(self, context):
        self.capture(context, "start")

    def on_train_end(self, context):
        self.capture(context, "end")


class Fitting(Pretraining):
    """Forecast every scheduled coordinate from the prefix, then join independent labels."""

    metric = "supervised"
    uses_masked_predictor = False
    supports_tensor_parallel = False

    def __init__(self, data, options):
        super().__init__(data)
        self.options = options
        payload = json.loads(options.labels.read_bytes())
        legacy = options.task_spec is None
        self.task = (
            SupervisedTask(1, "forecast", "mae", 1, data.ds.channels[0].unit, (0,), (300_000_000,))
            if legacy
            else SupervisedTask(**json.loads(options.task_spec.read_bytes()))
        )
        self.labels = LabelTable(
            self.task, payload, data.ds, data.contract["manifest"], legacy=legacy
        )
        self.transport_length = data.cfg.max_tokens
        self.tie_pipeline_channels = (
            self.task.granularity == "forecast" and options.encoder_mode == "full"
        )
        artifact = options.encoder / "encoder.pt" if options.encoder.is_dir() else options.encoder
        self.artifact = artifact
        self.data.contract["fit"] = {
            "mode": options.encoder_mode,
            "artifact": digest(artifact),
            "labels": digest(options.labels),
            "task": "forecast" if legacy else asdict(self.task),
        }

    def model_provider(
        self, pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None
    ):
        if pg_collection.pp.size() > 1:
            self.pipeline_metadata = PipelineMetadata(pg_collection.pp, ((torch.int64, 2),))
        encoder = make_encoder(
            self.data, config, pg_collection, pre_process=pre_process, post_process=post_process
        )
        load_encoder(
            self.artifact,
            encoder,
            feature_contract={
                k: self.data.contract[k] for k in ("registry", "normalizer", "geometry")
            },
        )
        factory = (
            partial(
                PipelineTemporalHead,
                capacity=self.transport_length,
                num_channels=len(self.data.ds.channels),
            )
            if pg_collection.pp.size() > 1
            else TemporalHead
        )
        # Pipeline stages allocate different encoder layers before the new head.
        # Initialize the affine head from the task seed on every topology.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.data.cfg.seed)
            return factory(
                config,
                encoder,
                mode=self.options.encoder_mode,
                granularity=self.task.granularity,
                outputs=self.task.outputs,
                horizon_width=2 * len(self.data.periods) + 1,
                pg_collection=pg_collection,
            )

    def read_input(self, i):
        data = self.data
        index = 0 if i is None else i % len(data.ds)
        w = data.ds.windows[index]
        batch = data.ds[index]
        if i is None:
            batch = TemporalBatch(w, batch.events.select(slice(0, 0)))
        e = batch.events
        keep = (
            e.available_time_known
            & (e.available_time_us <= w.origin_us)
            & (e.event_time_us <= w.origin_us)
        )
        idx = index_patches(e, w, data.patches, include=keep)
        x = materialize(
            batch, idx, data.ds.channels, data.ds.normalizer, data.patches, data.periods
        )
        return (x.slots, x.geometry, x.channel, x.modality, idx.keys)

    def forward_step(self, iterator, model):
        data = self.data
        device = torch.device("cuda", torch.cuda.current_device())
        cp = parallel_state.get_context_parallel_group()
        (i,) = next_windows(iterator, 1, cp, device)
        index = 0 if i is None else i % len(data.ds)
        w = data.ds.windows[index]
        prefix = None
        if self.pipeline_metadata and parallel_state.get_pipeline_model_parallel_rank() == 1:
            (wire_keys,) = self.pipeline_metadata.receive(i)
            keys = wire_keys.numpy()
        else:
            fields = None
            if cp.rank() == 0:
                try:
                    fields = self.get_input(i)
                except Exception as exc:
                    fields = exc
            *features, wire_keys = share_fields(
                fields, self._features + ((torch.int64, 2),), cp, device
            )
            prefix = EncodedViewInput(*features)
            keys = wire_keys.cpu().numpy()
            if self.pipeline_metadata:
                self.pipeline_metadata.send(i, (keys,))
        nctx = len(keys)
        grid, rows = self.task.grid(keys)
        row_tensor = None if rows is None else torch.as_tensor(rows, device=device)
        channel = geom = None
        if self.task.granularity == "forecast":
            scheduled = np.array([(h, c, 0) for h, c in grid], dtype="<i8")
            geom, channel, _ = coordinates(scheduled, data.ds.channels, data.periods)
            channel = torch.as_tensor(channel, device=device)
            geom = torch.as_tensor(geom, device=device)
        opts = {"prefix_length": nctx} if self.pipeline_metadata else {}
        pred = model(prefix, channel, geom, token_rows=row_tensor, **opts)

        def loss(output):
            owned = grid
            eligible = i is not None and nctx > 0
            if cp.size() > 1:
                if row_tensor is not None:
                    positions, _ = ContextLayout(nctx, cp, device).owned_token_rows(row_tensor)
                    owned = [grid[pos] for pos in positions.tolist()]
                else:
                    eligible = eligible and cp.rank() == 0
            values, valid = self.labels.join(w.window_id, owned)
            total, count, reports = supervised_loss_sum(
                output,
                torch.as_tensor(values, device=device),
                torch.as_tensor(valid & eligible, device=device),
                self.task.loss,
            )
            if self.audit_dir and not model.training:
                # Preserve the actual comparison inputs at each owned query without storing values.
                prediction = output.detach().float().contiguous().cpu().numpy()
                trace = {
                    "iteration": get_train_state().iteration,
                    "split": w.split if i is not None else None,
                    "window": w.window_id if i is not None else None,
                    "queries": len(owned),
                    "eligible": int(count),
                    "prediction_sha256": hash_arrays([prediction]),
                    "label_sha256": hash_arrays([values, valid & eligible]),
                }
                rank = torch.distributed.get_rank()
                with (self.audit_dir / f"fit-eval-rank-{rank}.jsonl").open("a") as stream:
                    stream.write(json.dumps(trace, sort_keys=True) + "\n")
            if model.training:
                reports["_samples_seen"] = torch.tensor(int(i is not None), device=device)
            return total, count, reports

        return pred, loss


def main():
    """Fit a supervised head from a portable temporal encoder."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--encoder-mode", choices=["frozen", "full"], required=True)
    parser.add_argument("--audit-dir", type=Path)
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--task", choices=["forecast"])
    tasks.add_argument("--task-spec", type=Path)
    opts, rest = parser.parse_known_args()
    data = RecipeData(
        opts.data_manifest,
        SmokeConfig.read(opts.run_config),
        supervised=True,
        distributed_launch=True,
    )
    launch(
        Fitting(data, opts),
        data,
        opts,
        rest,
        callbacks=[FitAudit(opts.audit_dir)] if opts.audit_dir else [],
    )


if __name__ == "__main__":
    main()
