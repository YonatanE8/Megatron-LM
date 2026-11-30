# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Fit an exported encoder and affine forecast head with Megatron."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from examples.timeseries.checkpoint import load_encoder
from examples.timeseries.data import digest
from examples.timeseries.pretrain_jepa import Pretraining, launch, make_encoder
from examples.timeseries.runner import RecipeData, SmokeConfig
from examples.timeseries.transport import PipelineMetadata, share_fields
from megatron.core import parallel_state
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


class FitAudit(Callback):
    """Record named parameter/buffer digests and optimizer membership at both ends of a fit."""

    def __init__(self, directory):
        self.directory = directory

    def capture(self, context, phase):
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

    def __init__(self, data, options):
        super().__init__(data)
        self.options = options
        payload = json.loads(options.labels.read_bytes())
        if payload["manifest_sha256"] != data.contract["manifest"] or payload["task"] != "forecast":
            raise ValueError("label manifest is incompatible with the selected dataset")
        self.labels = {v["window_id"]: v for v in payload["labels"]}
        if len(self.labels) != len(payload["labels"]) or set(self.labels) != {
            w.window_id for w in data.ds.windows
        }:
            raise ValueError("missing, extra or duplicate forecast label keys")
        artifact = options.encoder / "encoder.pt" if options.encoder.is_dir() else options.encoder
        self.artifact = artifact
        self.data.contract["fit"] = {
            "mode": options.encoder_mode,
            "artifact": digest(artifact),
            "labels": digest(options.labels),
            "task": "forecast",
        }

    def model_provider(
        self, pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None
    ):
        if pg_collection.pp.size() > 1:
            self.pipeline_metadata = PipelineMetadata(pg_collection.pp, ((torch.int64, 1),))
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
            partial(PipelineTemporalHead, capacity=self.data.cfg.max_tokens)
            if pg_collection.pp.size() > 1
            else TemporalHead
        )
        return factory(
            config,
            encoder,
            mode=self.options.encoder_mode,
            granularity="forecast",
            outputs=1,
            horizon_width=2 * len(self.data.periods) + 1,
            pg_collection=pg_collection,
        )

    def forward_step(self, iterator, model):
        i = next(iterator)
        data = self.data
        index = 0 if i is None else i % len(data.ds)
        w = data.ds.windows[index]
        geom, channel, _ = coordinates(
            np.array([[5 * 60_000_000, 0, 0]], dtype="<i8"), data.ds.channels, data.periods
        )
        device = torch.device("cuda", torch.cuda.current_device())
        cp = parallel_state.get_context_parallel_group()
        prefix = None
        if self.pipeline_metadata and parallel_state.get_pipeline_model_parallel_rank() == 1:
            (length,) = self.pipeline_metadata.receive(i)
            nctx = int(length.item())
        else:
            fields = None
            if cp.rank() == 0:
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
                fields = (x.slots, x.geometry, x.channel, x.modality)
            prefix = EncodedViewInput(*share_fields(fields, self._features, cp, device))
            nctx = len(prefix.channel)
            if self.pipeline_metadata:
                self.pipeline_metadata.send(i, ([nctx],))
        opts = {"prefix_length": nctx} if self.pipeline_metadata else {}
        pred = model(
            prefix,
            torch.as_tensor(channel, device=device),
            torch.as_tensor(geom, device=device),
            **opts,
        )

        def loss(output):
            label = self.labels[w.window_id]
            if (label["origin_us"], label["target_id"], label["horizon_us"]) != (
                w.origin_us,
                0,
                5 * 60_000_000,
            ):
                raise ValueError(f"incorrect forecast label join for {w.window_id}")
            valid = torch.tensor(
                [
                    parallel_state.get_context_parallel_rank() == 0
                    and i is not None
                    and nctx > 0
                    and label["label_valid"]
                ],
                dtype=torch.bool,
                device=device,
            )
            y = torch.tensor([label["value"]], device=device)
            total, count, reports = supervised_loss_sum(output, y, valid, "forecast")
            if model.training:
                reports["_samples_seen"] = torch.tensor(int(i is not None), device=device)
            return total, count, reports

        return pred, loss


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--encoder-mode", choices=["frozen", "full"], required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--task", choices=["forecast"], required=True)
    opts, rest = parser.parse_known_args()
    data = RecipeData(opts.data_manifest, SmokeConfig.read(opts.run_config), supervised=True)
    launch(
        Fitting(data, opts),
        data,
        opts,
        rest,
        callbacks=[FitAudit(opts.audit_dir)] if opts.audit_dir else [],
    )


if __name__ == "__main__":
    main()
