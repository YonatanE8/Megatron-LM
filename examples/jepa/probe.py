# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dense downstream classification and forecasting from a strict JEPA encoder."""

import json
import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from examples.jepa.fit import WeatherFit
from examples.jepa.image_views import ImageCrop, transform
from examples.jepa.media import ClipDataset, ImageDataset
from examples.jepa.step import STEP_SUPPORT
from examples.jepa.targets import (
    ScalarTarget,
    next_video_query,
    raw_frame_supervision,
    scalar_supervision,
)
from examples.jepa.temporal_views import temporal_views
from examples.jepa.video_views import MEAN, STD
from examples.timeseries.data import TemporalDataset, digest
from megatron.core.models.jepa.multiview import PublicView, SampleKey, ViewKey, ViewRole
from megatron.core.models.jepa.objectives import LocalSumAndCount
from megatron.core.models.jepa.terms import MaskedRegression
from megatron.core.transformer.module import MegatronModule
from megatron.temporal_data.patches import PatchPolicy

MINUTE = 60_000_000


class SharedProbe(MegatronModule):
    """Linear image/forecast head or an attentive video classification probe."""

    def __init__(self, config, encoder, descriptor, *, task, outputs, mode, groups):
        super().__init__(config)
        self.encoder, self.task = encoder, task
        self.pg_collection = groups
        self.frozen = mode == "frozen"
        width = descriptor["width"]
        if self.frozen:
            self.encoder.requires_grad_(False).eval()
        if task == "video_classification":
            self.query = nn.Parameter(torch.empty(1, 1, width))
            nn.init.trunc_normal_(self.query, std=0.02)
            self.attentive = nn.MultiheadAttention(width, descriptor["heads"], batch_first=True)
        self.head = nn.Linear(width * (2 if task == "image_classification" else 1), outputs)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def set_input_tensor(self, input_tensor):
        """Dense fit consumes its own public batch."""

    def forward(self, public):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            if self.task == "image_classification":
                _, features = self.encoder.encode_images(torch.stack(public), probe=True)
            else:
                features = tuple(self.encoder(view) for view in public)
        if self.task == "video_classification":
            encoded = []
            for feature in features:
                sequence = feature.tokens.unsqueeze(0)
                pooled, _ = self.attentive(self.query, sequence, sequence, need_weights=False)
                encoded.append(pooled[0, 0])
            features = torch.stack(encoded)
        elif self.task != "image_classification":
            features = torch.stack([feature.readout for feature in features])
        return self.head(features)


class ProbeData:
    """Public schedules and separately derived labels for frozen/full fitting."""

    def __init__(self, manifest, split, descriptor, *, task, frames=16, labels=None):
        self.task, self.descriptor, self.split = task, descriptor, split
        self.backbone = descriptor["backbone"]
        self.size = self.backbone["image_size"]
        self.patch = self.backbone["patch_size"]
        self.labels = labels
        if task == "image_classification":
            self.dataset = ImageDataset(manifest, split)
            self.outputs = len(self.dataset.document["classes"])
        elif task in ("video_classification", "pixel_forecast"):
            self.dataset = ClipDataset(manifest, split, frames=frames, start_step=frames)
            path = self.dataset.manifest.parent / "labels.json"
            if task == "video_classification" and self.labels is None and path.is_file():
                labels = json.loads(path.read_text())
                if labels.get("source_manifest_sha256") != digest(self.dataset.manifest):
                    raise ValueError("clip labels differ from the prepared input manifest")
                self.labels = labels
            self.outputs = (
                768 if task == "pixel_forecast" else (2 if labels is None else labels["classes"])
            )
            if (
                task == "video_classification"
                and labels is None
                and any(
                    episode["source_sha256"]
                    != "b2ded9ae5a20fa36ca8cec49ef923bffb5e1a51d9e8c1f8336273d2fa9d35ff0"
                    for episode in self.dataset.episodes.values()
                )
            ):
                raise ValueError(
                    "video classification requires a supplied label manifest or the public trailer"
                )
        else:
            self.dataset = TemporalDataset(manifest, lazy_records=True)
            self.indices = [i for i, w in enumerate(self.dataset.windows) if w.split == split]
            self.outputs = 1
            features = self.backbone["features"]
            if (
                features["registry"] != self.dataset.registry
                or features["normalizer"] != self.dataset.normalizer
            ):
                raise ValueError(
                    "temporal probe requires the exported channel registry and normalization"
                )
            self.patches = PatchPolicy({c: 4 * MINUTE for c in self.dataset.channels}, 4, 256)
        self.classification = task in ("image_classification", "video_classification")

    def __len__(self):
        return len(self.indices) if self.task == "scalar_forecast" else len(self.dataset)

    def item(self, index, device):
        if self.task == "image_classification":
            name, pixels, label = self.dataset[index]
            height, width = pixels.shape[:2]
            side = min(height, width)
            left, top = (width - side) // 2, (height - side) // 2
            image = transform(pixels, ImageCrop(left, top, left + side, top + side), self.size)
            return image.to(device), int(label or 0), label is not None, None
        if self.task in ("video_classification", "pixel_forecast"):
            (episode, origin), pixels, _ = self.dataset[index]
            frames = len(pixels)
            sample = SampleKey(
                "video",
                self.dataset.version,
                self.split,
                episode,
                episode,
                str(origin),
                origin,
                origin + frames,
                origin + frames - 1,
            )
            tensor = (
                torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
                / 255
            )
            tensor = F.interpolate(
                tensor,
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            normalized = (
                tensor - tensor.new_tensor(MEAN)[None, :, None, None]
            ) / tensor.new_tensor(STD)[None, :, None, None]
            keep = tuple((i,) for i in range(frames * (self.size // self.patch) ** 2))
            view = PublicView(ViewKey(sample, 0, ViewRole.GLOBAL, "probe"), keep, normalized)
            if self.task == "video_classification":
                if self.labels is None:
                    label = int(pixels.sum(dtype=np.uint64) >= 128 * pixels.size)
                    return view, label, True, None
                label = self.labels["labels"].get(f"{episode}/{origin}")
                return view, int(label or 0), label is not None, None
            query = next_video_query(sample, start=origin, frames=frames, stride=1)
            target = raw_frame_supervision(query, self.dataset, episode)
            native = torch.from_numpy(pixels[-1]).permute(2, 0, 1)[None].float() / 255
            baseline = F.interpolate(native, size=(16, 16), mode="area").reshape(-1)
            return view, target.values.reshape(-1), bool(target.valid.item()), baseline

        source = self.indices[index]
        batch = self.dataset[source]
        sample = SampleKey.from_temporal_window(batch.window, "probe")
        data = self.dataset
        causal = self.descriptor["profile"] != "lejepa_temporal"
        public = temporal_views(
            batch,
            sample,
            data.channels,
            data.normalizer,
            self.patches,
            [MINUTE, 4 * MINUTE, 16 * MINUTE, 64 * MINUTE],
            seed=17,
            epoch=0,
            global_keep=(1,),
            local_keep=(),
            causal=causal,
            future=((5 * MINUTE, 0),),
            device=device,
        )
        cutoff = data.splits["intervals"][self.split][1]
        query = public.queries[0]
        observed = data.read_window(
            source, evidence_end_us=min(cutoff, sample.origin + query.horizon + 1)
        )
        stats = data.normalizer["0"]
        target = scalar_supervision(
            query,
            observed.events,
            ScalarTarget(0, 0, data.channels[0].unit, stats["mean"], stats["scale"]),
            split_end=cutoff,
        )
        history = batch.events
        take = (
            (history.channel_id == 0)
            & history.observed
            & history.available_time_known
            & (history.available_time_us <= sample.origin)
        )
        past = history.value[take]
        baseline = torch.tensor(
            [(float(past[-1]) - stats["mean"]) / stats["scale"] if len(past) else 0.0]
        )
        view = public.views[0]
        return view, target.values.flatten(), bool(target.valid.item()) and view.valid, baseline


class SharedFit(WeatherFit):
    """Reuse the ordinary trainer and accepted-step schedule with shared probe data."""

    def __init__(
        self,
        manifest,
        encoder,
        descriptor,
        *,
        task,
        mode,
        batch,
        epochs,
        seed,
        prefix_limit=None,
        frames=16,
        labels=None,
    ):
        self.source, self.validation = (
            ProbeData(manifest, split, descriptor, task=task, frames=frames, labels=labels)
            for split in ("train", "validation")
        )
        self.encoder_path, self.descriptor, self.task, self.mode = encoder, descriptor, task, mode
        self.outputs = self.source.outputs
        self.batch, self.seed = batch, seed
        self.origins = tuple(range(len(self.source)))[:prefix_limit]
        self.steps_per_epoch = math.ceil(len(self.origins) / batch)
        if not self.steps_per_epoch:
            raise ValueError("probe profile has no scheduled training inputs")
        self.attempts = epochs * self.steps_per_epoch
        self.regression = MaskedRegression("raw_mse")

    def model_provider(self, *, config, pg_collection, **_):
        from examples.jepa.checkpoint import load_encoder

        encoder, _ = load_encoder(self.encoder_path, groups=pg_collection)
        return SharedProbe(
            config,
            encoder,
            self.descriptor,
            task=self.task,
            outputs=self.outputs,
            mode=self.mode,
            groups=pg_collection,
        )

    def _batch(self, dataset, indices):
        indices = tuple(indices)
        rows = [dataset.item(i, self.device) for i in indices or (0,)]
        views, labels, valid, _ = zip(*rows, strict=True)
        if dataset.classification:
            labels = torch.tensor(labels, dtype=torch.int64, device=self.device)
            mask = torch.tensor(
                valid if indices else (False,), dtype=torch.bool, device=self.device
            )
        else:
            labels = torch.stack(labels).to(self.device)
            mask = torch.tensor(
                valid if indices else (False,), dtype=torch.bool, device=self.device
            )
            mask = mask[:, None].expand_as(labels)
        return views, labels, mask

    def numerator(self, predicted, target, mask):
        if self.source.classification:
            return LocalSumAndCount(
                F.cross_entropy(predicted[mask], target[mask], reduction="sum"), mask.sum()
            )
        return self.regression.additive(predicted, target, mask)

    def forward_step(self, iterator, model):
        arrays, n, totals = next(iterator)
        public, target, mask = arrays
        predictions = model(public)

        def loss(output):
            result = self.numerator(output, target, mask)
            value = result.total * totals[0] / totals[1].clamp_min(1)
            count = torch.tensor(n, dtype=torch.int64, device=output.device)
            support = (totals[1] > 0).long() * (self.group.rank() == 0)
            return (
                value,
                count,
                {
                    "probe": torch.stack((result.total.detach().double(), result.count)),
                    STEP_SUPPORT: (value.detach().double().new_zeros(()), support),
                    "_samples_seen": count,
                },
            )

        return predictions, loss

    @torch.no_grad()
    def run_eval(self, *, prefix, iteration, **_):
        was_training = self.model.training
        self.model.eval()
        try:
            report = score_probe(self.model, self.validation, device=self.device, group=self.group)
        finally:
            self.model.train(was_training)
        self.state.consumed_valid_samples += len(self.validation)
        if self.group.rank() == 0:
            if report["support"]:
                criterion = -report["top1"] if self.validation.classification else report["mse"]
                self.record_validation(iteration, criterion, report)
            print(json.dumps({"prefix": prefix, "iteration": iteration, **report}), flush=True)


@torch.no_grad()
def score_probe(model, dataset, *, device, group=None):
    """Score all labeled examples or native elements and preserve class support."""
    rank, lanes = (
        (dist.get_rank(group), dist.get_world_size(group)) if group is not None else (0, 1)
    )
    counts = torch.zeros(
        dataset.outputs if dataset.classification else 1, device=device, dtype=torch.int64
    )
    metrics = torch.zeros(4, device=device, dtype=torch.float64)
    for i in range(rank, len(dataset), lanes):
        view, target, valid, baseline = dataset.item(i, device)
        if not valid:
            continue
        prediction = model((view,))[0]
        if dataset.classification:
            counts[target] += 1
            metrics[0] += prediction.argmax().eq(target)
        else:
            target, baseline = target.to(device), baseline.to(device)
            scale = (
                1.0
                if dataset.task == "pixel_forecast"
                else dataset.dataset.normalizer["0"]["scale"]
            )
            error, pers = (prediction - target).double() * scale, (
                baseline - target
            ).double() * scale
            counts[0] += target.numel()
            metrics += torch.stack(
                (error.abs().sum(), error.square().sum(), pers.abs().sum(), pers.square().sum())
            )
    if group is not None:
        dist.all_reduce(counts, group=group)
        dist.all_reduce(metrics, group=group)
    support = int(counts.sum())
    if not support:
        return {"support": 0}
    if dataset.classification:
        return {
            "support": support,
            "class_counts": counts.tolist(),
            "top1": float(metrics[0]) / support,
        }
    absolute, squared, pers_abs, pers_sq = metrics.tolist()
    return {
        "support": support,
        "mae": absolute / support,
        "mse": squared / support,
        "rmse": math.sqrt(squared / support),
        "persistence_mae": pers_abs / support,
        "persistence_mse": pers_sq / support,
    }
