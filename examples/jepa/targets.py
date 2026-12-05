# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Loss-only targets joined to public scalar and video forecast coordinates."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from megatron.core.models.jepa.multiview import QueryKey, Supervision


@dataclass(frozen=True)
class ScalarTarget:
    """Declared matching tolerance, native unit and training-only scale."""

    channel: int
    tolerance: int
    unit: str
    mean: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        if type(self.tolerance) is not int or self.tolerance < 0:
            raise ValueError("scalar target tolerance must be a nonnegative integer")
        if not np.isfinite(self.mean) or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scalar target requires finite training normalization")


def scalar_supervision(query, evidence, spec, *, split_end, quality=None):
    """Choose nearest observed row after origin with known issuance before split end.

    Among equal timestamps prefer the most recently issued revision, then
    stable source sequence. Source identity is fixed by the declared channel.
    """
    origin = query.sample.origin
    expected = origin + query.horizon
    if query.coordinate != (spec.channel,):
        raise ValueError("query channel differs from its scalar target declaration")
    eligible = (
        (evidence.channel_id == spec.channel)
        & (evidence.event_time_us > origin)
        & (evidence.event_time_us < split_end)
        & evidence.available_time_known
        & (evidence.available_time_us < split_end)
        & evidence.observed
    )
    if quality is not None:
        if quality.dtype != np.bool_ or quality.shape != eligible.shape:
            raise ValueError("quality eligibility must match the evidence rows")
        eligible &= quality
    rows = np.flatnonzero(eligible)
    selected = None
    if expected < split_end:
        selected = min(
            (
                int(i)
                for i in rows
                if abs(int(evidence.event_time_us[i]) - expected) <= spec.tolerance
            ),
            key=lambda i: (
                abs(int(evidence.event_time_us[i]) - expected),
                int(evidence.event_time_us[i]),
                -int(evidence.available_time_us[i]),
                int(evidence.source_seq[i]),
            ),
            default=None,
        )
    value = (
        (float(evidence.value[selected]) - spec.mean) / spec.scale if selected is not None else 0.0
    )
    result = torch.tensor([[value]], dtype=torch.float32)
    if not torch.isfinite(result).all():
        raise ValueError("observed scalar target is outside the finite output range")
    return Supervision(
        (query,), result, torch.tensor([selected is not None]), spec.unit, transform_version=1
    )


def next_video_query(sample, *, start, frames, stride):
    """Schedule the source ordinal immediately after the last input frame."""
    if any(type(v) is not int or v < 1 for v in (frames, stride)) or type(start) is not int:
        raise ValueError("invalid prefix frame schedule")
    last = start + (frames - 1) * stride
    if sample.origin != last:
        raise ValueError("video forecast origin must name the last input frame")
    return QueryKey(sample, 1, (last + 1,))


def raw_frame_supervision(query, dataset, episode, *, size=16):
    """Read and downsample one in-split uncropped source frame for RGB supervision."""
    ordinal = query.coordinate[0]
    start, stop = dataset.episodes[episode]["splits"][dataset.split]
    if not start <= ordinal < stop:
        values = torch.zeros(1, 3, size, size)
        valid = torch.tensor([False])
    else:
        rgb, _ = dataset.read(episode, ordinal, frames=1)
        pixels = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
        values = F.interpolate(pixels, size=(size, size), mode="area")
        valid = torch.tensor([True])
    return Supervision((query,), values, valid, "RGB/255", transform_version=1)


def latent_interval(query, *, duration, split_end):
    """Materialize a target-only half-open interval, with no cross-split extension."""
    if type(duration) is not int or duration < 1:
        raise ValueError("latent target duration must be a positive integer")
    start = query.sample.origin + query.horizon
    return (start, start + duration) if start + duration <= split_end else None
