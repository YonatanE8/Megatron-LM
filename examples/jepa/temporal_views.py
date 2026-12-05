# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Same-span views of an admissible temporal prefix."""

import math

import numpy as np

from megatron.core.models.jepa.multiview import PublicView, PublicViews, QueryKey, ViewKey, ViewRole
from megatron.core.models.timeseries.encoder import EncodedViewInput, PrefixInput
from megatron.temporal_data.features import PatchFeatures, history_gap_features, materialize
from megatron.temporal_data.views import asof_prefix, prefix_visibility, select_prefix_tokens


def temporal_views(
    batch,
    sample,
    channels,
    normalizer,
    patches,
    periods_us,
    *,
    seed,
    epoch,
    global_keep,
    local_keep,
    causal,
    future=(),
    schedule_stop=None,
    family_dropout=0,
    channel_dropout=0,
    device="cpu",
    reuse_features=False,
):
    """Materialize independent same-span views and public queries before opening labels."""
    fractions = tuple(global_keep) + tuple(local_keep)
    if not global_keep or any(not 0 < value <= 1 for value in fractions):
        raise ValueError("temporal views require global roles and keep fractions in (0,1]")
    if not all(0 <= probability < 1 for probability in (family_dropout, channel_dropout)):
        raise ValueError("dropout probabilities must be in [0,1)")
    prefix = asof_prefix(batch, channels, patches, schedule_stop=schedule_stop)
    ids = tuple(tuple(map(int, row)) for row in prefix.keys)
    row_for = {key: row for row, key in enumerate(ids)}
    plans = []
    for i, fraction in enumerate(fractions):
        global_view = i < len(global_keep)
        role = ViewRole.GLOBAL if global_view else ViewRole.LOCAL
        key = ViewKey(sample, i, role, "causal_prefix" if causal else "bidirectional_prefix")
        candidates = ids
        if not global_view and (family_dropout or channel_dropout):
            families = sorted({channels[row[1]].family for row in ids})
            rng = np.random.default_rng(key.seed(seed, epoch, "temporal_family_dropout"))
            drop_families = {family for family in families if rng.random() < family_dropout}
            rng = np.random.default_rng(key.seed(seed, epoch, "temporal_channel_dropout"))
            drop_channels = {cid for cid in sorted(channels) if rng.random() < channel_dropout}
            candidates = tuple(
                row
                for row in ids
                if row[1] not in drop_channels and channels[row[1]].family not in drop_families
            )
        retained = key.retain(
            candidates, math.ceil(fraction * len(candidates)), run_seed=seed, epoch=epoch
        )
        rows = [row_for[token] for token in retained]
        plans.append((key, retained, rows))

    if reuse_features:
        selected = sorted({row for _, _, rows in plans for row in rows})
        union = select_prefix_tokens(prefix, selected)
        shared = materialize(
            batch, union, channels, normalizer, patches, periods_us, history_gaps=False
        )
        union_ticks = prefix_visibility(union, batch.events, channels)
        positions = {row: i for i, row in enumerate(selected)}

    views = []
    for key, retained, rows in plans:
        if reuse_features:
            take = np.asarray([positions[row] for row in rows], dtype=np.int64)
            geometry = shared.geometry[take]
            if not causal:
                gap_start = 2 * len(periods_us) + 1
                index = select_prefix_tokens(prefix, rows)
                geometry[:, gap_start : gap_start + 2] = history_gap_features(batch.events, index)
            features = PatchFeatures(
                shared.slots[take], geometry, shared.channel[take], shared.modality[take]
            )
            ticks = tuple(map(int, union_ticks[take]))
        else:
            index = select_prefix_tokens(prefix, rows)
            features = materialize(
                batch, index, channels, normalizer, patches, periods_us, history_gaps=not causal
            )
            ticks = tuple(map(int, prefix_visibility(index, batch.events, channels)))
        payload = PrefixInput(EncodedViewInput.from_numpy(features, device), ticks, sample.origin)
        views.append(
            PublicView(
                key,
                retained,
                payload,
                visibility=ticks,
                coordinates=retained,
                readout_position=len(retained) if causal else None,
            )
        )
    queries = tuple(QueryKey(sample, horizon, (channel,)) for horizon, channel in future)
    return PublicViews((sample,), tuple(views), queries)
