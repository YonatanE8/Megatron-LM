# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Same-span views of an admissible temporal prefix."""

import math
from dataclasses import dataclass

import numpy as np

from megatron.core.models.jepa.multiview import PublicView, PublicViews, QueryKey, ViewKey, ViewRole
from megatron.core.models.timeseries.encoder import EncodedViewInput, PrefixInput
from megatron.temporal_data.features import PatchFeatures, history_gap_features, materialize
from megatron.temporal_data.patches import PatchIndex
from megatron.temporal_data.schema import TemporalBatch
from megatron.temporal_data.views import asof_prefix, prefix_visibility, select_prefix_tokens


@dataclass(frozen=True)
class PreparedTemporalPrefix:
    """Deterministic public features before per-draw view and gap selection."""

    batch: TemporalBatch
    schedule_stop: int | None
    index: PatchIndex
    identities: tuple
    features: PatchFeatures
    ticks: np.ndarray
    observation_times: tuple

    def history_gaps(self, rows):
        """Use the preceding retained patch for each channel."""
        gaps = np.zeros((len(rows), 2), dtype="<f4")
        last_by_channel = {}
        for i, row in enumerate(rows):
            channel, first, last_observed = self.observation_times[row]
            previous = last_by_channel.get(channel)
            if previous is None:
                gaps[i, 1] = 1
            else:
                gaps[i, 0] = np.log1p((first - previous) / 1e6)
            if last_observed is not None:
                last_by_channel[channel] = last_observed
        return gaps


def prepare_prefix(batch, channels, normalizer, patches, periods_us, *, schedule_stop=None):
    """Index public observations once so later draws only choose and copy admitted rows."""
    index = asof_prefix(batch, channels, patches, schedule_stop=schedule_stop)
    events = batch.events
    observation_times = []
    for key, source_rows in zip(index.keys, index.rows, strict=True):
        selected = source_rows[source_rows >= 0]
        observed = selected[events.observed[selected]]
        observation_times.append(
            (
                int(key[1]),
                int(events.event_time_us[selected[0]]),
                int(events.event_time_us[observed[-1]]) if observed.size else None,
            )
        )
    return PreparedTemporalPrefix(
        batch,
        schedule_stop,
        index,
        tuple(tuple(map(int, row)) for row in index.keys),
        materialize(batch, index, channels, normalizer, patches, periods_us, history_gaps=False),
        prefix_visibility(index, events, channels),
        tuple(observation_times),
    )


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
    prepared_prefix=None,
):
    """Materialize independent same-span views and public queries before opening labels."""
    fractions = tuple(global_keep) + tuple(local_keep)
    if not global_keep or any(not 0 < value <= 1 for value in fractions):
        raise ValueError("temporal views require global roles and keep fractions in (0,1]")
    if not all(0 <= probability < 1 for probability in (family_dropout, channel_dropout)):
        raise ValueError("dropout probabilities must be in [0,1)")
    if prepared_prefix is None:
        prefix = asof_prefix(batch, channels, patches, schedule_stop=schedule_stop)
        ids = tuple(tuple(map(int, row)) for row in prefix.keys)
    else:
        if prepared_prefix.batch is not batch or prepared_prefix.schedule_stop != schedule_stop:
            raise ValueError("prepared prefix must match the current batch and schedule cutoff")
        prefix, ids = prepared_prefix.index, prepared_prefix.identities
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

    if prepared_prefix is not None:
        shared, union_ticks = prepared_prefix.features, prepared_prefix.ticks
        positions = range(len(ids))
    elif reuse_features:
        selected = sorted({row for _, _, rows in plans for row in rows})
        union = select_prefix_tokens(prefix, selected)
        shared = materialize(
            batch, union, channels, normalizer, patches, periods_us, history_gaps=False
        )
        union_ticks = prefix_visibility(union, batch.events, channels)
        positions = {row: i for i, row in enumerate(selected)}

    views = []
    for key, retained, rows in plans:
        if reuse_features or prepared_prefix is not None:
            take = np.asarray([positions[row] for row in rows], dtype=np.int64)
            geometry = shared.geometry[take]
            if not causal:
                gap_start = 2 * len(periods_us) + 1
                gaps = (
                    prepared_prefix.history_gaps(rows)
                    if prepared_prefix is not None
                    else history_gap_features(batch.events, select_prefix_tokens(prefix, rows))
                )
                geometry[:, gap_start : gap_start + 2] = gaps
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
