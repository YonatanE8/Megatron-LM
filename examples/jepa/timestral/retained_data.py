# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Causal patch statistics shared by overlapping windows of the same continuous series."""

import torch


@torch.no_grad()
def rolling_patch_statistics(series, patch):
    """Index every possible patch start, since training windows can start on any sample."""
    counts, means, squared_deviations = [], [], []
    chunk = 8192
    for start in range(0, len(series) - patch + 1, chunk):
        values = series[start : start + chunk + patch - 1].unfold(0, patch, 1).double()
        valid = values.isfinite()
        count = valid.sum(-1)
        first = valid.int().argmax(-1, keepdim=True)
        anchor = values.masked_fill(~valid, 0).gather(-1, first)
        centered = (values - anchor).masked_fill(~valid, 0)
        offset = centered.sum(-1, keepdim=True) / count.unsqueeze(-1).clamp_min(1)
        counts.append(count.int())
        means.append((anchor + offset).squeeze(-1))
        squared_deviations.append(((centered - offset).masked_fill(~valid, 0) ** 2).sum(-1))
    return torch.cat(counts), torch.cat(means), torch.cat(squared_deviations)


def retained_patch_features(series, statistics, origins, views, patch, patches):
    """Combine patch moments inside each sampled window and normalize just its retained patches."""
    starts = origins[:, None] + torch.arange(patches, device=series.device) * patch
    count, mean, squared_deviation = (table[starts] for table in statistics)
    first_observed = (count > 0).int().argmax(1, keepdim=True)
    anchor = mean.gather(1, first_observed)
    offset = mean - anchor
    cumulative_count = count.cumsum(1).clamp_min(1)
    total = (offset * count).cumsum(1)
    cumulative_mean = total / cumulative_count
    cumulative_m2 = (squared_deviation + count * offset.square()).cumsum(
        1
    ) - total * cumulative_mean
    std = (cumulative_m2.clamp_min(0) / (cumulative_count - 1).clamp_min(1)).sqrt().clamp_min(1e-6)

    retained = torch.cat([view.flatten(1) for view in views], dim=1)
    batch = torch.arange(len(origins), device=series.device)[:, None]
    indices = (
        origins[:, None, None]
        + retained[:, :, None] * patch
        + torch.arange(patch, device=series.device)
    )
    values = series[indices]
    valid = values.isfinite()
    centered = values.double() - anchor[:, None] - cumulative_mean[batch, retained][:, :, None]
    scaled = (centered / std[batch, retained][:, :, None]).asinh().float().masked_fill(~valid, 0)
    features = torch.cat((scaled, (~valid).float()), dim=2).permute(0, 1, 3, 2)
    split = views[0].size(2)
    global_view = features[:, :split].unsqueeze(1).transpose(2, 3)
    local_views = (
        features[:, split:].unflatten(1, (views[1].size(1), views[1].size(2))).transpose(2, 3)
    )
    return global_view, local_views
