# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check raw and detached latent forecast gradients on prepared public fixtures."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from examples.jepa.config import read_profile
from examples.jepa.shared_training import MINUTE, SharedProfile, SharedTraining
from megatron.core import parallel_state
from megatron.core.models.jepa.multiview import PublicViews
from megatron.core.models.jepa.objectives import TargetSource
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig


def raw_oracle(runner, query):
    sample = query.sample
    if runner.profile.modality == "video":
        frames, _ = runner.sources["train"].read(sample.entity, query.coordinate[0], frames=1)
        return F.adaptive_avg_pool2d(torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255, 16)
    dataset = runner.temporal
    (target_channel,) = query.coordinate
    tick = sample.origin + 5 * MINUTE
    index = runner.window_indices["train"][sample.window]
    rows = dataset.read_window(index, evidence_end_us=max(sample.stop, tick + 1)).events
    end = dataset.splits["intervals"]["train"][1]
    candidates = [
        i
        for i, (time, channel, known, observed, issued) in enumerate(
            zip(
                rows.event_time_us,
                rows.channel_id,
                rows.available_time_known,
                rows.observed,
                rows.available_time_us,
                strict=True,
            )
        )
        if time == tick and channel == target_channel and known and observed and issued < end
    ]
    latest = max(candidates, key=lambda i: (rows.available_time_us[i], -rows.source_seq[i]))
    if target_channel == 7:
        independent = (rows.channel_id == 5) & (rows.event_time_us == tick) & rows.observed
        assert independent.sum() == 1
        return torch.tensor([[float(rows.value[independent].item() > 0)]])
    stats = dataset.normalizer["0"]
    return torch.tensor([[(float(rows.value[latest]) - stats["mean"]) / stats["scale"]]])


@torch.no_grad()
def check_public_prefix(runner, index, public, query, raw):
    """Perturb actual excluded values and flags on a prepared UCI timeline."""
    dataset = runner.temporal
    sample = query.sample
    cutoff = dataset.splits["intervals"]["train"][1]
    actual = dataset.read_window(
        runner.sources["train"][index], evidence_end_us=min(sample.origin + 9 * MINUTE, cutoff)
    )
    events = actual.events
    outside = (
        (events.event_time_us >= sample.stop)
        | (events.event_time_us > sample.origin)
        | ~events.available_time_known
        | (events.available_time_us > sample.origin)
    )
    changed_power = outside & events.observed & (events.channel_id == 0)
    assert changed_power.any()
    values = events.value.copy()
    values[changed_power] += 0.37
    flags = events.flag_value.copy()
    flags[outside] = ~flags[outside]
    altered = replace(actual, events=replace(events, value=values, flag_value=flags))

    def public_from(record):
        window, views, queries = runner._sample("train", index, 0, index, record)
        return PublicViews((window,), views, queries)

    def predict(batch):
        encoding = runner.model.encode_views(batch)
        return runner.model.heads["power_5m"](
            {sample: encoding.outputs[0].readout}, (query,)
        ).values

    perturbed = public_from(altered)
    assert public.samples == perturbed.samples and public.queries == perturbed.queries
    for original, changed in zip(public.views, perturbed.views, strict=True):
        assert (original.key, original.token_ids, original.visibility) == (
            changed.key,
            changed.token_ids,
            changed.visibility,
        )
        for field in ("slots", "geometry", "channel", "modality"):
            assert torch.equal(
                getattr(original.payload.encoded, field), getattr(changed.payload.encoded, field)
            ), field
    forecast = predict(public)
    torch.testing.assert_close(predict(perturbed), forecast, atol=0, rtol=0)
    with patch.object(dataset, "read_window", return_value=altered):
        changed_raw, _ = runner._targets(perturbed, "train")[query]
    assert changed_raw.valid.item() and not torch.equal(changed_raw.values, raw.values)

    past = ~outside & events.observed & (events.channel_id == 0)
    assert np.any(past)
    values[past] += 1.5
    positive = public_from(replace(actual, events=replace(events, value=values)))
    assert not torch.equal(predict(positive), forecast)
    return {"excluded_rows": int(outside.sum()), "altered_power_rows": int(changed_power.sum())}


def check_binary(runner, model, device):
    """Score an independently joined false and true public observation."""
    tested = {}
    for index in range(runner.size):
        public = runner._microbatch("train", ((index, index),), 0, 0)
        (query,) = public.queries
        evidence = runner._targets(public, "train")
        if query not in evidence:
            continue
        raw, latent = evidence[query]
        if not raw.valid.item() or raw.values.item() in tested:
            continue
        assert query.coordinate == (7,) and latent is None
        selected = raw_oracle(runner, query).to(device)
        torch.testing.assert_close(raw.values.to(device), selected, atol=0, rtol=0)
        encoded = model.encode_views(public)
        actual = runner._aux_losses(encoded, public, evidence)["switch"]
        assert actual.count.item() == 1
        prefix = model.encode_views(public).outputs[0].readout
        head = model.heads["switch_5m"]
        prediction = head({query.sample: prefix}, (query,)).values
        expected = F.softplus(prediction * (1 - 2 * selected)).sum()
        torch.testing.assert_close(actual.total, expected, atol=1e-6, rtol=1e-5)
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        observed = torch.autograd.grad(actual.total, parameters, allow_unused=True)
        reference = torch.autograd.grad(expected, parameters, allow_unused=True)
        for got, want in zip(observed, reference, strict=True):
            torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)
        masked = {query: (replace(raw, valid=torch.zeros_like(raw.valid)), None)}
        missing = runner._aux_losses(model.encode_views(public), public, masked)["switch"]
        assert missing.count.item() == missing.total.item() == 0
        tested[int(selected.item())] = {
            "support": 1,
            "absolute_sum_error": float((actual.total - expected).detach().abs()),
        }
        if len(tested) == 2:
            break
    assert tested.keys() == {0, 1}
    return {"profile": runner.profile.profile, "binary_values": tested}


def check(profile_path, manifest, groups, device):
    profile = SharedProfile(**read_profile(profile_path))
    runner = SharedTraining(manifest, profile)
    runner.device, runner.context_group = device, None
    cfg = TransformerConfig(
        num_layers=profile.layers,
        hidden_size=profile.width,
        num_attention_heads=profile.heads,
        hidden_dropout=0,
        attention_dropout=0,
    )
    model = runner.model = runner.model_provider(config=cfg, pg_collection=groups).to(device)
    model.eval()
    if tuple(t.spec.kind for t in runner.auxiliary) == ("raw_bce",):
        return check_binary(runner, model, device)
    model.forecast_ema.load_state_dict(model.online.state_dict(), strict=True)
    for index in range(runner.size):
        public = runner._microbatch("train", ((index, index),), 0, 0)
        evidence = runner._targets(public, "train")
        if evidence and all(
            raw.valid.item() and latent is not None for raw, latent in evidence.values()
        ):
            break
    else:
        raise AssertionError("prepared fixture has no jointly supported public query")
    (query,) = public.queries
    raw, latent = evidence[query]
    assert query.sample == public.samples[0]
    expected_raw = raw_oracle(runner, query)
    torch.testing.assert_close(raw.values, expected_raw, atol=1e-5, rtol=1e-4)
    encoded = model.encode_views(public)
    prefix = encoded.outputs[0].readout
    assert encoded.keys[0].ordinal == 0
    with torch.no_grad():
        future = model.forecast_ema(latent)
        expected_latent = future.readout if profile.modality == "video" else future.tokens.mean(0)
    parameters = tuple(param for param in model.parameters() if param.requires_grad)
    param_names = tuple(name for name, param in model.named_parameters() if param.requires_grad)
    real_terms = runner._aux_losses(encoded, public, evidence)
    results = {}
    expected_grads = []
    for term in runner.auxiliary:
        spec = term.spec
        # TE's training functions release their saved tensors after a backward pass.
        # Give each independent derivative the same forward from untouched weights.
        measured_encoding = model.encode_views(public)
        actual = runner._aux_losses(measured_encoding, public, evidence)[spec.name]
        reference_prefix = model.encode_views(public).outputs[0].readout
        prediction = model.heads[spec.head]({query.sample: reference_prefix}, (query,)).values
        if term.target.source == TargetSource.RAW:
            expected = (prediction - expected_raw.to(device)).square().sum()
            count = prediction.numel()
        else:
            expected = (prediction[0] - expected_latent).abs().mean()
            count = 1
        torch.testing.assert_close(actual.total, expected, atol=1e-5, rtol=1e-4)
        assert actual.count.item() == count
        measured = actual.total / count
        oracle = expected / count
        observed = torch.autograd.grad(measured, parameters, allow_unused=True)
        reference = torch.autograd.grad(oracle, parameters, allow_unused=True)
        for got, want in zip(observed, reference, strict=True):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
        assert any(
            grad is not None and grad.count_nonzero().item() > 0
            for name, grad in zip(param_names, observed, strict=True)
            if name.startswith("online.")
        )
        assert any(
            grad is not None and grad.count_nonzero().item() > 0
            for name, grad in zip(param_names, observed, strict=True)
            if name.startswith(f"heads.{spec.head}.")
        )
        expected_grads.append(
            tuple(None if value is None else spec.weight * value for value in reference)
        )
        results[spec.name] = {
            "support": count,
            "absolute_sum_error": float((actual.total - expected).detach().abs()),
        }
    combined_terms = runner._aux_losses(model.encode_views(public), public, evidence)
    measured_total = sum(
        term.spec.weight * combined_terms[term.spec.name].total / results[term.spec.name]["support"]
        for term in runner.auxiliary
    )
    combined = torch.autograd.grad(measured_total, parameters, allow_unused=True)
    for actual, gradients in zip(combined, zip(*expected_grads, strict=True), strict=True):
        components = tuple(value for value in gradients if value is not None)
        expected = sum(components) if components else None
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    changed = {query: (replace(raw, values=raw.values + 0.37), latent)}
    repeated = model.encode_views(public)
    repeated_terms = runner._aux_losses(repeated, public, changed)
    torch.testing.assert_close(repeated.outputs[0].readout, prefix, atol=0, rtol=0)
    for term in runner.auxiliary:
        name = term.spec.name
        if term.target.source == TargetSource.RAW:
            assert not torch.isclose(repeated_terms[name].total, real_terms[name].total)
        else:
            torch.testing.assert_close(
                repeated_terms[name].total, real_terms[name].total, atol=0, rtol=0
            )
    assert all(param.grad is None for param in model.forecast_ema.parameters())
    report = {"profile": profile.profile, "query": list(query.coordinate), "terms": results}
    if profile.modality == "temporal":
        report["asof"] = check_public_prefix(runner, index, public, query, raw)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    options = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        parallel_state.initialize_model_parallel()
        model_parallel_cuda_manual_seed(17)
        torch.manual_seed(17)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        result = check(options.profile, options.manifest, groups, device)
        if dist.get_rank() == 0:
            print(json.dumps(result, sort_keys=True))
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
