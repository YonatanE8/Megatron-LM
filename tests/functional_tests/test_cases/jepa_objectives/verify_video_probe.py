# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Independently score the restored video probe against canonical trailer bytes."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from examples.jepa.evaluate import _load_shared_fit, _selected_iteration
from examples.jepa.video_views import MEAN, STD
from examples.timeseries.data import digest
from megatron.core import parallel_state
from megatron.core.models.jepa.multiview import PublicView, SampleKey, ViewKey, ViewRole
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed


def read_test_frames(manifest):
    """Open the test split directly, preserving absolute source ordinals."""
    (episode,) = json.loads(manifest.read_text())["episodes"]
    width, height = (episode["stream"][key] for key in ("width", "height"))
    start, stop = episode["splits"]["test"]
    if (start, stop, height, width) != (416, 512, 480, 853):
        raise ValueError("independent scorer expects the pinned public trailer test partition")
    bytes_per_frame = height * width * 3
    pieces = []
    for shard in episode["shards"]:
        left = max(start, shard["start"])
        right = min(stop, shard["start"] + len(shard["pts"]))
        if left < right:
            with (manifest.parent / shard["path"]).open("rb") as stream:
                stream.seek((left - shard["start"]) * bytes_per_frame)
                data = stream.read((right - left) * bytes_per_frame)
            pieces.append(
                np.frombuffer(data, dtype=np.uint8).reshape(right - left, height, width, 3)
            )
    frames = np.concatenate(pieces)
    if len(frames) != stop - start:
        raise ValueError("canonical test frames are incomplete")
    return episode["id"], start, frames


def classification_logits(model, tokens):
    """Apply the restored attention weights with explicit scaled dot products."""
    attention = model.attentive
    query_weight, key_weight, value_weight = attention.in_proj_weight.chunk(3)
    query_bias, key_bias, value_bias = attention.in_proj_bias.chunk(3)
    heads = attention.num_heads
    query = F.linear(model.query[0, 0], query_weight, query_bias).reshape(heads, -1)
    key = F.linear(tokens, key_weight, key_bias).reshape(len(tokens), heads, -1)
    value = F.linear(tokens, value_weight, value_bias).reshape_as(key)
    weights = (torch.einsum("hd,nhd->hn", query, key) / math.sqrt(query.size(1))).softmax(-1)
    pooled = torch.einsum("hn,nhd->hd", weights, value).reshape(-1)
    pooled = F.linear(pooled, attention.out_proj.weight, attention.out_proj.bias)
    return F.linear(pooled, model.head.weight, model.head.bias)


def native_pixels(frame):
    """Reduce one unaugmented frame to the specified 3×16×16 target."""
    image = torch.from_numpy(frame).permute(2, 0, 1).float() / 255
    return F.adaptive_avg_pool2d(image, (16, 16)).flatten()


@torch.no_grad()
def verify(model, binding, manifest, receipt, device):
    """Check the locked metrics and fresh logits without using ProbeData or score_probe."""
    encoder = binding["encoder"]["backbone"]
    size, patch = encoder["image_size"], encoder["patch_size"]
    episode, start, frames = read_test_frames(manifest)
    clip_length = binding["profile"]["frames"]
    if clip_length != 16:
        raise ValueError("the trailer audit expects consecutive 16-frame probes")
    ids = tuple((i,) for i in range(clip_length * (size // patch) ** 2))
    source = digest(manifest)
    classify = binding["task"] == "video_classification"
    counts, correct = [0, 0], 0
    errors, persistence, samples = [], [], []
    logit_error = 0.0
    for offset in range(0, len(frames), clip_length):
        if not classify and offset + clip_length == len(frames):
            continue
        clip = frames[offset : offset + clip_length]
        first = start + offset
        sample = SampleKey(
            "video", source, "test", episode, episode, str(first), first, first + 16, first + 15
        )
        pixels = torch.from_numpy(clip).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
        resized = F.interpolate(
            pixels / 255, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )
        normalized = (resized - resized.new_tensor(MEAN)[None, :, None, None]) / resized.new_tensor(
            STD
        )[None, :, None, None]
        view = PublicView(ViewKey(sample, 0, ViewRole.GLOBAL, "probe"), ids, normalized)
        encoded = model.encoder(view)
        if classify:
            expected = classification_logits(model, encoded.tokens)
            label = int(clip.sum(dtype=np.uint64) >= 128 * clip.size)
            counts[label] += 1
            correct += int(expected.argmax()) == label
            samples.append({"start": first, "label": label, "logits": expected.tolist()})
        else:
            expected = F.linear(encoded.readout, model.head.weight, model.head.bias)
            target = native_pixels(frames[offset + clip_length]).to(device)
            previous = native_pixels(clip[-1]).to(device)
            errors.append((expected - target).double().cpu())
            persistence.append((previous - target).double().cpu())
            samples.append({"start": first, "target": first + clip_length})
        restored = model((view,))[0]
        torch.testing.assert_close(restored, expected, atol=1e-5, rtol=1e-4)
        logit_error = max(logit_error, float((restored - expected).abs().max()))

    if classify:
        assert counts == [3, 3]
        metrics = {"class_counts": counts, "support": 6, "top1": correct / 6}
    else:
        error, baseline = torch.cat(errors), torch.cat(persistence)
        assert error.numel() == baseline.numel() == 5 * 3 * 16 * 16
        mse = float(error.square().mean())
        metrics = {
            "support": error.numel(),
            "mae": float(error.abs().mean()),
            "mse": mse,
            "rmse": math.sqrt(mse),
            "persistence_mae": float(baseline.abs().mean()),
            "persistence_mse": float(baseline.square().mean()),
        }
    for key, value in metrics.items():
        if isinstance(value, float):
            assert math.isclose(value, receipt[key], abs_tol=1e-6, rel_tol=1e-6), key
        else:
            assert value == receipt[key], key
    return {
        "task": binding["task"],
        "generation": receipt["generation"],
        "max_logit_error": logit_error,
        "test_examples": samples,
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "metrics", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    binding = json.loads((args.checkpoint / "jepa.json").read_text())
    saved = json.loads(args.metrics.read_text())
    step = _selected_iteration(args.checkpoint, None)
    if (
        binding["task"] not in ("video_classification", "pixel_forecast")
        or binding["input_sha256"] != digest(args.manifest)
        or saved["split"] != "test"
        or saved["generation"] != step
    ):
        raise ValueError("video audit requires the matching saved fit and test receipt")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/world"
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(binding["profile"]["seed"])
            groups = ProcessGroupCollection.use_mpu_process_groups()
            model = _load_shared_fit(args.checkpoint, binding, groups, device, step=step)
            result = verify(model, binding, args.manifest, saved, device)
            with args.output.open("x") as handle:
                json.dump(result, handle, sort_keys=True)
                handle.write("\n")
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
