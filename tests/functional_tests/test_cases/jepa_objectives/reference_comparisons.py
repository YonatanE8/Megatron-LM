# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare dense JEPA components against explicitly provisioned author checkouts."""

import argparse
import importlib.util
import json
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from examples.jepa.regular import RegularGridDataset
from examples.timeseries.data import digest
from megatron.core.models.jepa.multiview import GroupedReadouts, ViewRole
from megatron.core.models.jepa.statistics import SIGReg, sample_directions
from megatron.core.models.timeseries.regular_grid import RegularGridJEPA, import_reference_weights
from megatron.core.models.vision.jepa_video import JepaVideoEncoder


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(name, actual, expected, output):
    error = float((actual.detach() - expected.detach()).abs().max())
    torch.testing.assert_close(
        actual, expected, atol=1e-5, rtol=1e-4, msg=lambda text: f"{name}: {text}"
    )
    output[name] = error


@contextmanager
def observe_attention(records):
    """Capture actual Q/K/V and masks at the boundary of the reference and candidate kernel."""
    sdpa = F.scaled_dot_product_attention

    def observed(query, key, value, *args, **kwargs):
        mask = kwargs.get("attn_mask", args[0] if args else None)
        records.append((query.detach(), key.detach(), value.detach(), mask))
        return sdpa(query, key, value, *args, **kwargs)

    with patch.object(F, "scaled_dot_product_attention", observed):
        yield


def compare_sigreg(refs, result):
    values = torch.randn(6, 3, 4, requires_grad=True)
    source_values = values.detach().clone().requires_grad_()
    direction_count = 13
    directions = sample_directions(4, direction_count, seed=42, device="cpu")
    torch.manual_seed(42)
    upstream = load_source("video_reference_loss", refs / "video_v2/loss.py")
    oracle = upstream.SIGReg(num_proj=direction_count)(source_values.transpose(0, 1))
    ours = SIGReg(multiply_by_n=True)
    grouped = GroupedReadouts(values, (ViewRole.GLOBAL, ViewRole.LOCAL, ViewRole.LOCAL))
    expected = ours.finalize(ours.statistics(grouped, directions=directions)).value
    measure("video_v2_sigreg_scalar", expected, oracle, result)
    measure(
        "video_v2_sigreg_gradient",
        torch.autograd.grad(expected, values)[0],
        torch.autograd.grad(oracle, source_values)[0],
        result,
    )


def map_video(reference, model, profile):
    if profile == "v1":
        source_names = {
            "patch.weight": "patch_embed.proj.weight",
            "patch.bias": "patch_embed.proj.bias",
            "readout": "cls_token",
        }
        annotations = {
            "attention_norm": "norm1",
            "mlp_norm": "norm2",
            "attention.qkv": "attn.qkv",
            "attention.output": "attn.proj",
            "mlp_input": "mlp.fc1",
            "mlp_output": "mlp.fc2",
        }
    else:
        source_names = {
            "patch.weight": "patch_embed.proj.weight",
            "patch.bias": "patch_embed.proj.bias",
            "readout": "readout",
        }
        annotations = {
            "attention_norm": "norm_attn",
            "mlp_norm": "norm_mlp",
            "attention.qkv": "attn.qkv",
            "attention.output": "attn.proj",
            "attention.query_norm": "attn.q_norm",
            "attention.key_norm": "attn.k_norm",
            "mlp_input": "mlp.up",
            "mlp_output": "mlp.down",
            "gate": "mlp.gate",
        }
    state = reference.state_dict()
    mapped, used = {}, set()
    for name, expected in model.state_dict().items():
        if name.startswith("blocks."):
            _, block, leaf = name.split(".", 2)
            key, suffix = leaf.rsplit(".", 1)
            source_key = f"blocks.{block}.{annotations[key]}.{suffix}"
        else:
            source_key = source_names.get(name, name)
        actual = state[source_key]
        if name in ("patch.weight", "readout"):
            actual = actual.reshape_as(expected)
        mapped[name] = actual
        used.add(source_key)
    assert used == set(state)
    model.load_state_dict(mapped, strict=True)


def compare_video(refs, profile, result):
    width, depth, heads, patch, frames = 64, 2, 4, 8, 4
    cfg = SimpleNamespace(
        hidden_size=width, num_attention_heads=heads, num_layers=depth, layernorm_epsilon=1e-6
    )
    model = JepaVideoEncoder(
        cfg, profile=profile, patch_size=patch, attention_window=2, pg_collection=object()
    )
    values = torch.randn(frames, 3, 16, 16, requires_grad=True)
    source_values = values.detach().clone().requires_grad_()
    retained = (0, 3, 8, 10, 12, 15)
    ids = torch.tensor(retained)[None]
    source_layers, source_attention = [], []
    if profile == "v1":
        upstream = load_source("video_v1_source", refs / "video_v1/module.py")
        source = upstream.VisionTransformer(
            img_size=16,
            patch_size=patch,
            num_frames=frames,
            tubelet_size=1,
            embed_dim=width,
            depth=depth,
            num_heads=heads,
            use_rope=True,
            attn_mode="block_causal",
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        map_video(source, model, profile)
        raw = source.patch_embed(source_values.transpose(0, 1)[None])
        projected = raw[:, retained]
        hidden = torch.cat((source.cls_token, projected), dim=1)
        mask = upstream.build_block_causal_mask(frames, 2, 2, token_ids=ids)
        with observe_attention(source_attention):
            for block in source.blocks:
                hidden = block(
                    hidden, T=frames, H_patches=2, W_patches=2, token_ids=ids, attn_mask=mask
                )
                source_layers.append(hidden.detach())
        reference = source.norm(hidden)[0]
        expected_tokens, expected_readout = reference[1:], reference[0]
    else:
        upstream = load_source("video_v2_source", refs / "video_v2/model.py")
        source = upstream.Encoder(
            patch_size=patch, residual_dim=width, num_heads=heads, depth=depth, attention_window=2
        )
        map_video(source, model, profile)
        raw, grid = source.patch_embed.patchify(source_values[None])
        projected = source.patch_embed.proj(raw.flatten(1, 2)[:, retained])
        tokens, position, frame_ids, readout = source.assemble(
            projected, ids // 4, ids % 4, grid, frames
        )
        mask = source.build_mask(frame_ids, readout, window=2)
        rope = source.blocks[0].attn.rope_tables(position)
        with observe_attention(source_attention):
            for block in source.blocks:
                tokens = block(tokens, rope, mask)
                source_layers.append(tokens.detach())
        reference = source.norm(tokens)[0]
        expected_tokens, expected_readout = reference[:-1], reference[-1]
    candidate_layers, candidate_attention, candidate_patch = [], [], []
    with ExitStack() as stack:
        stack.enter_context(observe_attention(candidate_attention))
        stack.enter_context(
            model.patch.register_forward_hook(
                lambda _layer, _args, output: candidate_patch.append(output.detach())
            )
        )
        for block in model.blocks:
            stack.enter_context(
                block.register_forward_hook(
                    lambda _layer, _args, output: candidate_layers.append(output.detach())
                )
            )
        actual = model.encode_clip(values, retained)
    measure(f"video_{profile}_patch_embedding", candidate_patch[0], projected, result)
    assert len(candidate_layers) == len(candidate_attention) == depth
    for i, (ours, reference) in enumerate(zip(candidate_layers, source_layers, strict=True)):
        measure(f"video_{profile}_block_{i}", ours, reference, result)
    for i, (ours, reference) in enumerate(zip(candidate_attention, source_attention, strict=True)):
        for name, actual_tensor, source_tensor in zip(
            ("q", "k", "v"), ours[:3], reference[:3], strict=True
        ):
            measure(f"video_{profile}_block_{i}_{name}", actual_tensor, source_tensor, result)
        assert torch.equal(ours[3], reference[3])
    result[f"video_{profile}_exact_masks"] = True
    measure(f"video_{profile}_patch_tokens", actual.tokens, expected_tokens, result)
    measure(f"video_{profile}_readout", actual.readout, expected_readout, result)
    gradient = torch.randn_like(expected_readout)
    oracle = torch.autograd.grad((expected_readout * gradient).sum(), source_values)[0]
    computed = torch.autograd.grad((actual.readout * gradient).sum(), values)[0]
    measure(f"video_{profile}_readout_gradient", computed, oracle, result)


def compare_weather(refs, weather, result):
    source_root = refs / "weather"
    sys.path.insert(0, str(source_root))
    from src.models.encoder import Encoder
    from src.models.predictor import Predictor

    release = (
        source_root
        / "weights"
        / (
            "lr_1e-07_ema_momentum_0.998_mask_ratio_0.7_ratio_patches_10_"
            "encoder_128_2_1_predictor_128_2_1_epoch_5000.pt"
        )
    )
    if digest(release) != "38bbca45c4a1691aa22d2fefebe6d1a1ea90e09c5b2e0fecd0de93807169f310":
        raise ValueError("Weather reference weights SHA-256 mismatch")
    state = torch.load(release, map_location="cpu", weights_only=True)
    reference = Encoder(10, 32, 3, 128, True, 2, 1, jepa=True)
    reference.load_state_dict(state["encoder"], strict=True)
    predictor = Predictor(10, 128, 128, 2, 1)
    cfg = SimpleNamespace(hidden_size=128, num_attention_heads=2, num_layers=1)
    model = RegularGridJEPA(cfg, pg_collection=object(), teacher_policy="full_window").eval()
    import_reference_weights(model.online, reference.state_dict(), component="encoder")
    import_reference_weights(model.predictor, predictor.state_dict(), component="predictor")
    model.initialize_from_online()
    data = RegularGridDataset(weather, "train")
    x = torch.stack([data[i][1] for i in range(32)])
    visible = torch.tensor([0, 4, 8]).expand(32, -1)
    mask = torch.tensor([1, 2, 3, 5, 6, 7, 9]).expand(32, -1)
    # The pinned helper iterates the supplied mask tensor and constructs a
    # batch-one gather index. Evaluate each source sample in its own batch.
    # This exercises the published call signature and preserves sample ownership.
    expected = torch.cat(
        [
            predictor(reference(row, mask=show), hide, show)
            for row, show, hide in zip(x.split(1), visible.split(1), mask.split(1), strict=True)
        ]
    )
    with torch.no_grad():
        teacher = F.layer_norm(reference(x), (128,))
        reference_target = torch.gather(teacher, 1, mask[..., None].expand(-1, -1, 128))
    ours_prediction, ours_target = model(x, visible, mask)
    measure("weather_teacher", ours_target, reference_target, result)
    measure("weather_prediction", ours_prediction, expected, result)
    source_batched = predictor(reference(x, mask=visible), mask, visible)
    result["weather_source_batch_to_isolated_max_absolute_error"] = float(
        (source_batched - expected).detach().abs().max()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--weather", required=True, type=Path)
    options = parser.parse_args()
    torch.manual_seed(17)
    result = {}
    compare_sigreg(options.reference_root, result)
    for profile in ("v1", "v2"):
        compare_video(options.reference_root, profile, result)
    compare_weather(options.reference_root, options.weather, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
