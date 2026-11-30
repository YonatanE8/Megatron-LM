# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare encoder exports to a restored JEPA and measure fixed-window validation latents."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist

from examples.timeseries.checkpoint import complete_iteration, load_encoder
from examples.timeseries.pretrain_jepa import Pretraining, make_encoder
from examples.timeseries.runner import RecipeData, SmokeConfig
from megatron.core import dist_checkpointing, parallel_state
from megatron.core.models.jepa.loss import Alignment, latent_loss_sum, representation_metrics
from megatron.core.models.timeseries.encoder import EncodedViewInput
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig


def dispersion(rows):
    """Compare the Core covariance calculation with singular values of centered observations."""
    rows = torch.cat(rows)
    ratio, variance = representation_metrics(rows)
    values = rows.double().cpu().numpy()
    centered = values - values.mean(axis=0)
    spectrum = np.linalg.svd(centered, compute_uv=False) ** 2 / len(rows)
    oracle = spectrum.sum() ** 2 / np.sum(spectrum**2) if np.any(spectrum) else 0
    np.testing.assert_allclose([float(ratio), float(variance)], [oracle, values.var(axis=0).mean()])
    if not variance > 0:
        raise AssertionError("fixed validation observations have zero feature variance")
    return {"rows": len(rows), "participation_ratio": float(ratio), "variance": float(variance)}


@torch.no_grad()
def verify(checkpoint, manifest, online, ema):
    descriptor = json.loads((checkpoint / "temporal.json").read_bytes())
    features = descriptor["features"]
    cfg = SmokeConfig(**features["geometry"], view=descriptor["input"].get("view_policy"))
    data = RecipeData(manifest, cfg)
    if data.contract["manifest"] != descriptor["input"]["manifest"] or any(
        data.contract[k] != v for k, v in features.items()
    ):
        raise ValueError("data or feature contract differs from the checkpoint")
    pg = ProcessGroupCollection.use_mpu_process_groups()
    config = TransformerConfig(
        num_layers=cfg.layers,
        hidden_size=cfg.width,
        num_attention_heads=cfg.heads,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        **{
            k: descriptor[k]
            for k in (
                "normalization",
                "layernorm_epsilon",
                "add_bias_linear",
                "gated_linear_unit",
                "ffn_hidden_size",
            )
        },
    )
    original = Pretraining(data).model_provider(config=config, pg_collection=pg).cuda().eval()
    # Load the three pretraining modules directly from the distributed checkpoint.
    metadata = {
        "dp_cp_group": pg.dp_cp,
        "non_homogeneous_layers": descriptor["non_homogeneous_layers"],
    }
    shards = {
        name: getattr(original, name).sharded_state_dict(prefix=name + ".", metadata=metadata)
        for name in ("online", "target_ema", "predictor")
    }
    state = dist_checkpointing.load(
        shards, str(complete_iteration(checkpoint)), strict="raise_unexpected"
    )
    for name in shards:
        getattr(original, name).load_state_dict(
            {key.removeprefix(name + "."): value for key, value in state[name].items()}, strict=True
        )

    imports = []
    for source, path in (("online", online), ("ema", ema)):
        artifact = path / "encoder.pt" if path.is_dir() else path
        if torch.load(artifact, map_location="cpu", weights_only=True)["source"] != source:
            raise ValueError(f"expected a {source} encoder export")
        encoder = make_encoder(data, config, pg).cuda().eval()
        load_encoder(artifact, encoder, feature_contract=features)
        imports.append(encoder)

    def forward(i):
        x, q, t, plan = data.views(i)
        context, teacher = (EncodedViewInput.from_numpy(v, "cuda") for v in (x, t))
        align = Alignment.from_keys(
            plan.queries,
            plan.teacher.keys,
            plan.prediction_rows,
            plan.teacher_rows,
            pool_cells=data.policy.mode == "future",
        ).to("cuda")
        h, z = original.encode(context), original.target(teacher)
        p = original.predict(h, torch.as_tensor(q, device="cuda"))
        return context, teacher, h, z, p, align

    # Estimate the constant MAE predictor from training targets only, matching the pool per query.
    def matched_targets(z, align):
        pred, teacher, inverse = align
        sums = z.new_zeros(len(pred), z.shape[1]).index_add_(0, inverse, z.index_select(0, teacher))
        return sums / torch.bincount(inverse, minlength=len(pred)).clamp_min(1)[:, None]

    train_targets = []
    for i in data.indices["train"]:
        _, _, _, z, _, align = forward(i)
        train_targets.append(matched_targets(z, align).cpu())
    if not sum(map(len, train_targets)):
        raise ValueError("training split contains no eligible targets for the constant baseline")
    constant = torch.cat(train_targets).median(dim=0).values.cuda()
    online_rows, ema_rows = [], []
    model_total = baseline_total = 0.0
    count = 0
    max_error = [0.0, 0.0]
    for i in data.indices["validation"]:
        x, t, h, z, pred, align = forward(i)
        for j, (view, expected) in enumerate(((x, h), (t, z))):
            output = imports[j](view)
            torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
            if output.numel():
                max_error[j] = max(max_error[j], float((output - expected).abs().max()))
        online_rows.append(h.cpu())
        ema_rows.append(z.cpu())
        total, eligible, _ = latent_loss_sum(pred, z, align)
        model_total += float(total)
        baseline_total += float((matched_targets(z, align) - constant).abs().mean(dim=1).sum())
        count += int(eligible)
    if not count:
        raise ValueError("validation split contains no eligible targets")
    return {
        "validation_windows": len(online_rows),
        "eligible_queries": count,
        "online": dispersion(online_rows),
        "ema": dispersion(ema_rows),
        "online_export_max_abs": max_error[0],
        "ema_export_max_abs": max_error[1],
        "latent_mae": model_total / count,
        "constant_target_mae": baseline_total / count,
        "latent_mae_sum": model_total,
        "constant_target_mae_sum": baseline_total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "online", "ema", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as rendezvous:
        dist.init_process_group(
            "nccl", rank=0, world_size=1, init_method=f"file://{rendezvous}/world"
        )
        try:
            parallel_state.initialize_model_parallel()
            model_parallel_cuda_manual_seed(17)
            result = verify(args.checkpoint, args.manifest, args.online, args.ema)
            with args.output.open("x") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
