# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X20: compare the actual Core sharded encoders with dense, weight-aligned BF16 execution."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from examples.jepa.compare_layouts import require_layout_tensor
from examples.jepa.shared_training import build_shared_encoder
from megatron.core import dist_checkpointing
from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import (
    _allreduce_non_tensor_model_parallel_grads,
)
from megatron.core.models.jepa.forecast import FixedQueryForecastHead, OriginForecastHead
from megatron.core.models.jepa.multiview import (
    GroupedReadouts,
    PublicView,
    QueryKey,
    SampleKey,
    ViewKey,
    ViewRole,
)
from megatron.core.models.jepa.statistics import SIGReg, sample_directions
from megatron.core.models.jepa.terms import ViewAgreement
from megatron.core.models.timeseries.encoder import EncodedViewInput, PrefixInput
from megatron.core.models.timeseries.regular_grid import RegularGridJEPA
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def _inputs(profile, device):
    generator = torch.Generator().manual_seed(17)

    def rand(shape):
        return torch.randn(shape, generator=generator).to(device=device, dtype=torch.bfloat16)

    views = []
    for i in range(2):
        sample = SampleKey("layout", "1", "train", "entity", "source", str(i), 0, 40, 40)
        for j, role in enumerate((ViewRole.GLOBAL, ViewRole.LOCAL)):
            length = 4 + j
            if profile == "lejepa_image":
                length = 4 if j else 9
                pixels = 8 * (2 if j else 3)
                payload = rand((3, pixels, pixels))
            elif profile.startswith("levjepa_video_"):
                payload = rand((4, 3, 16, 16))
            else:
                payload = PrefixInput(
                    EncodedViewInput(
                        rand((length, 4, 4)),
                        rand((length, 12)),
                        torch.zeros(length, dtype=torch.int64, device=device),
                        torch.zeros(length, dtype=torch.int64, device=device),
                    ),
                    tuple(range(1, 1 + length)),
                    40,
                )
            key = ViewKey(sample, j, role, profile)
            views.append(PublicView(key, tuple((t,) for t in range(length)), payload))
    return tuple(views)


def _measure_shared(profile, model, device, group, *, context_group, readouts_only):
    views = _inputs(profile, device)
    outputs = model.encode_batch(views)
    representations = tuple(
        tensor.detach().float().cpu()
        for output in outputs
        for tensor in ((output.readout,) if readouts_only else (output.tokens, output.readout))
    )
    readouts = torch.stack([output.readout.float() for output in outputs])
    roles = (ViewRole.GLOBAL, ViewRole.LOCAL)
    projected = GroupedReadouts(model.projector(readouts).reshape(2, 2, 8), roles)
    directions = sample_directions(8, 13, seed=17, device=device, group=group)
    term = ViewAgreement("global_center_mse").additive(projected)
    gaussian = SIGReg(multiply_by_n=True, chunk_size=13)
    regularization = gaussian.finalize(gaussian.statistics(projected, directions=directions))
    assert term.count.item() == 4 and regularization.view_counts.tolist() == [2, 2]
    loss = 0.98 * term.total / term.count + 0.02 * regularization.value
    if context_group is not None:
        loss = loss * int(context_group.rank() == 0)
    if hasattr(model, "forecast"):
        prefixes = {
            view.key.sample: result.readout
            for view, result in zip(views, outputs, strict=True)
            if view.key.role == ViewRole.GLOBAL
        }
        queries = tuple(QueryKey(sample, 1, (0,)) for sample in prefixes)
        if context_group is None:
            prediction = model.forecast(prefixes, queries).values.float()
            loss = loss + 0.25 * prediction.square().mean()
        else:
            owned = queries[context_group.rank() :: context_group.size()]
            prediction = model.forecast(prefixes, owned).values.float()
            assert len(prediction) == 1
            loss = loss + 0.25 * prediction.square().sum() / len(queries)
    return representations, projected.values.detach().cpu(), loss


def _measure_weather(model, device):
    generator = torch.Generator().manual_seed(17)
    windows = torch.randn(2, 10, 32, generator=generator).to(device)
    visible = torch.tensor(((0, 2, 8), (1, 5, 9)), device=device)
    masked = torch.tensor(((1, 3, 4, 5, 6, 7, 9), (0, 2, 3, 4, 6, 7, 8)), device=device)
    predicted, target = model(windows, visible, masked)
    assert predicted.requires_grad and not target.requires_grad
    assert predicted.shape == target.shape == (2, 7, 64)
    loss = (predicted.float() - target).abs().mean()
    return (target.cpu(),), predicted.detach().cpu(), loss


def _run(
    profile,
    tensor_ranks,
    sequence_parallel,
    *,
    root,
    tag,
    image_fp32_reductions=False,
    image_fp32_affines=False,
    video_fp32_backbone=False,
    temporal_fp32_affines=False,
    weather_fp32_layout=False,
    context_ranks=1,
    context_communication=None,
    context_fp32_replicated=False,
    context_fp32_projections=False,
    context_fp32_attention=False,
    context_fp32_slots=False,
    context_fp32_affines=False,
    readouts_only=False,
    packed_control=False,
):
    Utils.initialize_model_parallel(tensor_ranks, 1, context_parallel_size=context_ranks)
    try:
        torch.manual_seed(17)
        model_parallel_cuda_manual_seed(17)
        device = torch.device("cuda", torch.cuda.current_device())
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            tensor_model_parallel_size=tensor_ranks,
            context_parallel_size=context_ranks,
            cp_comm_type=context_communication,
            sequence_parallel=sequence_parallel,
            attention_backend=AttnBackend.fused if readouts_only else AttnBackend.auto,
            params_dtype=torch.bfloat16,
            bf16=True,
            add_bias_linear=context_fp32_affines or image_fp32_affines or temporal_fp32_affines,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        description = {
            "profile": profile,
            "image_fp32_reductions": image_fp32_reductions,
            "image_fp32_attention": image_fp32_reductions,
            "image_fp32_affines": image_fp32_affines,
            "video_fp32_backbone": video_fp32_backbone,
            "temporal_fp32_affines": temporal_fp32_affines,
            "context_fp32_replicated": context_fp32_replicated,
            "context_fp32_projections": context_fp32_projections,
            "context_fp32_attention": context_fp32_attention,
            "context_fp32_slots": context_fp32_slots,
            "context_fp32_affines": context_fp32_affines,
            "patch_size": 8,
            "image_size": 24,
            "features": {
                "slots": 4,
                "period_minutes": [1, 4, 16, 64],
                "registry": {"flags": [], "channels": [{"modality_id": 0}]},
                "normalizer": {"0": {"scale": 1}},
            },
        }
        groups = ProcessGroupCollection.use_mpu_process_groups()
        context = groups.cp if context_ranks > 1 else None
        weather = profile == "ts_jepa_weather"
        if weather:
            model = RegularGridJEPA(
                config,
                pg_collection=groups,
                teacher_policy="full_window",
                layout_fp32=weather_fp32_layout,
            )
            Float16Module(config, model.to(device))
            model.initialize_from_online()
        else:
            model = build_shared_encoder(
                description, config, groups, shape_batching=packed_control
            ).to(device=device)
            model = Float16Module(config, model).module
            if image_fp32_affines:
                # The projected-only image recipe freezes the readout-wide shift
                # that the projector's BatchNorm cancels.
                model.block.final_layernorm.bias.requires_grad_(False)
            model.projector = nn.Sequential(
                nn.Linear(
                    64,
                    32,
                    bias=not (
                        context_fp32_affines
                        or temporal_fp32_affines
                        or image_fp32_affines
                        or video_fp32_backbone
                    ),
                ),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Linear(32, 8),
            ).to(device)
            if profile.startswith("levjepa_video_"):
                model.forecast = FixedQueryForecastHead(64, (3, 2, 2)).to(
                    device=device, dtype=torch.bfloat16
                )
            elif profile in ("lejepa_temporal", "levjepa_temporal", "shared_temporal_forecast"):
                model.forecast = OriginForecastHead(
                    64, channels=(0,), embedding_width=4, horizon_unit=1, output_shape=(1,)
                ).to(device=device, dtype=torch.bfloat16)
        model.ddp_config = DistributedDataParallelConfig()
        metadata = {"dp_cp_group": groups.dp_cp, "non_homogeneous_layers": False}
        initial = root / "initial"
        shards = model.sharded_state_dict(metadata=metadata)
        if tensor_ranks == context_ranks == 1:
            if dist.get_rank() == 0:
                initial.mkdir(parents=True)
            dist.barrier()
            dist_checkpointing.save(shards, str(initial))
        else:
            model.load_state_dict(dist_checkpointing.load(shards, str(initial)), strict=True)
        # Checkpoint save/load can expand QKV factories in place. Rebuild the
        # live templates before attaching gradients to their logical shards.
        shards = model.sharded_state_dict(metadata=metadata)

        representations, projected, loss = (
            _measure_weather(model, device)
            if weather
            else _measure_shared(
                profile,
                model,
                device,
                groups.tp,
                context_group=context,
                readouts_only=readouts_only,
            )
        )
        loss.backward()
        _allreduce_non_tensor_model_parallel_grads([model], config, groups.tp)
        reported_loss = loss.detach().clone()
        if context is not None:
            dist.all_reduce(reported_loss, group=context)
        gradients = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                assert param.grad is None, name
                continue
            assert param.grad is not None, name
            shard = shards[name]
            value = param.grad.float()
            if context is not None:
                dist.all_reduce(value, group=context)
            if isinstance(shard, ShardedTensorFactory):
                gradients[name] = replace(shard, data=value)
            else:
                assert isinstance(shard, ShardedTensor), name
                gradients[name] = replace(shard, data=value, dtype=value.dtype)
        assert sum(torch.count_nonzero(s.data).item() for s in gradients.values()) > 0
        path = root / tag
        path.mkdir(exist_ok=True)
        dist.barrier()
        dist_checkpointing.save(gradients, str(path))
        full = dist_checkpointing.load_plain_tensors(str(path))
        return representations, projected, reported_loss.cpu(), full
    finally:
        Utils.destroy_model_parallel()


def _close(actual, expected, name):
    require_layout_tensor(actual.float(), expected.float(), name)


@pytest.mark.parametrize(
    "profile",
    (
        "lejepa_image",
        "lejepa_temporal",
        "levjepa_temporal",
        "levjepa_video_v1",
        "levjepa_video_v2",
        "ts_jepa_weather",
    ),
)
def test_weight_aligned_tensor_layouts(profile, tmp_path_dist_ckpt):
    _compare_tensor_layouts(profile, tmp_path_dist_ckpt / profile)


def test_weight_aligned_image_fp32_reductions(tmp_path_dist_ckpt):
    """Use matched FP32 projections and attention for the dense and tensor image layouts."""
    _compare_tensor_layouts(
        "lejepa_image", tmp_path_dist_ckpt / "image-fp32-reductions", image_fp32_reductions=True
    )


def test_weight_aligned_image_fp32_affines(tmp_path_dist_ckpt):
    _compare_tensor_layouts(
        "lejepa_image",
        tmp_path_dist_ckpt / "image-fp32-affines",
        image_fp32_reductions=True,
        image_fp32_affines=True,
    )


def test_weight_aligned_video_v1_fp32_backbone(tmp_path_dist_ckpt):
    _compare_tensor_layouts(
        "levjepa_video_v1", tmp_path_dist_ckpt / "video-v1-fp32-backbone", video_fp32_backbone=True
    )


def test_weight_aligned_video_v2_fp32_backbone(tmp_path_dist_ckpt):
    _compare_tensor_layouts(
        "levjepa_video_v2", tmp_path_dist_ckpt / "video-v2-fp32-backbone", video_fp32_backbone=True
    )


def test_weight_aligned_weather_fp32_layout(tmp_path_dist_ckpt):
    _compare_tensor_layouts(
        "ts_jepa_weather", tmp_path_dist_ckpt / "weather-fp32-layout", weather_fp32_layout=True
    )


@pytest.mark.parametrize(
    "profile", ("lejepa_temporal", "levjepa_temporal", "shared_temporal_forecast")
)
def test_weight_aligned_temporal_fp32_affines(profile, tmp_path_dist_ckpt):
    _compare_tensor_layouts(
        profile, tmp_path_dist_ckpt / f"{profile}-fp32-affines", temporal_fp32_affines=True
    )


def _compare_tensor_layouts(profile, root, **precision):
    dense = _run(profile, 1, False, root=root, tag="dense", **precision)
    candidates = [
        _run(
            profile, 2, sequence_parallel, root=root, tag=f"tp-sp-{sequence_parallel}", **precision
        )
        for sequence_parallel in (False, True)
    ]
    # Complete every collective before assertions can send ranks down different pytest paths.
    failures = []
    for sequence_parallel, candidate in zip((False, True), candidates, strict=True):
        assert candidate[3].keys() == dense[3].keys()
        rows = [
            (f"view {i}", actual, expected)
            for i, (actual, expected) in enumerate(zip(candidate[0], dense[0], strict=True))
        ]
        rows.extend(
            (("projected views", candidate[1], dense[1]), ("objective", candidate[2], dense[2]))
        )
        rows.extend((name, candidate[3][name], dense[3][name]) for name in sorted(dense[3]))
        for name, actual, expected in rows:
            try:
                _close(actual, expected, f"SP={sequence_parallel} {name}")
            except AssertionError as exc:
                failures.append(str(exc))
    assert not failures, "\n".join(sorted(failures))


def test_weight_aligned_context_layout(tmp_path_dist_ckpt):
    _compare_context(tmp_path_dist_ckpt / "context", packed_control=False)


def test_weight_aligned_context_packed_control(tmp_path_dist_ckpt):
    """Isolate context sharding from the choice between padded and packed attention."""
    _compare_context(tmp_path_dist_ckpt / "context-packed-control", packed_control=True)


@pytest.mark.parametrize("communication", ("a2a", "all_gather"))
def test_weight_aligned_context_communication(communication, tmp_path_dist_ckpt):
    """Compare the alternative fused attention exchanges with the same dense control."""
    _compare_context(
        tmp_path_dist_ckpt / f"context-{communication}",
        packed_control=False,
        context_communication=communication,
    )


@pytest.mark.parametrize("communication", ("a2a", "all_gather"))
def test_weight_aligned_context_fp32_replicated(communication, tmp_path_dist_ckpt):
    """Compare the fused exchange with FP32 replicated embedding parameters in both arms."""
    _compare_context(
        tmp_path_dist_ckpt / f"context-fp32-{communication}",
        packed_control=False,
        context_communication=communication,
        context_fp32_replicated=True,
    )


def test_weight_aligned_context_fp32_projections(tmp_path_dist_ckpt):
    """Keep the dense and context projection gradients in the same FP32 precision."""
    _compare_context(
        tmp_path_dist_ckpt / "context-fp32-projections",
        packed_control=False,
        context_communication="a2a",
        context_fp32_replicated=True,
        context_fp32_projections=True,
    )


def test_weight_aligned_context_fp32_attention(tmp_path_dist_ckpt):
    """Reduce key and value adjoints before BF16 conversion in the fixed context layout."""
    _compare_context(
        tmp_path_dist_ckpt / "context-fp32-attention",
        packed_control=False,
        context_communication="all_gather",
        context_fp32_replicated=True,
        context_fp32_projections=True,
        context_fp32_attention=True,
        context_fp32_slots=True,
    )


def test_weight_aligned_context_fp32_affines(tmp_path_dist_ckpt):
    _compare_context(
        tmp_path_dist_ckpt / "context-fp32-affines",
        packed_control=False,
        context_communication="all_gather",
        context_fp32_replicated=True,
        context_fp32_projections=True,
        context_fp32_attention=True,
        context_fp32_slots=True,
        context_fp32_affines=True,
    )


def _compare_context(
    root,
    *,
    packed_control,
    context_communication=None,
    context_fp32_replicated=False,
    context_fp32_projections=False,
    context_fp32_attention=False,
    context_fp32_slots=False,
    context_fp32_affines=False,
):
    dense = _run(
        "lejepa_temporal",
        1,
        False,
        root=root,
        tag="dense",
        readouts_only=True,
        packed_control=packed_control,
        context_fp32_replicated=context_fp32_replicated,
        context_fp32_projections=context_fp32_projections,
        context_fp32_attention=context_fp32_attention,
        context_fp32_slots=context_fp32_slots,
        context_fp32_affines=context_fp32_affines,
    )
    candidate = _run(
        "lejepa_temporal",
        1,
        False,
        root=root,
        tag="cp2",
        context_ranks=2,
        context_communication=context_communication,
        context_fp32_replicated=context_fp32_replicated,
        context_fp32_projections=context_fp32_projections,
        context_fp32_attention=context_fp32_attention,
        context_fp32_slots=context_fp32_slots,
        context_fp32_affines=context_fp32_affines,
        readouts_only=True,
    )
    assert candidate[3].keys() == dense[3].keys()
    rows = [
        (f"context view {i} readout", actual, expected)
        for i, (actual, expected) in enumerate(zip(candidate[0], dense[0], strict=True))
    ]
    rows.extend(
        (
            ("context projected views", candidate[1], dense[1]),
            ("context counted loss", candidate[2], dense[2]),
        )
    )
    rows.extend((name, candidate[3][name], dense[3][name]) for name in sorted(dense[3]))
    failures = []
    for name, actual, expected in rows:
        try:
            _close(actual, expected, name)
        except AssertionError as exc:
            failures.append(str(exc))
    assert not failures, "\n".join(failures)
