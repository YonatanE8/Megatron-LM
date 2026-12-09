# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dense shared online views under the normal Megatron optimizer."""

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache, partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from examples.jepa.checkpoint import encoder_payload, restore_encoder
from examples.jepa.image_views import image_views
from examples.jepa.media import ClipDataset, ImageDataset
from examples.jepa.mfu import shared_model_flops, shared_projection_flops
from examples.jepa.projector import project_global
from examples.jepa.step import (
    ConditionalAdamWHeads,
    CountedStep,
    ReadoutReplay,
    reduce_additive,
    reduce_statistics,
    synchronized_preflight,
)
from examples.jepa.targets import (
    ScalarTarget,
    latent_interval,
    next_video_query,
    raw_frame_supervision,
    scalar_supervision,
)
from examples.jepa.temporal_views import prepare_prefix, temporal_views
from examples.jepa.video_views import MEAN, STD, video_views
from examples.timeseries.data import TemporalDataset, digest
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.forecast import (
    FixedQueryForecastHead,
    OriginForecastHead,
    detached_encoding,
)
from megatron.core.models.jepa.learner import EvaluationAverage, build_learner
from megatron.core.models.jepa.model import copy_ema_state
from megatron.core.models.jepa.multiview import (
    EncodedViews,
    GroupedReadouts,
    PublicView,
    PublicViews,
    SampleKey,
    ViewKey,
    ViewRole,
)
from megatron.core.models.jepa.objectives import (
    AdapterCapabilities,
    HeadSpec,
    ProjectorNormalization,
    Reduction,
    StatisticsDomain,
    TargetSource,
    TargetSpec,
    TensorSpec,
    compile_objectives,
)
from megatron.core.models.jepa.pipeline import PipelineSharedLearner
from megatron.core.models.jepa.statistics import sample_directions, statistic_definitions
from megatron.core.models.jepa.terms import additive_definitions
from megatron.core.models.timeseries.encoder import (
    EncodedViewInput,
    FP32OutputLayerNorm,
    PrefixInput,
    TemporalPrefixEncoder,
)
from megatron.core.models.vision.jepa_image import JepaImageEncoder
from megatron.core.models.vision.jepa_video import JepaVideoEncoder
from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.utils import unwrap_model
from megatron.temporal_data.features import materialize
from megatron.temporal_data.patches import PatchPolicy, index_patches
from megatron.temporal_data.schema import TemporalBatch
from megatron.temporal_data.views import asof_prefix, prefix_visibility
from megatron.training.callbacks import Callback

MINUTE = 60_000_000
PERIODS_US = (MINUTE, 4 * MINUTE, 16 * MINUTE, 64 * MINUTE)


@dataclass
class PendingReadoutReplay:
    """Share the compact derivative across a trainer retry of the same microbatch."""

    step: tuple | None = None


@dataclass(frozen=True)
class SharedProfile:
    """Resolved dense image, clip or temporal training settings."""

    version: int
    profile: str
    layers: int
    width: int
    heads: int
    global_batch: int
    micro_batch: int
    seed: int
    lr: float
    decay: float
    precision: str
    projection_width: int
    projection_hidden: int
    epochs: int | None = None
    updates: int | None = None
    patch_size: int = 16
    global_size: int = 224
    local_size: int = 96
    frames: int = 16
    stride: int = 1
    video_keep: float = 0.05
    video_drop: str = "iid"
    video_fp32_backbone: bool = False
    prefix_limit: int | None = None
    shape_batching: bool = False
    reuse_media_source: bool = False
    prefetch_video_views: bool = False
    pack_video_patches: bool = False
    compile_video_rope: bool = False
    reuse_temporal_features: bool = False
    cache_temporal_prefixes: bool = False
    reuse_single_forward: bool = False
    distributed_stats: bool = False
    tensor_parallel: int = 1
    image_fp32_reductions: bool = False
    image_fp32_affines: bool = False
    temporal_fp32_affines: bool = False
    context_parallel: int = 1
    context_communication: str | None = None
    context_fp32_replicated: bool = False
    context_fp32_projections: bool = False
    context_fp32_attention: bool = False
    context_fp32_slots: bool = False
    context_fp32_affines: bool = False
    pipeline_parallel: int = 1
    pipeline_capacity: int = 257
    sequence_parallel: bool = False
    distributed_optimizer: bool = False
    view_threads: int = 0
    compile_sigreg: bool = False
    num_projections: int = 1024
    replay_bytes: int = 32 * 1024**2
    terms: tuple | list | None = None
    latent_source: str = "ema_target"
    latent_encoder_sha256: str | None = None
    statistics_domain: str = "effective_batch"
    projector_normalization: str = "logical_batch"
    warmup_updates: int | None = None
    decay_updates: int | None = None
    sigreg_chunk_size: int = 64
    batch_image_prepass: bool = False
    muon_source_ranks: bool = False
    rank_ordered_video_dp: bool = False
    rank_ordered_dp: bool = False

    def __post_init__(self):
        if (
            type(self.version) is not int
            or self.version != 2
            or self.profile
            not in (
                "lejepa_image",
                "levjepa_video_v1",
                "levjepa_video_v2",
                "levjepa_video_v16",
                "lejepa_temporal",
                "levjepa_temporal",
                "shared_temporal_forecast",
            )
        ):
            raise ValueError("unsupported shared objective profile")
        if (self.epochs is None) == (self.updates is None):
            raise ValueError("choose exactly one epoch or successful-update budget")
        if type(self.muon_source_ranks) is not bool or (
            self.muon_source_ranks and self.profile != "levjepa_video_v16"
        ):
            raise ValueError("source-rank Muon groups require LeVJEPA 1.6")
        if self.profile == "levjepa_video_v16":
            if (
                type(self.updates) is not int
                or type(self.warmup_updates) is not int
                or type(self.decay_updates) is not int
                or min(self.warmup_updates, self.decay_updates) < 1
                or self.warmup_updates + self.decay_updates > self.updates
                or self.distributed_stats is not True
            ):
                raise ValueError(
                    "LeVJEPA 1.6 requires a valid update schedule and distributed statistics"
                )
        elif self.warmup_updates is not None or self.decay_updates is not None:
            raise ValueError("explicit warmup and decay lengths are specific to LeVJEPA 1.6")
        fields = (
            self.layers,
            self.width,
            self.heads,
            self.global_batch,
            self.micro_batch,
            self.projection_width,
            self.projection_hidden,
            self.epochs or self.updates,
            self.patch_size,
            self.frames,
            self.stride,
            self.num_projections,
            self.sigreg_chunk_size,
            self.replay_bytes,
        )
        if any(type(n) is not int or n < 1 for n in fields) or self.width % self.heads:
            raise ValueError("invalid shared model geometry or execution budget")
        if self.precision not in ("fp32", "bf16") or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("invalid shared precision or learning rate")
        if self.tensor_parallel not in (1, 2) or type(self.tensor_parallel) is not int:
            raise ValueError("tensor parallel accepts one or two ranks")
        if type(self.image_fp32_reductions) is not bool or (
            self.image_fp32_reductions
            and (self.profile != "lejepa_image" or self.precision != "bf16")
        ):
            raise ValueError("the image reduction control requires the BF16 image profile")
        if type(self.image_fp32_affines) is not bool or (
            self.image_fp32_affines and not self.image_fp32_reductions
        ):
            raise ValueError("FP32 image affines require the image reduction control")
        if type(self.temporal_fp32_affines) is not bool or (
            self.temporal_fp32_affines
            and (
                self.modality != "temporal"
                or self.precision != "bf16"
                or self.context_parallel != 1
                or self.pipeline_parallel != 1
                or self.shape_batching
            )
        ):
            raise ValueError("FP32 temporal affines require a single-view BF16 tensor profile")
        if type(self.compile_sigreg) is not bool:
            raise ValueError("compile_sigreg must be Boolean")
        if type(self.batch_image_prepass) is not bool or (
            self.batch_image_prepass and (self.modality != "image" or self.shape_batching)
        ):
            raise ValueError("image prepass batching requires a per-view image encoder")
        if type(self.compile_video_rope) is not bool or (
            self.compile_video_rope and self.modality != "video"
        ):
            raise ValueError("compiled video rotary embeddings require a video profile")
        if type(self.view_threads) is not int or not 0 <= self.view_threads <= 16:
            raise ValueError("media view thread count requires an integer in [0,16]")
        if self.view_threads and self.modality == "temporal":
            raise ValueError("parallel view transforms require an image or video profile")
        if type(self.reuse_media_source) is not bool or (
            self.reuse_media_source and self.modality == "temporal"
        ):
            raise ValueError("media source reuse requires an image or video profile")
        if type(self.prefetch_video_views) is not bool or (
            self.prefetch_video_views
            and (
                self.modality != "video"
                or (self.tensor_parallel, self.pipeline_parallel, self.context_parallel)
                != (1, 1, 1)
            )
        ):
            raise ValueError("view prefetch requires a dense video profile")
        if type(self.pack_video_patches) is not bool or (
            self.pack_video_patches and (not self.prefetch_video_views or self.shape_batching)
        ):
            raise ValueError("retained video patch transfer requires single-view video prefetch")
        if type(self.reuse_temporal_features) is not bool or (
            self.reuse_temporal_features and self.modality != "temporal"
        ):
            raise ValueError("view feature reuse requires a temporal profile")
        if type(self.cache_temporal_prefixes) is not bool or (
            self.cache_temporal_prefixes and self.modality != "temporal"
        ):
            raise ValueError("prefix caching requires a temporal profile")
        ordered_video = self.profile in ("levjepa_video_v1", "levjepa_video_v2")
        if (
            type(self.rank_ordered_dp) is not bool
            or type(self.rank_ordered_video_dp) is not bool
            or (self.rank_ordered_video_dp and not ordered_video)
        ):
            raise ValueError("invalid rank-ordered data-parallel option for this profile")
        if self.uses_ordered_dp and (
            not (ordered_video or self.profile in ("lejepa_temporal", "levjepa_temporal"))
            or self.distributed_stats
            or (self.tensor_parallel, self.pipeline_parallel, self.context_parallel) != (1, 1, 1)
        ):
            raise ValueError(
                "rank-ordered DP requires a dense gathered video or temporal objective"
            )
        if type(self.reuse_single_forward) is not bool or (
            self.reuse_single_forward
            and (
                self.modality not in ("temporal", "video")
                or (self.tensor_parallel, self.pipeline_parallel, self.context_parallel)
                != (1, 1, 1)
            )
        ):
            raise ValueError("single-forward readouts require a dense temporal or video profile")
        if self.tensor_parallel == 2 and (
            self.profile
            not in (
                "lejepa_image",
                "lejepa_temporal",
                "levjepa_temporal",
                "shared_temporal_forecast",
                "levjepa_video_v1",
                "levjepa_video_v2",
            )
            or self.precision != "bf16"
            or self.heads % 2
            or (self.profile == "levjepa_video_v2" and int(8 * self.width / 3) % 2)
        ):
            raise ValueError("TP2 scale tests require a divisible BF16 shared-view preset")
        if self.tensor_parallel == 1 and (self.sequence_parallel or self.distributed_optimizer):
            raise ValueError(
                "sequence sharding and synchronous sharded AdamW require the TP2 scale profile"
            )
        if type(self.context_parallel) is not int or self.context_parallel not in (1, 2):
            raise ValueError("context parallel accepts one or two ranks")
        if self.context_communication is not None and (
            self.context_parallel != 2
            or self.context_communication not in ("p2p", "a2a", "all_gather")
            or (self.context_communication == "a2a" and self.heads % self.context_parallel)
        ):
            raise ValueError("context communication requires compatible fixed CP2 attention")
        if type(self.context_fp32_replicated) is not bool or (
            self.context_fp32_replicated
            and (
                self.profile != "lejepa_temporal"
                or self.precision != "bf16"
                or self.tensor_parallel != 1
                or self.pipeline_parallel != 1
            )
        ):
            raise ValueError("FP32 context embeddings require the bidirectional BF16 profile")
        if type(self.context_fp32_projections) is not bool or (
            self.context_fp32_projections and not self.context_fp32_replicated
        ):
            raise ValueError("FP32 context projections require FP32 context embeddings")
        if type(self.context_fp32_attention) is not bool or (
            self.context_fp32_attention
            and (
                not self.context_fp32_projections
                or self.shape_batching
                or (self.context_parallel == 2 and self.context_communication != "all_gather")
            )
        ):
            raise ValueError(
                "FP32 context attention requires single-window FP32 projections and all-gather on CP2"
            )
        if type(self.context_fp32_slots) is not bool or (
            self.context_fp32_slots and not self.context_fp32_attention
        ):
            raise ValueError("FP32 context slot projections require FP32 context attention")
        if type(self.context_fp32_affines) is not bool or (
            self.context_fp32_affines and not self.context_fp32_slots
        ):
            raise ValueError("FP32 context affines require FP32 slot projections")
        if self.context_parallel == 2 and (
            self.profile != "lejepa_temporal"
            or self.tensor_parallel != 1
            or self.precision != "bf16"
            or self.shape_batching
            or self.projector_normalization != "logical_batch"
        ):
            raise ValueError(
                "CP2 requires single-view blocks of the default BF16 bidirectional recipe"
            )
        statistics = StatisticsDomain(self.statistics_domain)
        normalization = ProjectorNormalization(self.projector_normalization)
        if type(self.pipeline_parallel) is not int or self.pipeline_parallel not in (1, 2):
            raise ValueError("pipeline parallel accepts one or two ranks")
        if self.pipeline_parallel == 2 and (
            self.modality != "temporal"
            or self.precision != "bf16"
            or self.tensor_parallel != 1
            or self.context_parallel != 1
            or self.layers % 2
            or self.micro_batch != 1
            or self.shape_batching
            or normalization != ProjectorNormalization.LOGICAL
            or type(self.pipeline_capacity) is not int
            or not 0 < self.pipeline_capacity <= 257
        ):
            raise ValueError(
                "PP2 requires divisible temporal layers, BF16 and one dense sample per forward"
            )
        if (
            statistics == StatisticsDomain.REFERENCE
            or normalization == ProjectorNormalization.LOCAL
        ) and not self.distributed_stats:
            raise ValueError("reference statistics or BN scope requires distributed statistics")
        if self.latent_source not in ("ema_target", "online_detached", "frozen_encoder"):
            raise ValueError("unsupported future latent source")
        if (
            isinstance(self.video_keep, bool)
            or not isinstance(self.video_keep, (float, int))
            or not 0 < self.video_keep <= 1
            or self.video_drop not in ("iid", "per_frame")
            or (self.video_drop == "per_frame" and self.profile != "levjepa_video_v2")
        ):
            raise ValueError("video requires a valid keep fraction and supported dropping mode")
        if (self.latent_source == "frozen_encoder") != (self.latent_encoder_sha256 is not None):
            raise ValueError("only a frozen latent encoder requires an encoder digest")
        if type(self.video_fp32_backbone) is not bool or (
            self.video_fp32_backbone
            and (
                self.profile not in ("levjepa_video_v1", "levjepa_video_v2")
                or self.precision != "bf16"
            )
        ):
            raise ValueError("FP32 video backbone requires a BF16 v1 or v2 profile")
        if self.modality != "temporal" and (
            self.global_size % self.patch_size or self.local_size % self.patch_size
        ):
            raise ValueError("crop size must divide evenly into patches")

    @property
    def uses_ordered_dp(self):
        return self.rank_ordered_dp or self.rank_ordered_video_dp

    @property
    def modality(self):
        if self.profile == "lejepa_image":
            return "image"
        if self.profile.startswith("levjepa_video_"):
            return "video"
        return "temporal"


def _precise_affines(profile):
    return (
        profile.context_fp32_affines
        or profile.temporal_fp32_affines
        or profile.image_fp32_affines
        or profile.video_fp32_backbone
    )


def _projector(profile):
    # BatchNorm cancels this bias during training. Its rounding residual otherwise
    # reaches Adam as a topology-dependent gradient in the precision controls.
    module = nn.Sequential(
        nn.Linear(profile.width, profile.projection_hidden, bias=not _precise_affines(profile)),
        nn.BatchNorm1d(profile.projection_hidden),
        nn.GELU(),
        nn.Linear(profile.projection_hidden, profile.projection_width),
    )
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.is_floating_point():
            mark_keep_in_fp32(tensor)
    return module


def _with_fp32_attention(spec):
    from megatron.core.models.jepa.context import FP32Attention

    attention = spec.submodules.self_attention
    attention = replace(
        attention, submodules=replace(attention.submodules, core_attention=FP32Attention)
    )
    return replace(spec, submodules=replace(spec.submodules, self_attention=attention))


def build_shared_encoder(
    description,
    config,
    pg_collection,
    *,
    shape_batching=False,
    compile_video_rope=False,
    muon_source_ranks=False,
    pre_process=True,
    post_process=True,
):
    """Rebuild a shared backbone from an explicit versioned geometry."""
    mode = description["profile"]
    patch = description["patch_size"]
    if mode == "lejepa_image":
        grid = description["image_size"] // patch
        spec = get_vit_layer_with_transformer_engine_spec()
        fp32_affines = description.get("image_fp32_affines", False)
        if config.tensor_model_parallel_size > 1 or description.get("image_fp32_reductions", False):
            from megatron.core.models.jepa.parallel_te import with_fp32_tensor_reductions

            spec = with_fp32_tensor_reductions(
                spec,
                sequence_norm_in_fp32=True,
                fp32_affines=fp32_affines,
                fp64_sequence_bias=fp32_affines,
            )
        if description.get("image_fp32_attention", False):
            spec = _with_fp32_attention(spec)
        if config.sequence_parallel:
            attention = spec.submodules.self_attention
            spec = replace(
                spec,
                submodules=replace(
                    spec.submodules,
                    self_attention=replace(
                        attention,
                        params={**attention.params, "attn_mask_type": AttnMaskType.padding},
                    ),
                ),
            )
        if fp32_affines:
            spec = TransformerBlockSubmodules(
                layer_specs=[spec] * config.num_layers, layer_norm=FP32OutputLayerNorm
            )
        return JepaImageEncoder(
            config,
            spec,
            patch_size=patch,
            base_grid=(grid, grid),
            pg_collection=pg_collection,
            batch_by_shape=shape_batching,
            fp32_embedding=fp32_affines,
        )
    if mode in ("levjepa_video_v1", "levjepa_video_v2", "levjepa_video_v16"):
        encoder = JepaVideoEncoder(
            config,
            profile="v2" if mode == "levjepa_video_v2" else "v1",
            patch_size=patch,
            pg_collection=pg_collection,
            batch_by_shape=shape_batching,
            fp32_backbone=description.get("video_fp32_backbone", False),
            compile_rope=compile_video_rope,
        )
        if muon_source_ranks:
            # Megatron flattens the reference convolution and stores CLS as [1, D].
            # Both have rank greater than two in the released video encoder.
            encoder.patch.weight.use_muon = False
            encoder.readout.use_muon = False
        return encoder
    if mode not in ("lejepa_temporal", "levjepa_temporal", "shared_temporal_forecast"):
        raise ValueError("unknown shared encoder profile")
    spec = get_bert_layer_with_transformer_engine_spec()
    causal = mode != "lejepa_temporal"
    tensor_fp32 = description.get("temporal_fp32_affines", False)
    if (
        tensor_fp32
        and causal
        and (config.qk_layernorm or config.qk_l2_norm or config.attention_output_gate)
    ):
        raise ValueError("the causal precision control requires ordinary query and key projections")
    fp32_projections = tensor_fp32 or description.get("context_fp32_projections", False)
    fp32_affines = tensor_fp32 or description.get("context_fp32_affines", False)
    if config.tensor_model_parallel_size > 1 or fp32_projections:
        from megatron.core.models.jepa.parallel_te import with_fp32_tensor_reductions

        spec = with_fp32_tensor_reductions(
            spec,
            reduce_input_gradient=causal or fp32_projections,
            fp32_weights=fp32_projections,
            fp32_affines=fp32_affines,
            fp64_sequence_bias=tensor_fp32,
            temporal_causal_qkv=tensor_fp32 and causal,
        )
    if causal:
        attention = spec.submodules.self_attention
        spec = replace(
            spec,
            submodules=replace(
                spec.submodules,
                self_attention=replace(
                    attention, params={**attention.params, "attn_mask_type": AttnMaskType.arbitrary}
                ),
            ),
        )
    if tensor_fp32 or description.get("context_fp32_attention", False):
        spec = _with_fp32_attention(spec)
    if fp32_projections:
        spec = TransformerBlockSubmodules(
            layer_specs=[spec] * config.num_layers, layer_norm=FP32OutputLayerNorm
        )
    features = description["features"]
    registry, normalizer = features["registry"], features["normalizer"]
    return TemporalPrefixEncoder(
        config,
        spec,
        causal=causal,
        batch_views=shape_batching,
        context_fp32_replicated=tensor_fp32 or description.get("context_fp32_replicated", False),
        context_fp32_projections=fp32_projections,
        context_fp32_slots=tensor_fp32 or description.get("context_fp32_slots", False),
        context_fp32_affines=fp32_affines,
        slot_dim=features["slots"] * (4 + 2 * len(registry["flags"])),
        geometry_dim=2 * len(features["period_minutes"])
        + 4
        + int(any("fallback_scale" in v for v in normalizer.values())),
        channels=len(registry["channels"]),
        modalities=len({c["modality_id"] for c in registry["channels"]}),
        pg_collection=pg_collection,
        pre_process=pre_process,
        post_process=post_process,
    )


class SharedTraining(Callback):
    """Own compact replay preflight, sample clocks and dense reader admission."""

    def __init__(self, manifest, profile, *, latent_encoder=None):
        self.manifest, self.profile = manifest, profile
        self.source_version = digest(manifest)
        self.sources = {}
        self._pending_bn = None
        self.audit_dir = None
        self.benchmark = None
        self.reader_pool = None
        self.prefix_cache = (
            lru_cache(maxsize=256)(self._prepare_prefix)
            if profile.cache_temporal_prefixes
            else None
        )
        self.transform_pool = (
            ThreadPoolExecutor(max_workers=profile.view_threads) if profile.view_threads else None
        )
        self.prefetch_pool = (
            ThreadPoolExecutor(max_workers=1) if profile.prefetch_video_views else None
        )
        self._pending_views = None
        self.failures = 0
        p = profile
        if p.modality == "image":
            self.roles = (ViewRole.GLOBAL,) * 2 + (ViewRole.LOCAL,) * 6
            self.sources = {
                split: ImageDataset(manifest, split) for split in ("train", "validation")
            }
        elif p.modality == "video":
            locals_ = {"levjepa_video_v1": 10, "levjepa_video_v2": 4, "levjepa_video_v16": 6}[
                p.profile
            ]
            self.roles = (ViewRole.GLOBAL,) + (ViewRole.LOCAL,) * locals_
            self.sources = {
                split: ClipDataset(
                    manifest,
                    split,
                    frames=p.frames,
                    stride=p.stride,
                    start_step=p.frames if p.prefix_limit else 1,
                    reuse_shard_handle=p.reuse_media_source,
                )
                for split in ("train", "validation")
            }
        else:
            self.temporal = TemporalDataset(manifest, lazy_records=True)
            global_views = 2 if p.profile == "lejepa_temporal" else 1
            self.roles = (ViewRole.GLOBAL,) * global_views + (ViewRole.LOCAL,) * 2
            self.patches = PatchPolicy({c: 4 * MINUTE for c in self.temporal.channels}, 4, 256)
            self.sources = {
                split: [
                    i for i, window in enumerate(self.temporal.windows) if window.split == split
                ]
                for split in ("train", "validation")
            }
            if p.prefix_limit is not None:
                admitted = []
                for index in self.sources["train"]:
                    public = asof_prefix(self.temporal[index], self.temporal.channels, self.patches)
                    if len(public.keys):
                        admitted.append(index)
                    if len(admitted) == p.prefix_limit:
                        break
                self.sources["train"] = admitted
            self.window_indices = {
                split: {self.temporal.windows[i].window_id: i for i in indices}
                for split, indices in self.sources.items()
            }
        self.size = min(len(self.sources["train"]), p.prefix_limit or len(self.sources["train"]))
        if self.size < 1 or not len(self.sources["validation"]):
            raise ValueError("shared training requires owned training and validation inputs")
        self.epoch_attempts = (
            math.ceil(self.size / p.global_batch) if p.epochs or p.prefix_limit else 1000
        )
        self.attempts = p.epochs * self.epoch_attempts if p.epochs else p.updates * 101
        self.program = self._program()
        self.auxiliary = tuple(t for t in self.program.terms if t.spec.head is not None)
        self.coupled = tuple(t for t in self.program.terms if t.spec.head is None)
        self.targets_needed = {t.spec.target for t in self.auxiliary}
        self.target_channels = {"raw_power_5m": 0, "raw_switch_5m": 7, "ema_future_cell_5m": 0}
        self.future_grid = tuple(
            (5 * MINUTE, c)
            for c in sorted(
                {
                    self.target_channels[name]
                    for name in self.targets_needed & self.target_channels.keys()
                }
            )
        )
        self.owns_teacher = any(t.target.source == TargetSource.EMA for t in self.auxiliary)
        uses_frozen = any(t.target.source == TargetSource.FROZEN for t in self.auxiliary)
        if (p.pipeline_parallel == 2 or p.context_parallel == 2) and any(
            t.target.source != TargetSource.RAW for t in self.auxiliary
        ):
            raise ValueError("the fixed temporal scale profiles support live views and raw heads")
        if p.tensor_parallel == 2 and any(
            t.target.source != TargetSource.RAW for t in self.auxiliary
        ):
            raise ValueError("the TP2 scale profiles support live views and raw forecast heads")
        if uses_frozen != (latent_encoder is not None):
            raise ValueError("provide --latent-encoder exactly when using a frozen latent target")
        self.external_payload = (
            encoder_payload(latent_encoder, sha256=p.latent_encoder_sha256) if uses_frozen else None
        )
        if self.external_payload is not None:
            descriptor = self.external_payload["descriptor"]
            if descriptor.get("backbone") != self.backbone() or descriptor["width"] != p.width:
                raise ValueError("frozen target encoder has incompatible input geometry")

    def prefix_inventory(self):
        """List stable identities chosen for a bounded compact run."""
        if self.profile.prefix_limit is None:
            return None
        source = self.sources["train"]
        if self.profile.modality == "temporal":
            return [self.temporal.windows[index].window_id for index in source[: self.size]]
        return [source.key(index) for index in range(self.size)]

    def _latent_target(self, tensor):
        p = self.profile
        return TargetSpec(tensor, TargetSource(p.latent_source), p.latent_encoder_sha256)

    @property
    def local_bn(self):
        return self.profile.projector_normalization == ProjectorNormalization.LOCAL

    def _program(self):
        p = self.profile
        kind, agreement, gaussian = "global_to_all_mse", 1.0, 0.02
        if p.profile.startswith("lejepa_"):
            kind, agreement = "global_center_mse", 0.98
        if p.profile in ("levjepa_video_v2", "levjepa_video_v16"):
            kind, gaussian = "global_to_locals_mse", 0.06
        terms = (
            p.terms
            if p.terms is not None
            else [
                {
                    "name": "agreement",
                    "kind": kind,
                    "version": 1,
                    "input": "projected_views",
                    "weight": agreement,
                },
                {
                    "name": "gaussian",
                    "kind": "sigreg_n",
                    "version": 1,
                    "input": "projected_views",
                    "weight": gaussian,
                    "min_support": 2,
                },
            ]
        )
        outputs = {"projected_views": TensorSpec("projected", (p.projection_width,), "1")}
        heads, targets = {}, {}
        if p.modality == "temporal":
            outputs["prefix_readout"] = TensorSpec("latent", (p.width,), "1")
            power = TensorSpec("scalar", (1,), "kW")
            future = TensorSpec("latent", (p.width,), "1")
            heads = {
                "power_5m": HeadSpec("prefix_readout", power),
                "state_5m": HeadSpec("prefix_readout", future),
            }
            targets = {
                "raw_power_5m": TargetSpec(power, TargetSource.RAW),
                "ema_future_cell_5m": self._latent_target(future),
            }
            switch = self.temporal.channels.get(7)
            if switch is not None and switch.kind == "binary":
                binary = TensorSpec("binary", (1,), "1")
                heads["switch_5m"] = HeadSpec("prefix_readout", binary)
                targets["raw_switch_5m"] = TargetSpec(binary, TargetSource.RAW)
            if p.profile == "shared_temporal_forecast" and p.terms is None:
                terms += [
                    {
                        "name": "forecast_power",
                        "kind": "raw_mse",
                        "version": 1,
                        "input": "prefix_readout",
                        "head": "power_5m",
                        "target": "raw_power_5m",
                        "weight": 0.5,
                    },
                    {
                        "name": "forecast_state",
                        "kind": "latent_mae",
                        "version": 1,
                        "input": "prefix_readout",
                        "head": "state_5m",
                        "target": "ema_future_cell_5m",
                        "weight": 0.25,
                    },
                ]
        if p.modality == "video":
            outputs["prefix_readout"] = TensorSpec("latent", (p.width,), "1")
            rgb = TensorSpec("scalar", (3, 16, 16), "RGB/255")
            future_frame = TensorSpec("latent", (p.width,), "1")
            heads = {
                "rgb_next": HeadSpec("prefix_readout", rgb),
                "latent_frame": HeadSpec("prefix_readout", future_frame),
            }
            targets = {
                "raw_next_frame": TargetSpec(rgb, TargetSource.RAW),
                "ema_next_frame": self._latent_target(future_frame),
            }
        program = compile_objectives(
            {
                "version": 2,
                "profile": p.profile,
                "statistics_domain": p.statistics_domain,
                "projector_normalization": p.projector_normalization,
                "terms": terms,
                "model": {"projector_width": p.projection_width, "directions": p.num_projections},
            },
            adapter_capabilities=AdapterCapabilities(p.modality, outputs, heads, targets),
            factories={
                **additive_definitions(),
                **statistic_definitions(
                    sigreg_chunk_size=p.sigreg_chunk_size, compile_sigreg=p.compile_sigreg
                ),
            },
        )
        if p.profile == "levjepa_video_v16" and program.heads:
            raise ValueError("LeVJEPA 1.6 does not support conditional forecast heads with Muon")
        return program

    def backbone(self):
        """Serialize only the geometry and normalization needed to rebuild the encoder."""
        p = self.profile
        description = {
            "profile": p.profile,
            "patch_size": p.patch_size,
            "image_size": p.global_size,
        }
        if p.image_fp32_reductions:
            description["image_fp32_reductions"] = True
            description["image_fp32_attention"] = True
        if p.image_fp32_affines:
            description["image_fp32_affines"] = True
        if p.video_fp32_backbone:
            description["video_fp32_backbone"] = True
        if p.temporal_fp32_affines:
            description["temporal_fp32_affines"] = True
        if p.context_fp32_replicated:
            description["context_fp32_replicated"] = True
        if p.context_fp32_projections:
            description["context_fp32_projections"] = True
        if p.context_fp32_attention:
            description["context_fp32_attention"] = True
        if p.context_fp32_slots:
            description["context_fp32_slots"] = True
        if p.context_fp32_affines:
            description["context_fp32_affines"] = True
        if p.modality == "temporal":
            ds = self.temporal
            description["features"] = {
                "registry": ds.registry,
                "normalizer": ds.normalizer,
                "cell_minutes": 4,
                "slots": 4,
                "period_minutes": [1, 4, 16, 64],
            }
        return description

    def model_provider(self, *, config, pg_collection, pre_process=True, post_process=True, **_):
        p = self.profile

        def online():
            return build_shared_encoder(
                self.backbone(),
                config,
                pg_collection,
                shape_batching=p.shape_batching,
                compile_video_rope=p.compile_video_rope,
                muon_source_ranks=p.muon_source_ranks,
                pre_process=pre_process,
                post_process=post_process,
            )

        average = {
            "levjepa_video_v1": EvaluationAverage(0.9999, 32),
            "levjepa_video_v2": EvaluationAverage(0.9998),
            "levjepa_video_v16": EvaluationAverage(0.99),
        }.get(p.profile)
        options = dict(
            pg_collection=pg_collection,
            roles=self.roles,
            projector_factory=lambda: _projector(p),
            projection_width=p.projection_width,
            readout_width=p.width,
            head_factories={
                "rgb_next": lambda: FixedQueryForecastHead(p.width, (3, 16, 16)),
                "latent_frame": lambda: FixedQueryForecastHead(p.width, (p.width,)),
                "power_5m": lambda: OriginForecastHead(
                    p.width,
                    channels=(0,),
                    embedding_width=8,
                    horizon_unit=MINUTE,
                    output_shape=(1,),
                ),
                "switch_5m": lambda: OriginForecastHead(
                    p.width,
                    channels=(7,),
                    embedding_width=8,
                    horizon_unit=MINUTE,
                    output_shape=(1,),
                ),
                "state_5m": lambda: OriginForecastHead(
                    p.width,
                    channels=(0,),
                    embedding_width=8,
                    horizon_unit=MINUTE,
                    output_shape=(p.width,),
                ),
            },
            evaluation_average=average,
        )
        if p.pipeline_parallel == 2:
            learner = PipelineSharedLearner(
                config, self.program, online, capacity=p.pipeline_capacity, **options
            )
        else:
            learner = build_learner(config, self.program, encoder_factory=online, **options)
        if (
            _precise_affines(p)
            and not self.auxiliary
            and self.program.inputs == ("projected_views",)
        ):
            # The affine bias shifts every readout by the same vector. Projector BN
            # removes the shift, so its exact gradient under the shared loss is zero.
            norm = (
                learner.online.norm
                if p.video_fp32_backbone
                else learner.online.block.final_layernorm
            )
            if hasattr(norm, "bias") and norm.bias is not None:
                norm.bias.requires_grad_(False)
        if self.owns_teacher:
            learner.forecast_ema = online().float().requires_grad_(False).eval()
            for tensor in (*learner.forecast_ema.parameters(), *learner.forecast_ema.buffers()):
                if tensor.is_floating_point():
                    mark_keep_in_fp32(tensor)
        learner.register_buffer("accepted_updates", torch.tensor(0, dtype=torch.int64))
        learner.register_buffer("unproductive_steps", torch.tensor(0, dtype=torch.int64))
        if learner.heads:
            learner.register_buffer(
                "head_successful_updates", torch.zeros(len(self.program.heads), dtype=torch.int64)
            )
        if self.local_bn and learner.projector is not None:
            for name, value in learner.projector[1].named_buffers():
                state = value.expand((pg_collection.dp.size(), *value.shape)).clone()
                if state.is_floating_point():
                    mark_keep_in_fp32(state)
                learner.register_buffer(f"projector_lanes_{name}", state)
        return learner

    def on_data_init_start(self, context):
        self.state = context.train_state
        self.model = unwrap_model(context.model[0])
        groups = self.model.pg_collection
        self.group = groups.dp
        self.context_group = groups.cp if groups.cp.size() > 1 else None
        self.pipeline_group = groups.pp if groups.pp.size() > 1 else None
        self.tensor_group = groups.tp if groups.tp.size() > 1 else None
        if self.pipeline_group is not None:
            self.reader_owner = self.pipeline_group.rank() == 0
            self.loss_owner = not self.reader_owner
        else:
            self.loss_owner = self.context_group is None or self.context_group.rank() == 0
            self.reader_owner = self.loss_owner
        if self.tensor_group is not None:
            self.reader_owner = self.tensor_group.rank() == 0
        self.audit_owner = self.loss_owner and (
            self.tensor_group is None or self.tensor_group.rank() == 0
        )
        self.reader_group = self.context_group or self.pipeline_group or self.tensor_group
        self.loss_group = self.group if self.context_group is None else groups.dp_cp
        self.io_group = (
            dist.group.WORLD
            if self.pipeline_group is not None or self.tensor_group is not None
            else self.loss_group
        )
        self.device = next(self.model.parameters()).device
        self.model.initialize_from_online()
        if self.local_bn:
            self._set_bn_lane(self.group.rank())
        if self.external_payload is not None:
            external, _ = restore_encoder(self.external_payload, groups=self.model.pg_collection)
            self.external_encoder = external.to(self.device).requires_grad_(False).eval()
            self.external_payload = None
        if self.owns_teacher and int(self.model.accepted_updates) == 0:
            copy_ema_state(self.model.online, self.model.forecast_ema, 0)
        if self.auxiliary and (self.pipeline_group is None or self.loss_owner):
            shared_updates = (
                self.model.accepted_updates if self.profile.distributed_optimizer else None
            )
            self.head_clock = ConditionalAdamWHeads(
                context.optimizer.optimizer,
                self.program.heads,
                self.model.head_successful_updates,
                shared_updates=shared_updates,
            )

    def _set_bn_lane(self, lane):
        if self.model.projector is not None:
            for name, value in self.model.projector[1].named_buffers():
                value.copy_(getattr(self.model, f"projector_lanes_{name}")[lane])

    def _save_bn_lanes(self):
        for name, value in self.model.projector[1].named_buffers():
            lanes = getattr(self.model, f"projector_lanes_{name}")
            dist.all_gather_into_tensor(lanes.flatten(), value.flatten(), group=self.group)

    def _lr(self, attempt, accepted):
        p = self.profile
        if p.profile == "lejepa_image":
            warm = 10 * self.epoch_attempts
            if attempt < warm:
                return p.lr * attempt / warm
            fraction = (attempt - warm) / max(1, self.attempts - warm)
            return 5e-7 + (p.lr - 5e-7) * (1 + math.cos(math.pi * fraction)) / 2
        if p.profile.endswith("v1"):
            return p.lr * (0.25 + 0.75 * min(1, accepted / 1200))
        if p.profile.endswith("v2"):
            if accepted < 5000:
                return p.lr * (0.25 + 0.75 * accepted / 5000)
            decay_start = p.updates * 0.9
            return p.lr * (
                1 - math.sqrt(max(0, (accepted - decay_start) / (p.updates - decay_start)))
            )
        if p.profile == "levjepa_video_v16":
            if accepted < p.warmup_updates:
                return p.lr * (0.25 + 0.75 * accepted / p.warmup_updates)
            return p.lr * max(0, min(1, (p.updates - accepted) / p.decay_updates))
        return p.lr

    def on_train_step_start(self, context):
        lr = self._lr(context.train_state.iteration, int(self.model.accepted_updates))
        for group in context.optimizer.param_groups:
            group["lr"] = lr
        if self.audit_dir is not None and self.audit_owner:
            self._trace["optimizer_lr"] = lr

    def on_train_step_end(self, context):
        if context.skipped_iter:
            if self._pending_bn is not None:
                for name, buffer in self.model.projector.named_buffers():
                    buffer.copy_(self._pending_bn[name])
            self.model.unproductive_steps.add_(1)
            if self.model.unproductive_steps.item() >= 100:
                raise RuntimeError(
                    "shared profile stalled at 100 consecutive unsupported/overflowed attempts"
                )
        else:
            self.model.accepted_updates.add_(1)
            self.model.unproductive_steps.zero_()
            self.model.update_after_success()
            if self.owns_teacher:
                copy_ema_state(self.model.online, self.model.forecast_ema, 0.99)
            if self.local_bn and self._pending_bn is not None:
                self._save_bn_lanes()
        if self.context_group is not None and self.model.projector is not None:
            # Only the context owner finalizes the coupled projector statistics.
            for buffer in self.model.projector.buffers():
                dist.broadcast(buffer, group_src=0, group=self.context_group)
        self._pending_bn = None
        if self.benchmark is not None:
            self.benchmark.record(
                context, context.train_state.iteration, self._work, self._trace, self._model_flops
            )
            self._model_flops = None
        if self.audit_dir is not None and self.audit_owner:
            path = self.audit_dir / f"rank-{self.group.rank()}.jsonl"
            with path.open("a") as stream:
                stream.write(json.dumps({**self._trace, "skipped": context.skipped_iter}) + "\n")

    def _prepare_prefix(self, index):
        dataset = self.temporal
        return prepare_prefix(
            dataset[index], dataset.channels, dataset.normalizer, self.patches, PERIODS_US
        )

    def _sample(self, split, i, epoch, draw, record=None, *, device=None):
        p, source = self.profile, self.sources[split]
        device = self.device if device is None else device
        queries = ()
        if p.modality == "image":
            key, image, _ = source[i] if record is None else record
            sample = SampleKey("images", source.version, split, key, key, key, 0, 1, 1, draw)
            views = image_views(
                image,
                sample,
                seed=p.seed,
                epoch=epoch,
                global_size=p.global_size,
                local_size=p.local_size,
                patch_size=p.patch_size,
                reuse_source=p.shape_batching or p.reuse_media_source,
            )
        elif p.modality == "video":
            (episode, start), frames, _ = source[i] if record is None else record
            stop = start + (p.frames - 1) * p.stride + 1
            sample = SampleKey(
                "video",
                source.version,
                split,
                episode,
                episode,
                str(start),
                start,
                stop,
                stop - 1,
                draw,
            )
            views = video_views(
                frames,
                sample,
                profile=p.profile.removeprefix("levjepa_video_"),
                seed=p.seed,
                epoch=epoch,
                global_size=p.global_size,
                local_size=p.local_size,
                local_views=len(self.roles) - 1,
                patch_size=p.patch_size,
                keep=p.video_keep,
                per_frame=p.video_drop == "per_frame",
                reuse_source=p.shape_batching or p.reuse_media_source,
                pack_patches=p.pack_video_patches,
            )
            if self.auxiliary:
                queries = (next_video_query(sample, start=start, frames=p.frames, stride=p.stride),)
        else:
            ds = self.temporal
            prepared = None
            if record is None and self.prefix_cache is not None:
                prepared = self.prefix_cache(source[i])
                batch = prepared.batch
            else:
                batch = ds[source[i]] if record is None else record
            sample = SampleKey.from_temporal_window(batch.window, self.source_version, draw=draw)
            public = temporal_views(
                batch,
                sample,
                ds.channels,
                ds.normalizer,
                self.patches,
                PERIODS_US,
                seed=p.seed,
                epoch=epoch,
                global_keep=(0.8, 0.8) if p.profile == "lejepa_temporal" else (1,),
                local_keep=(0.5, 0.5),
                causal=p.profile != "lejepa_temporal",
                future=self.future_grid,
                device=device,
                reuse_features=p.reuse_temporal_features,
                prepared_prefix=prepared,
            )
            return sample, public.views, public.queries
        return (
            sample,
            tuple(replace(view, payload=view.payload.to(device)) for view in views),
            queries,
        )

    def _microbatch(self, split, indices, epoch, draw_start, *, device=None):
        samples, views, queries = [], [], []
        payloads = (None,) * len(indices)
        if self.reader_pool is not None:
            p = self.profile
            ids = [self.sources[split][i] if p.modality == "temporal" else i for i, _ in indices]
            extra = (
                {
                    "frames": p.frames,
                    "stride": p.stride,
                    "start_step": p.frames if p.prefix_limit else 1,
                    "reuse_shard_handle": p.reuse_media_source,
                }
                if p.modality == "video"
                else {}
            )
            payloads = self.reader_pool.read(p.modality, self.manifest, split, ids, **extra)
        pool = self.transform_pool
        destination = self.device if device is None else device

        def expand(entry):
            (index, draw), payload = entry
            return self._sample(
                split,
                index,
                epoch,
                draw_start + draw,
                record=payload,
                device=destination if pool is None else "cpu",
            )

        scheduled = zip(indices, payloads, strict=True)
        results = map(expand, scheduled) if pool is None else pool.map(expand, scheduled)
        for sample, group, grid in results:
            if pool is not None:
                group = tuple(replace(view, payload=view.payload.to(destination)) for view in group)
            samples.append(sample)
            views.extend(group)
            queries.extend(grid)
        return PublicViews(tuple(samples), tuple(views), tuple(queries))

    def _share_batches(self, batches, records):
        group = self.reader_group
        if group is None:
            return batches, records
        payload = [(batches, records)]
        dist.broadcast_object_list(payload, group_src=0, group=group, device=self.device)
        batches, records = payload[0]

        def transfer(view):
            payload = view.payload
            moved = (
                replace(payload, encoded=payload.encoded.to(self.device))
                if isinstance(payload, PrefixInput)
                else payload.to(self.device)
            )
            return replace(view, payload=moved)

        batches = [
            replace(batch, views=tuple(transfer(view) for view in batch.views)) for batch in batches
        ]
        return batches, records

    def _pipeline_pass(self, batch):
        group = self.pipeline_group
        peer = dist.get_global_rank(group, 1 - group.rank())
        if self.reader_owner:
            activation = self.model.encode_stage(batch)
            dist.send(activation.contiguous(), dst=peer, group=group)
            return None
        shape = (sum(self.model.transport.capacities), 1, self.profile.width)
        activation = torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        dist.recv(activation, src=peer, group=group)
        return self.model.finish_stage(batch, activation)

    def _targets(self, batch, split):
        if not self.auxiliary:
            return {}
        if self.profile.modality == "video":
            return self._video_targets(batch, split)
        ds = self.temporal
        cutoff = ds.splits["intervals"][split][1]
        channel = ds.channels[0]
        scale = ds.normalizer["0"]
        scalar_specs = {
            0: ("raw_power_5m", ScalarTarget(0, 0, channel.unit, scale["mean"], scale["scale"])),
            7: ("raw_switch_5m", ScalarTarget(7, 0, "1")),
        }
        by_window = self.window_indices[split]
        observed_prefix = {
            view.key.sample for view in batch.views if view.key.ordinal == 0 and view.valid
        }
        records = {}
        for query in batch.queries:
            if query.sample not in observed_prefix:
                continue
            index = by_window[query.sample.window]
            interval = latent_interval(query, duration=4 * MINUTE, split_end=cutoff)
            requested = query.sample.origin + query.horizon
            raw_name, raw_spec = scalar_specs[query.coordinate[0]]
            uses_raw = raw_name in self.targets_needed
            uses_latent = query.coordinate == (0,) and "ema_future_cell_5m" in self.targets_needed
            stop = query.sample.stop
            if uses_raw and requested < cutoff:
                stop = max(stop, requested + 1)
            if uses_latent and interval is not None:
                stop = max(stop, interval[1])
            evidence = ds.read_window(index, evidence_end_us=stop)
            raw = (
                scalar_supervision(query, evidence.events, raw_spec, split_end=cutoff)
                if uses_raw
                else None
            )
            target = None
            if uses_latent and interval is not None:
                lo, hi = interval
                events = evidence.events
                keep = (
                    (events.event_time_us >= lo)
                    & (events.event_time_us < hi)
                    & (events.channel_id == 0)
                    & events.observed
                    & events.available_time_known
                    & (events.available_time_us < cutoff)
                )
                if keep.any():
                    window = replace(evidence.window, a_us=lo, b_us=hi, origin_us=hi)
                    selected = TemporalBatch(window, events.select(keep))
                    patches = index_patches(selected.events, window, self.patches)
                    features = materialize(
                        selected,
                        patches,
                        ds.channels,
                        ds.normalizer,
                        self.patches,
                        PERIODS_US,
                        history_gaps=False,
                    )
                    ticks = tuple(
                        map(int, prefix_visibility(patches, selected.events, ds.channels))
                    )
                    target = PublicView(
                        ViewKey(query.sample, 0, ViewRole.GLOBAL, "target_only"),
                        tuple(tuple(map(int, row)) for row in patches.keys),
                        PrefixInput(
                            EncodedViewInput.from_numpy(features, self.device), ticks, cutoff
                        ),
                    )
            records[query] = (raw, target)
        return records

    def _video_targets(self, batch, split):
        source = self.sources[split]
        p = self.profile
        result = {}
        for query in batch.queries:
            episode, ordinal = query.sample.entity, query.coordinate[0]
            raw = (
                raw_frame_supervision(query, source, episode)
                if "raw_next_frame" in self.targets_needed
                else None
            )
            view = None
            start, stop = source.episodes[episode]["splits"][split]
            if "ema_next_frame" in self.targets_needed and start <= ordinal < stop:
                pixels, _ = source.read(episode, ordinal, frames=1)
                rgb = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(self.device).float() / 255
                rgb = F.interpolate(
                    rgb,
                    size=(p.global_size, p.global_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                rgb = (rgb - rgb.new_tensor(MEAN)[None, :, None, None]) / rgb.new_tensor(STD)[
                    None, :, None, None
                ]
                n = (p.global_size // p.patch_size) ** 2
                view = PublicView(
                    ViewKey(query.sample, 0, ViewRole.GLOBAL, "target_next_frame"),
                    tuple((i,) for i in range(n)),
                    rgb,
                )
            result[query] = (raw, view)
        return result

    def _aux_losses(self, encoded, batch, records):
        readouts = {
            key.sample: item.readout
            for key, item in zip(encoded.keys, encoded.outputs, strict=True)
            if key.ordinal == 0
        }
        output = {}
        for resolved in self.auxiliary:
            spec = resolved.spec
            term = self.model.terms[spec.name]
            head = self.model.heads[spec.head]
            queries = tuple(
                query
                for query in batch.queries
                if self._owns_query(query) and self._matches_target(spec.target, query)
            )
            prediction = head(readouts, queries)
            if resolved.target.source == TargetSource.RAW:
                labels = [records[key][0] for key in prediction.keys]
                values = (
                    torch.cat([y.values for y in labels]).to(self.device)
                    if labels
                    else prediction.values.detach()
                )
                valid = (
                    torch.cat([y.element_validity() for y in labels]).to(self.device)
                    if labels
                    else torch.zeros_like(prediction.values, dtype=torch.bool)
                )
                delivered = prediction.values
                if spec.kind == "raw_mae" and spec.target == "raw_power_5m":
                    scale = self.temporal.normalizer["0"]["scale"]
                    delivered, values = delivered * scale, values * scale
                output[spec.name] = term.additive(delivered, values, valid)
            else:
                if resolved.target.source == TargetSource.EMA:
                    source = self.model.forecast_ema
                elif resolved.target.source == TargetSource.FROZEN:
                    source = self.external_encoder
                else:
                    source = self.model.online
                rows, targets = [], []
                for index, key in enumerate(prediction.keys):
                    evidence = records[key][1]
                    if evidence is not None:
                        value = detached_encoding(source, evidence)
                        rows.append(index)
                        target = (
                            value.readout
                            if self.profile.modality == "video"
                            else value.tokens.mean(0)
                        )
                        targets.append(target.float())
                pred_rows = torch.tensor(rows, device=self.device, dtype=torch.int64)
                target_rows = torch.arange(len(rows), device=self.device)
                labels = torch.stack(targets) if targets else prediction.values.detach()[:0]
                output[spec.name] = term.additive(
                    prediction.values, labels, (pred_rows, target_rows, target_rows)
                )
        return output

    def _owns_query(self, query):
        group = self.context_group
        return group is None or query.sample.draw % group.size() == group.rank()

    def _matches_target(self, target, query):
        channel = self.target_channels.get(target)
        return channel is None or query.coordinate == (channel,)

    def _gather(self, cached):
        local = torch.cat(cached)
        lanes, rank = self.group.size(), self.group.rank()
        count = torch.tensor(len(local), device=self.device, dtype=torch.int64)
        counts = [torch.empty_like(count) for _ in range(lanes)]
        dist.all_gather(counts, count, group=self.group)
        sizes = [int(n) for n in counts]
        max_rows = max(sizes)
        footprint = lanes * max_rows * math.prod(local.shape[1:]) * local.element_size()
        if footprint > self.profile.replay_bytes:
            raise ValueError(f"gathered compact readouts require {footprint} bytes")
        if max_rows == 0:
            # The local slot is replaced by the live autograd leaf during replay.
            return tuple(None if i == rank else local for i in range(lanes))
        padded = local.new_zeros((max_rows, *local.shape[1:]))
        padded[: len(local)] = local
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded, group=self.group)
        return tuple(
            None if i == rank else x[:n]
            for i, (x, n) in enumerate(zip(gathered, sizes, strict=True))
        )

    def _objective(self, values, coefficients, *, seed, microbatches=None):
        model = self.model
        views = GroupedReadouts(values.float(), self.roles)
        distributed = self.profile.distributed_stats
        reference = (
            microbatches is not None
            and self.profile.statistics_domain == StatisticsDomain.REFERENCE
        )
        if self.local_bn and microbatches is not None:
            parts = tuple(
                model.project_views(GroupedReadouts(part, self.roles))
                for part in views.values.split(microbatches)
            )
        else:
            projected = (
                project_global(model.projector, views, self.group)
                if distributed
                else model.project_views(views)
            )
            parts = (
                tuple(
                    GroupedReadouts(part, self.roles)
                    for part in projected.values.split(microbatches)
                )
                if reference
                else (projected,)
            )
        if not reference and len(parts) > 1:
            parts = (GroupedReadouts(torch.cat([part.values for part in parts]), self.roles),)
        total = sum(part.values.reshape(-1)[:0].sum() for part in parts)
        reports, supports = {}, []
        for resolved in self.coupled:
            spec, definition = resolved.spec, resolved.definition
            weight = coefficients[spec.name]
            if weight == 0:
                reports[spec.name] = torch.zeros(2, device=self.device, dtype=torch.float64)
                continue
            term = model.terms[spec.name]
            if definition.reduction == Reduction.ADDITIVE:
                results = [term.additive(part) for part in parts]
                result = type(results[0])(
                    sum(row.total for row in results), sum(row.count for row in results)
                )
                result = reduce_additive(result, self.group) if distributed else result
                numerator, count = result.total, result.count
            else:
                scalars = []
                for domain, part in enumerate(parts):
                    kwargs = {}
                    if spec.kind.startswith("sigreg_"):
                        projection_seed = seed + len(reports) + domain * 1_000_003
                        group = self.group
                        if self.profile.profile == "levjepa_video_v16":
                            # Draw locally, then combine the ECF sums before applying the penalty.
                            projection_seed += group.rank() * 1_000_000_007
                            group = None
                        kwargs["directions"] = sample_directions(
                            self.profile.projection_width,
                            self.profile.num_projections,
                            seed=projection_seed,
                            device=self.device,
                            group=group,
                        )
                    statistics = term.statistics(part, **kwargs)
                    if distributed:
                        statistics = reduce_statistics(statistics, self.group)
                    scalars.append(term.finalize(statistics))
                numerator = sum(scalar.value for scalar in scalars)
                count = sum((scalar.supported_views > 0).long() for scalar in scalars)
            supported = (
                count >= spec.min_support
                if definition.reduction == Reduction.ADDITIVE
                else count > 0
            )
            ratio = numerator / count.clamp_min(1)
            total = total + torch.where(supported & (weight > 0), ratio * weight, 0)
            reports[spec.name] = torch.stack((numerator.detach().double(), count))
            supports.append(supported & (weight > 0))
        return total, reports, any(bool(s) for s in supports)

    def _training_schedule(self, attempt):
        p = self.profile
        epoch, within = divmod(attempt, self.epoch_attempts)
        rng = torch.Generator().manual_seed(
            p.seed + (epoch if p.epochs or p.prefix_limit else attempt)
        )
        if p.epochs or p.prefix_limit:
            order = torch.randperm(self.size, generator=rng).tolist()
            ids = order[within * p.global_batch : (within + 1) * p.global_batch]
        else:
            ids = torch.randint(self.size, (p.global_batch,), generator=rng).tolist()
        rows = list(enumerate(ids))
        if p.uses_ordered_dp:
            # Retain the single-replica microbatch boundaries, including a short final batch.
            capacity = p.global_batch // self.group.size()
            start = self.group.rank() * capacity
            return epoch, rows[start : start + capacity]
        return epoch, rows[self.group.rank() :: self.group.size()]

    def _training_batches(self, attempt, epoch, local, micro, device):
        p = self.profile
        return [
            self._microbatch(
                "train",
                [
                    (i, position)
                    for position, i in local[m * p.micro_batch : (m + 1) * p.micro_batch]
                ],
                epoch,
                attempt * p.global_batch,
                device=device,
            )
            for m in range(micro)
        ]

    def _prefetched_training_batches(self, attempt, epoch, local, micro):
        if self._pending_views is None:
            batches = self._training_batches(attempt, epoch, local, micro, "cpu")
        else:
            pending_attempt, pending = self._pending_views
            self._pending_views = None
            if pending_attempt != attempt:
                pending.cancel()
                pending = self.prefetch_pool.submit(
                    self._training_batches, attempt, epoch, local, micro, "cpu"
                )
            batches = pending.result()
        batches = [
            replace(
                batch,
                views=tuple(
                    replace(view, payload=view.payload.to(self.device)) for view in batch.views
                ),
            )
            for batch in batches
        ]
        limit = self.attempts
        if self.benchmark is not None:
            limit = self.benchmark.warmup + self.benchmark.measured
        next_attempt = attempt + 1
        if next_attempt < limit:
            next_epoch, next_local = self._training_schedule(next_attempt)
            # Only the public crop and mask work runs ahead, entirely on the host.
            pending = self.prefetch_pool.submit(
                self._training_batches, next_attempt, next_epoch, next_local, micro, "cpu"
            )
            self._pending_views = next_attempt, pending
        return batches

    def next_train_iterator(self, attempt, _):
        p, model = self.profile, self.model
        accepted = int(model.accepted_updates)
        epoch, local = self._training_schedule(attempt)
        micro = p.global_batch // (self.group.size() * p.micro_batch)

        def read():
            if not self.reader_owner:
                return None, None
            if self.prefetch_pool is not None:
                batches = self._prefetched_training_batches(attempt, epoch, local, micro)
            else:
                batches = self._training_batches(
                    attempt,
                    epoch,
                    local,
                    micro,
                    "cpu" if self.reader_group is not None else self.device,
                )
            if self.pipeline_group is not None:
                for batch in batches:
                    model.validate_batch(batch)
            return batches, [self._targets(batch, "train") for batch in batches]

        def admit_inputs():
            return self._share_batches(*synchronized_preflight(read, self.io_group, self.device))

        batches, evidence = (
            admit_inputs() if self.benchmark is None else self.benchmark.read_inputs(admit_inputs)
        )
        if (self.audit_dir is not None and self.audit_owner) or self.benchmark is not None:
            identities = repr(
                [[(view.key, view.token_ids) for view in batch.views] for batch in batches]
            )
            self._trace = {
                "attempt": attempt,
                "epoch": epoch,
                "direction_seed": p.seed + accepted * 1009,
                "view_digest": hashlib.sha256(identities.encode()).hexdigest(),
            }
        local_counts = {
            term.spec.name: sum(
                (
                    int(raw.element_validity().sum())
                    if term.target.source == TargetSource.RAW
                    else int(latent is not None)
                )
                for batch in evidence
                for query, (raw, latent) in batch.items()
                if self._owns_query(query) and self._matches_target(term.spec.target, query)
            )
            for term in self.auxiliary
        }
        if self.benchmark is not None:
            self._model_flops = partial(
                shared_model_flops,
                batches,
                evidence,
                p,
                self.roles,
                video_window=getattr(model.online, "window", None),
                heads=model.heads,
            )
            self._work = (
                len(local),
                sum(len(view.token_ids) for batch in batches for view in batch.views),
                sum(local_counts.values()),
                shared_projection_flops(batches, p, self.roles),
            )
        plan = CountedStep.preflight(
            self.program,
            local_counts=local_counts,
            local_windows=len(local) if self.loss_owner else 0,
            successful_updates=accepted,
            group=self.loss_group,
            device=self.device,
            coupled_names=tuple(t.spec.name for t in self.coupled),
        )
        if self.auxiliary and (self.pipeline_group is None or self.loss_owner):
            self.head_clock.active = {
                term.head
                for term, denominator in zip(plan.additive_terms, plan.denominators, strict=True)
                if int(denominator) >= term.min_support and plan.coefficients[term.name] > 0
            }

        def without_coupling():
            reports = {
                t.spec.name: torch.zeros(2, device=self.device, dtype=torch.float64)
                for t in self.coupled
            }
            result = torch.zeros((), device=self.device), reports, False
            return RerunDataIterator(
                iter((batch, evidence[i], plan, None, i, result) for i, batch in enumerate(batches))
            )

        if not any(plan.coefficients[t.spec.name] > 0 for t in self.coupled):
            return without_coupling()
        if p.reuse_single_forward:
            (batch,) = batches
            (records,) = evidence
            step = (batch, records, plan, PendingReadoutReplay(), 0, None)
            return RerunDataIterator(iter((step,)))
        tracker = get_cuda_rng_tracker()
        rng_state, tracked_state = torch.cuda.get_rng_state(self.device), tracker.get_states()
        with torch.no_grad():
            try:
                if self.pipeline_group is None:
                    encode_options = (
                        {"encode_batch": model.online.encode_by_shape}
                        if p.batch_image_prepass
                        else {}
                    )
                    cached = tuple(
                        model.readouts(model.encode_views(batch, **encode_options)).values
                        for batch in batches
                    )
                else:
                    encoded = tuple(self._pipeline_pass(batch) for batch in batches)
                    cached = (
                        tuple(model.readouts(rows).values for rows in encoded)
                        if self.loss_owner
                        else ()
                    )
            finally:
                torch.cuda.set_rng_state(rng_state, self.device)
                tracker.set_states(tracked_state)
        if not self.loss_owner:
            return without_coupling()

        replay, result = self._readout_replay(cached, plan, accepted)
        return RerunDataIterator(
            iter((batch, evidence[i], plan, replay, i, result) for i, batch in enumerate(batches))
        )

    def _readout_replay(self, cached, plan, accepted):
        p, model = self.profile, self.model

        def verify_replay_size():
            footprint = sum(value.nbytes for value in cached)
            if footprint > p.replay_bytes:
                raise ValueError(f"local compact readouts require {footprint} bytes")

        synchronized_preflight(verify_replay_size, self.group, self.device)
        lanes = self._gather(cached) if not p.distributed_stats else None
        self._pending_bn = {n: x.clone() for n, x in model.projector.named_buffers()}
        result = []

        def objective(leaves):
            local = torch.cat(leaves)
            all_values = (
                local if lanes is None else torch.cat([local if x is None else x for x in lanes])
            )
            value, reports, supported = self._objective(
                all_values,
                plan.coefficients,
                seed=p.seed + accepted * 1009,
                microbatches=tuple(map(len, leaves)) if lanes is None else None,
            )
            result.append((value.detach(), reports, supported))
            return value

        replay = ReadoutReplay.differentiate(
            cached, model.projector.parameters(), objective, max_bytes=p.replay_bytes
        )
        if lanes is not None and p.uses_ordered_dp:
            # Each replica differentiated the complete projector. Contribute it once.
            if self.group.rank() != 0:
                replay = replace(
                    replay,
                    parameter_gradients=tuple(
                        (parameter, torch.zeros_like(grad) if grad is not None else None)
                        for parameter, grad in replay.parameter_gradients
                    ),
                )
        elif lanes is not None:
            # Every replica evaluated the same union for projector parameters.
            replay = replace(
                replay,
                parameter_gradients=tuple(
                    (parameter, grad / self.group.size() if grad is not None else None)
                    for parameter, grad in replay.parameter_gradients
                ),
            )
        return replay, result[0]

    def forward_step(self, iterator, model):
        batch, evidence, plan, replay, index, result = next(iterator)
        if self.pipeline_group is not None and not self.loss_owner:
            return model(batch, project=False), None
        encoded, _ = model(batch, project=False)
        rows = self.model.readouts(encoded).values
        if isinstance(replay, PendingReadoutReplay):
            if replay.step is None:
                with torch.autocast(device_type=self.device.type, enabled=False):
                    replay.step = self._readout_replay(
                        (rows.detach(),), plan, int(self.model.accepted_updates)
                    )
            replay, result = replay.step
        value, reports, supported = result
        surrogate = (
            replay.surrogate(index, rows, include_parameters=index == 0)
            if replay is not None
            else rows.reshape(-1)[:0].sum()
        )
        if self.pipeline_group is not None:
            surrogate = surrogate + self.model.incoming.reshape(-1)[:0].sum()

        def loss(output):
            total, count, metrics = plan.transport(
                output,
                additive=self._aux_losses(encoded, batch, evidence),
                local_windows=batch.real_count if self.loss_owner else 0,
                coupled=output,
                coupled_value=value,
                coupled_supported=supported,
                report_step=index == 0,
            )
            if self.context_group is not None:
                # The trainer reduces the sample cursor over DP, and the transport count over DP x CP.
                metrics["_samples_seen"] = torch.as_tensor(batch.real_count, device=self.device)
            for name, report in reports.items():
                metrics[name] = report if plan.owner and index == 0 else torch.zeros_like(report)
            return total, count, metrics

        return surrogate, loss

    @torch.no_grad()
    def run_eval(self, *, prefix, iteration, **_):
        """Reduce per-term additive totals and supported fixed-batch statistics."""
        model, group, p = self.model, self.group, self.profile
        encode_options = {"encoder": model.eval_ema} if p.profile == "levjepa_video_v16" else {}
        was_training = model.training
        model.eval()
        if self.local_bn:
            self._set_bn_lane(0)
        terms = self.program.terms
        coefficients = {t.spec.name: t.spec.coefficient(int(model.accepted_updates)) for t in terms}
        collected = {
            t.spec.name: torch.zeros(2, dtype=torch.float64, device=self.device) for t in terms
        }
        try:
            source = self.sources["validation"]
            for start in range(0, len(source), p.global_batch):
                keys = range(
                    start + group.rank(), min(start + p.global_batch, len(source)), group.size()
                )

                def read():
                    if not self.reader_owner:
                        return None, None
                    groups = [[i] for i in keys] if self.pipeline_group is not None else [keys]
                    host = self.reader_group is not None
                    batches = [
                        self._microbatch(
                            "validation",
                            [(i, i) for i in indices],
                            0,
                            0,
                            device="cpu" if host else self.device,
                        )
                        for indices in groups
                    ]
                    if self.pipeline_group is not None:
                        for batch in batches:
                            model.validate_batch(batch)
                    return batches, [self._targets(batch, "validation") for batch in batches]

                batches, records = synchronized_preflight(read, self.io_group, self.device)
                batches, records = self._share_batches(batches, records)
                encoded = [
                    (
                        model.encode_views(batch, **encode_options)
                        if self.pipeline_group is None
                        else self._pipeline_pass(batch)
                    )
                    for batch in batches
                ]
                if self.pipeline_group is not None and not self.loss_owner:
                    continue
                auxiliary = {
                    t.spec.name: torch.zeros(2, dtype=torch.float64, device=self.device)
                    for t in self.auxiliary
                }
                for views, batch, supervision in zip(encoded, batches, records, strict=True):
                    for name, result in self._aux_losses(views, batch, supervision).items():
                        auxiliary[name] += torch.stack(
                            (result.total.detach().double(), result.count)
                        )
                for name, totals in auxiliary.items():
                    dist.all_reduce(totals, group=self.loss_group)
                    collected[name] += totals
                if not self.loss_owner:
                    continue
                parts = [model.readouts(views).values for views in encoded]
                local = torch.cat(parts) if parts else model.readouts(EncodedViews((), ())).values
                if self.coupled:
                    if p.distributed_stats:
                        values = local
                    else:
                        gathered = self._gather((local,))
                        values = torch.cat([local if x is None else x for x in gathered])
                    _, report, _ = self._objective(
                        values, coefficients, seed=p.seed + 10**9 + start
                    )
                    for name, metric in report.items():
                        collected[name] += metric
        finally:
            model.train(was_training)
            if self.local_bn:
                self._set_bn_lane(self.group.rank())
        self.state.consumed_valid_samples += len(source)
        if group.rank() == 0 and self.audit_owner:
            report = {"prefix": prefix, "iteration": iteration, "terms": {}}
            compose = 0
            for name, metric in collected.items():
                numerator, count = metric.tolist()
                value = numerator / count if count else None
                report["terms"][name] = {"value": value, "count": int(count)}
                compose += coefficients[name] * (value if value is not None else 0)
            report["objective"] = (
                compose if any(x["count"] for x in report["terms"].values()) else None
            )
            print(json.dumps(report), flush=True)
