# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Recipe-owned AdamW groups and fixed-layout checkpoint metadata."""

from contextlib import nullcontext
from dataclasses import dataclass

from megatron.core.dist_checkpointing.mapping import ShardedObject
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer, get_param_group_identifier_tuple
from megatron.core.optimizer.optimizer_config import ParamKey
from megatron.core.optimizer_param_scheduler import ParamGroupOverride


class _HeadOverride(ParamGroupOverride, total=False):
    """Additional optimizer metadata consumed only by the JEPA recipe."""

    update_clock: str


def _group_key(group):
    return (get_param_group_identifier_tuple(group), group.get("update_clock"))


def _restore_groups(optimizer, saved_groups, *, distributed):
    """Restore the private clocks after Core assigns the local parameter IDs."""
    saved = {_group_key(group): dict(group) for group in saved_groups}
    if len(saved) != len(saved_groups):
        raise ValueError("duplicate JEPA optimizer checkpoint group")
    ordered = [saved[_group_key(group)] for group in optimizer.param_groups]
    # Replicated Core uses the checkpoint template's local ID list by position.
    # Distributed AdamW constructs fresh local IDs from this rank's shard ranges.
    local_ids = None if distributed else [group["params"] for group in saved_groups]

    def restore(_optimizer, state):
        groups = state["param_groups"]
        state["param_groups"] = [
            {**metadata, "params": group["params"] if distributed else local_ids[index]}
            for index, (metadata, group) in enumerate(zip(ordered, groups, strict=True))
        ]
        return state

    return optimizer.register_load_state_dict_pre_hook(restore)


def _stage_metadata(state, groups):
    """Keep the established optimizer.pipeline.stage_* checkpoint representation."""

    def stage(name, value):
        return ShardedObject(
            f"optimizer.pipeline.stage_{groups.pp.rank()}.{name}",
            value,
            (groups.tp.size(),),
            (groups.tp.rank(),),
            replica_id=groups.dp_cp.rank(),
        )

    inner = state["optimizer"]
    # Core wraps local IDs so ordinary data replicas can reconstruct their own groups.
    # This fixed-layout format instead saves each stage and tensor lane's complete list.
    inner["param_groups"] = stage(
        "param_groups",
        [{**group, "params": group["params"].unwrap()} for group in inner["param_groups"]],
    )
    inner["state"] = {
        key: value if isinstance(value, dict) and value else stage(f"state.{key}", value)
        for key, value in inner["state"].items()
    } or stage("empty_state", {})
    state["fp32_from_fp16_params"] = [
        group if group else stage(f"empty_master_group.{index}", [])
        for index, group in enumerate(state["fp32_from_fp16_params"])
    ]
    if "grad_scaler" in state:
        state["grad_scaler"] = stage("grad_scaler", state["grad_scaler"])
    return state


class _RecipeOptimizer(ChainedOptimizer):
    """Keep recipe metadata at the checkpoint boundary of a single native AdamW."""

    def __init__(self, native, heads, stage_groups):
        members = native.chained_optimizers if isinstance(native, ChainedOptimizer) else [native]
        if len(members) != 1:
            raise ValueError("private JEPA head checkpoints require one AdamW optimizer")
        super().__init__(members)
        self.heads = heads
        self.stage_groups = stage_groups
        self.distributed = isinstance(members[0], DistributedOptimizer)

    def sharded_state_dict(self, model_sharded_state_dict, is_loading=False, **kwargs):
        # The sharded optimizer initializes its local state by loading itself when
        # it builds the DCP template. Preserve clock ownership during that load too.
        hook = nullcontext()
        if self.heads and self.distributed and is_loading:
            hook = _restore_groups(self.optimizer, self.optimizer.param_groups, distributed=True)
        with hook:
            state = super().sharded_state_dict(model_sharded_state_dict, is_loading, **kwargs)
        return _stage_metadata(state, self.stage_groups) if self.stage_groups is not None else state

    def load_state_dict(self, state_dict):
        if not self.heads:
            return super().load_state_dict(state_dict)
        inner = state_dict.get("optimizer", state_dict.get("optimizer_state_dict", state_dict))
        with _restore_groups(self.optimizer, inner["param_groups"], distributed=self.distributed):
            return super().load_state_dict(state_dict)


@dataclass(frozen=True)
class RecipeOptimizerFactory:
    """Build the recipe with Core's ordinary per-parameter optimizer overrides."""

    exempt_bias_and_norm: bool = True
    heads: tuple = ()
    stage_metadata: bool = False

    def __call__(self, config, model, *, config_overrides, **kwargs):
        overrides = dict(config_overrides)
        if not self.exempt_bias_and_norm:
            # These recipes specify the same decay on vectors and matrices.
            overrides = {
                key: value
                for key, value in overrides.items()
                if not (key.name == "*.bias" and value == {"wd_mult": 0.0})
            }
        for name in self.heads:
            overrides[ParamKey(name=f"*heads.{name}.*")] = _HeadOverride(update_clock=name)
        native = get_megatron_optimizer(config, model, config_overrides=overrides, **kwargs)
        if not self.heads and not self.stage_metadata:
            return native
        from megatron.core.utils import get_attr_wrapped_model

        groups = (
            get_attr_wrapped_model(model[0], "pg_collection", allow_none=False)
            if self.stage_metadata
            else None
        )
        return _RecipeOptimizer(native, self.heads, groups)
