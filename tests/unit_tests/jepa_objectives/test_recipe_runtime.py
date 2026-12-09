# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""JEPA runtime behavior through the reviewed Core APIs."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from examples.jepa.optimizer import RecipeOptimizerFactory, _RecipeOptimizer, _stage_metadata
from examples.jepa.ordered_gradients import (
    finalize_ordered_gradients,
    rank_ordered_sum,
    validate_ordered_ddp,
)
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.models.jepa.precision import JepaModule
from megatron.core.optimizer import _get_param_groups, get_standard_config_overrides
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import FP32Optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.transformer.module import (
    convert_module_to_dtype_except_fp32_marked,
    mark_keep_in_fp32,
)


@pytest.mark.parametrize(
    "field,value",
    [
        ("grad_reduce_in_fp32", False),
        ("overlap_grad_reduce", True),
        ("use_distributed_optimizer", True),
        ("use_megatron_fsdp", True),
        ("num_distributed_optimizer_instances", 2),
    ],
)
def test_incompatible_ordered_reduction(field, value):
    options = {"grad_reduce_in_fp32": True, field: value}
    with pytest.raises(ValueError, match="synchronous replicated FP32"):
        validate_ordered_ddp(DistributedDataParallelConfig(**options))


def test_jepa_precision_on_buffer_replacement():
    model = JepaModule(None)
    model.encoder = torch.nn.Linear(2, 3)
    model.encoder.register_buffer("running", mark_keep_in_fp32(torch.ones(3)))
    model._apply(torch.clone)
    convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
    assert model.encoder.running.dtype == torch.float32
    assert model.encoder.weight.dtype == torch.bfloat16


def test_checkpoint_reorders_head_metadata_without_core_clock_key():
    params = [torch.nn.Parameter(torch.tensor([float(i)])) for i in range(3)]
    groups = [{"params": [p]} for p in params]
    for index, name in enumerate(("power", "state"), 1):
        groups[index]["update_clock"] = name
    adam = torch.optim.AdamW(groups)
    for index, p in enumerate(params, 1):
        p.grad = torch.full_like(p, index)
    adam.step()
    # Exercise the real Core loader on CPU. Its constructor also builds a CUDA-only
    # loss-scale tensor which is unused by the checkpoint path.
    core = FP32Optimizer.__new__(FP32Optimizer)
    core.optimizer = adam
    core.config = None
    recipe = _RecipeOptimizer(core, ("power", "state"), None)
    state = recipe.state_dict()
    for i, group in enumerate(state["param_groups"]):
        group["step"] = 2 + i
    # DCP reconstructs parameter IDs locally by position. The replicated metadata
    # can be in a different order.
    ids = [group["params"] for group in state["param_groups"]]
    state["param_groups"].reverse()
    for group, local_ids in zip(state["param_groups"], ids):
        group["params"] = local_ids
    recipe.load_state_dict(state)
    assert [g.get("update_clock") for g in adam.param_groups] == [None, "power", "state"]
    assert [g["step"] for g in adam.param_groups] == [2, 3, 4]
    for i, p in enumerate(params, 1):
        torch.testing.assert_close(adam.state[p]["exp_avg"], torch.full_like(p, i * 0.1))


def test_distributed_optimizer_load_keeps_local_shard_ids():
    weights = [torch.nn.Parameter(torch.tensor([float(i)])) for i in (1, 2)]
    adam = torch.optim.AdamW(
        [{"params": [weights[0]]}, {"params": [weights[1]], "update_clock": "power"}]
    )
    for i, weight in enumerate(weights, 1):
        weight.grad = torch.full_like(weight, i)
    adam.step()
    # The real distributed loader uses existing moments when the sharded
    # template has allocated them. Its local IDs belong to this rank.
    core = DistributedOptimizer.__new__(DistributedOptimizer)
    core.optimizer = adam
    core.config = SimpleNamespace(fp16=False)
    core.ddp_config = DistributedDataParallelConfig()
    core.grad_scaler = None
    recipe = _RecipeOptimizer(core, ("power",), None)
    saved = []
    for i, group in enumerate(adam.state_dict()["param_groups"]):
        saved.append({**group, "step": 1, "eps": (i + 1) * 1e-7})
        del saved[-1]["params"]
    recipe.load_state_dict({"optimizer": {"param_groups": saved[::-1]}})
    assert [g.get("update_clock") for g in adam.param_groups] == [None, "power"]
    assert [g["eps"] for g in adam.param_groups] == [1e-7, 2e-7]
    for i, weight in enumerate(weights, 1):
        torch.testing.assert_close(adam.state[weight]["exp_avg"], torch.full_like(weight, i * 0.1))


def test_stage_checkpoint_format_keeps_ids_and_empty_groups():
    lane = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
    groups = SimpleNamespace(pp=lane, tp=lane, dp_cp=lane)
    payload = {
        "optimizer": {
            "param_groups": [{"params": LocalNonpersistentObject([7])}],
            "state": {0: {"moment": "shard"}, 1: {}},
        },
        "fp32_from_fp16_params": [[], ["master"]],
        "grad_scaler": {"scale": 3},
    }
    state = _stage_metadata(payload, groups)
    saved = state["optimizer"]["param_groups"]
    assert (saved.key, saved.global_shape, saved.global_offset, saved.replica_id) == (
        "optimizer.pipeline.stage_1.param_groups",
        (2,),
        (1,),
        1,
    )
    assert saved.data == [{"params": [7]}]
    assert state["optimizer"]["state"][0] == {"moment": "shard"}
    assert state["optimizer"]["state"][1].data == {}
    assert state["fp32_from_fp16_params"][0].data == []
    assert state["grad_scaler"].data == {"scale": 3}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    initialized = not dist.is_initialized()
    if initialized:
        distributed = "RANK" in os.environ
        backend = "nccl" if torch.cuda.is_available() and distributed else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        if distributed:
            dist.init_process_group(backend)
        else:
            dist.init_process_group(
                backend,
                init_method=(tmp_path_factory.mktemp("jepa_dcp") / "rdzv").as_uri(),
                rank=0,
                world_size=1,
            )
    try:
        yield dist.group.WORLD
    finally:
        if initialized:
            dist.destroy_process_group()


@pytest.mark.parametrize("average", [False, True])
def test_rank_ordered_gradient_bucket(average, world):
    group = world
    device = "cuda" if dist.get_backend(group) == "nccl" else "cpu"
    terms = [1e8, 1, -1e8, 3]
    expected = torch.zeros((), device=device)
    for rank in range(group.size()):
        expected.add_(terms[rank % len(terms)])
    if average:
        expected.div_(group.size())
    for length in (0, 4 * group.size(), 4 * group.size() + 1):
        tensor = torch.full((length,), float(terms[group.rank() % len(terms)]), device=device)
        rank_ordered_sum(tensor, group, average=average)
        torch.testing.assert_close(tensor, expected.expand_as(tensor), rtol=0, atol=0)
    # The finalizer must apply the global window divisor exactly once.
    gradient = torch.tensor([float(terms[group.rank() % 4])], device=device)
    count = torch.tensor(1 + group.rank(), device=device)
    config = DistributedDataParallelConfig(grad_reduce_in_fp32=True, average_in_collective=average)
    bucket = SimpleNamespace(
        grad_data=gradient, gradient_scaling_factor=1.0, params_with_extra_main_grads=[]
    )
    bucket_group = SimpleNamespace(
        buckets=[bucket], data_parallel_group=group, _copy_back_extra_main_grads=lambda: None
    )
    chunk = SimpleNamespace(
        ddp_config=config,
        bucket_groups=[bucket_group],
        expert_parallel_bucket_groups=[],
        dp_cp_group=group,
        scale_gradients=gradient.mul_,
    )
    finalize_ordered_gradients([chunk], count)
    windows = group.size() * (group.size() + 1) // 2
    assert count.item() == windows
    torch.testing.assert_close(
        gradient, expected.expand_as(gradient) * (1.0 / windows), rtol=0, atol=0
    )


@pytest.mark.parametrize("exempt", [False, True])
def test_core_optimizer_groups(exempt, world, monkeypatch):
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 3)
    model.heads = torch.nn.ModuleDict({"power": torch.nn.Linear(3, 1)})
    cfg = OptimizerConfig(lr=1e-3)

    def capture_groups(config, model, *, config_overrides, **kwargs):
        groups = _get_param_groups(model, config, config_overrides, world)
        adam = torch.optim.AdamW(groups)
        return SimpleNamespace(optimizer=adam, param_groups=adam.param_groups, config=config)

    monkeypatch.setattr("examples.jepa.optimizer.get_megatron_optimizer", capture_groups)
    factory = RecipeOptimizerFactory(exempt_bias_and_norm=exempt, heads=("power",))
    recipe = factory(cfg, [model], config_overrides=get_standard_config_overrides(cfg))
    by_param = {id(p): g for g in recipe.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        metadata = by_param[id(p)]
        assert metadata.get("update_clock") == ("power" if name.startswith("heads.") else None)
        assert metadata["wd_mult"] == (0.0 if exempt and name.endswith(".bias") else 1.0)
