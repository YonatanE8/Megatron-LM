# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X04: confirm which parts of the learner own state and trainable gradients."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from examples.timeseries.callbacks import MomentumCallback
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.learner import EvaluationAverage, build_learner
from megatron.core.models.jepa.multiview import (
    Encoding,
    PublicView,
    PublicViews,
    SampleKey,
    ViewKey,
    ViewRole,
)
from megatron.core.models.jepa.objectives import AdapterCapabilities, TensorSpec, compile_objectives
from megatron.core.models.jepa.terms import additive_definitions
from megatron.core.models.timeseries.encoder import EncodedViewInput, TemporalEncoder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class VectorEncoder(nn.Linear):
    """External adapter that uses the same readout contract as Core."""

    def forward(self, view):
        tokens = super().forward(view.payload)
        return Encoding(tokens, tokens.mean(0))


def check_shared_graph(config, groups, factory, payload, width, device):
    roles = (ViewRole.GLOBAL, ViewRole.LOCAL)
    sample = SampleKey("fixture", "1", "train", "entity", "r1", "sample", 0, 3, 3)
    public = PublicViews(
        (sample,),
        tuple(
            PublicView(ViewKey(sample, i, role, "paired"), ((0,), (1,), (2,)), payload(i))
            for i, role in enumerate(roles)
        ),
    )
    capabilities = AdapterCapabilities(
        "encoder", {"projected_views": TensorSpec("projected", (4,), "1")}, {}, {}
    )
    program = compile_objectives(
        {
            "version": 2,
            "profile": "vector",
            "terms": [
                {
                    "name": "agreement",
                    "kind": "global_to_locals_mse",
                    "version": 1,
                    "input": "projected_views",
                    "weight": 1,
                }
            ],
        },
        adapter_capabilities=capabilities,
        factories=additive_definitions(),
    )
    kwargs = dict(
        encoder_factory=factory,
        pg_collection=groups,
        roles=roles,
        projector_factory=lambda: nn.Linear(width, 4, bias=False),
        projection_width=4,
        readout_width=width,
    )
    pure = build_learner(config, program, **kwargs).to(device)
    assert all(name.startswith(("online.", "projector.")) for name in pure.state_dict())
    learner = build_learner(
        config, program, **kwargs, evaluation_average=EvaluationAverage(0.75)
    ).to(device)
    callback = MomentumCallback()
    context = SimpleNamespace(model=[learner], skipped_iter=True)
    callback.on_train_start(context)
    learner.train()
    assert not learner.eval_ema.training
    assert all(not param.requires_grad for param in learner.eval_ema.parameters())
    expected_ids = tuple(id(param) for param in learner.online.parameters())
    calls = []
    hook = learner.online.register_forward_hook(
        lambda module, *_: calls.append(tuple(id(param) for param in module.parameters()))
    )
    ema_calls = []
    ema_hook = learner.eval_ema.register_forward_hook(lambda *_: ema_calls.append(True))
    optimizer = torch.optim.AdamW(learner.parameters(), lr=0.1)
    encoded, projected = learner(public)
    for output in encoded.outputs:
        output.readout.retain_grad()
    result = learner.terms["agreement"].additive(projected)
    (result.total / result.count).backward()
    assert calls == [expected_ids, expected_ids] and not ema_calls
    assert all(output.readout.grad.norm().item() > 0 for output in encoded.outputs)
    assert all(param.grad is None for param in learner.eval_ema.parameters())
    old = {name: param.detach().clone() for name, param in learner.online.named_parameters()}
    callback.on_train_step_end(context)
    assert int(learner.committed_updates) == 0
    optimizer.step()
    assert any(
        not torch.equal(old[name], param) for name, param in learner.online.named_parameters()
    )
    context.skipped_iter = False
    callback.on_train_step_end(context)
    assert int(learner.committed_updates) == 1 and int(learner.eval_average_updates) == 1
    for (name, online), (_, ema) in zip(
        learner.online.named_parameters(), learner.eval_ema.named_parameters(), strict=True
    ):
        torch.testing.assert_close(ema, old[name].lerp(online.detach().float(), 0.25))
    hook.remove()
    ema_hook.remove()


@pytest.mark.parametrize("backbone", ["vector", "temporal"])
def test_gradient_ownership(backbone):
    if backbone == "vector":
        check_shared_graph(
            None, object(), lambda: VectorEncoder(3, 4), lambda i: torch.eye(3) * (i + 1), 4, "cpu"
        )
        return
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(17)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=4,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        groups = ProcessGroupCollection.use_mpu_process_groups()

        class Adapter(TemporalEncoder):
            def forward(self, view):
                tokens = super().forward(view.payload)
                return Encoding(tokens, tokens.mean(0))

        def factory():
            return Adapter(
                config,
                get_bert_layer_with_transformer_engine_spec(),
                slot_dim=4,
                geometry_dim=3,
                channels=2,
                modalities=1,
                pg_collection=groups,
            )

        def payload(i):
            return EncodedViewInput(
                torch.randn(3, 1, 4, device="cuda") + i,
                torch.randn(3, 3, device="cuda"),
                torch.tensor([0, 1, 0], device="cuda"),
                torch.zeros(3, dtype=torch.long, device="cuda"),
            )

        check_shared_graph(config, groups, factory, payload, 16, "cuda")
    finally:
        Utils.destroy_model_parallel()
