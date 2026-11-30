# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compare Core's real THD and padded bidirectional blocks across independent windows."""

from dataclasses import replace

import pytest
import torch

from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.jepa.packing import SegmentedTokens
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_thd_dense_and_isolated_parity(monkeypatch):
    Utils.initialize_model_parallel(1, 1)
    try:
        for name, value in (("FLASH", "0"), ("FUSED", "1"), ("UNFUSED", "0")):
            monkeypatch.setenv(f"NVTE_{name}_ATTN", value)
        model_parallel_cuda_manual_seed(491)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=2,
            params_dtype=torch.bfloat16,
            bf16=True,
            attention_backend=AttnBackend.fused,
            attention_dropout=0,
            hidden_dropout=0,
        )
        block = TransformerBlock(
            config,
            get_bert_layer_with_transformer_engine_spec(),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        block = block.cuda().bfloat16()
        lengths = (9, 0, 17, 4)
        rows = torch.randn(sum(lengths), 128, device="cuda", dtype=torch.bfloat16)
        probe = torch.randn_like(rows[:9])

        def execute(layout, src):
            x = src.detach().requires_grad_(True)
            y = SegmentedTokens(x, lengths, layout).transform(block)
            (grad,) = torch.autograd.grad((y[:9] * probe).sum(), x)
            return y.detach(), grad

        with monkeypatch.context() as oracle_env:
            oracle_env.setenv("NVTE_FUSED_ATTN", "0")
            oracle_env.setenv("NVTE_UNFUSED_ATTN", "1")
            fp32 = TransformerBlock(
                replace(
                    config,
                    params_dtype=torch.float32,
                    bf16=False,
                    attention_backend=AttnBackend.unfused,
                ),
                get_bert_layer_with_transformer_engine_spec(),
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
            fp32.load_state_dict(block.state_dict())
            source = rows.float().requires_grad_(True)
            outputs = []
            for segment in source.split(lengths):
                if len(segment):
                    mask = torch.zeros(1, 1, 1, len(segment), device=rows.device, dtype=torch.bool)
                    outputs.append(fp32(segment[:, None, :], attention_mask=mask)[:, 0])
            ref = torch.cat(outputs)
            (ref_grad,) = torch.autograd.grad((ref[:9] * probe.float()).sum(), source)
        padded, padded_grad = execute("padded", rows)
        thd, thd_grad = execute("thd", rows)
        for output in (padded, thd):
            torch.testing.assert_close(output.float(), ref.float(), atol=0.02, rtol=0.02)
        torch.testing.assert_close(thd_grad.float(), padded_grad.float(), atol=0.02, rtol=0.02)
        for grad in (thd_grad, padded_grad):
            torch.testing.assert_close(grad.float(), ref_grad, atol=0.02, rtol=0.02)
            assert (grad.float() - ref_grad).norm() <= 0.03 * ref_grad.norm()
        impulse = rows.clone()
        impulse[9:] += 10
        changed, changed_grad = execute("thd", impulse)
        torch.testing.assert_close(changed[:9], thd[:9], rtol=0, atol=0)
        torch.testing.assert_close(changed_grad, thd_grad, rtol=0, atol=0)
        assert not torch.count_nonzero(thd_grad[9:])
        with pytest.raises(ValueError, match="THD"):
            SegmentedTokens(rows.float(), lengths, "thd").transform(block)
    finally:
        Utils.destroy_model_parallel()
