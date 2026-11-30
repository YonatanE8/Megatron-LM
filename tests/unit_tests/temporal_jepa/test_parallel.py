# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Numerical TP/SP checks using resharded full weights and replicated loss consumers."""

import pytest
import torch
import torch.distributed as dist

from examples.timeseries.runner import hash_arrays
from examples.timeseries.transport import next_windows, share_fields
from megatron.core import dist_checkpointing
from megatron.core.models.bert.bert_layer_specs import get_bert_layer_with_transformer_engine_spec
from megatron.core.models.timeseries.encoder import EncodedViewInput, TemporalEncoder
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import RerunDataIterator, RerunMode, get_rerun_state_machine
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils


def test_replay_digest_detects_mutated_buffered_tensor(monkeypatch):
    state = get_rerun_state_machine()
    monkeypatch.setattr(state, "mode", RerunMode.VALIDATE_RESULTS)
    # The trainer snapshots a batch mapping shallowly. Mutation through a tensor
    # alias preserves its row identity and must still invalidate the replay trace.
    batch = RerunDataIterator(iter([{"rows": torch.tensor([2]), "slots": torch.zeros(1)}]))
    first = next(batch)
    digest = hash_arrays([first["rows"].numpy(), first["slots"].numpy()])
    first["slots"].fill_(3)
    batch.rewind()
    replay = next(batch)
    assert replay["rows"].tolist() == [2]
    assert hash_arrays([replay["rows"].numpy(), replay["slots"].numpy()]) != digest


def test_typed_transport_preserves_large_clocks_empty_rows_and_known_false(monkeypatch):
    Utils.initialize_model_parallel(2, 1)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().tp
        schema = ((torch.int64, 1), (torch.bool, 2), (torch.float32, 2))
        payload = (
            (torch.tensor([2**54 + 3]), torch.tensor([[True, False]]), torch.empty(0, 7))
            if group.rank() == 0
            else None
        )
        order = []
        broadcast = dist.broadcast

        def record(tensor, *args, **kwargs):
            order.append(tensor.dtype)
            return broadcast(tensor, *args, **kwargs)

        monkeypatch.setattr(dist, "broadcast", record)
        ticks, known, empty = share_fields(payload, schema, group, torch.device("cuda"))
        assert ticks.tolist() == [2**54 + 3] and ticks.dtype == torch.int64
        assert known.tolist() == [[True, False]] and known.dtype == torch.bool
        assert empty.shape == (0, 7) and empty.dtype == torch.float32
        first = list(order)
        order.clear()
        tail = tuple(x[:0] for x in payload) if payload is not None else None
        tail_fields = share_fields(tail, schema, group, torch.device("cuda"))
        assert [v.shape for v in tail_fields] == [(0,), (0, 2), (0, 7)]
        assert first == order == [torch.int64, torch.int64, torch.bool, torch.float32]
        failure = EOFError("fixture truncated") if group.rank() == 0 else None
        with pytest.raises(
            RuntimeError, match="temporal reader failed: EOFError: fixture truncated"
        ):
            share_fields(failure, schema, group, torch.device("cuda"))
        reader = iter([(13, None)]) if group.rank() == 0 else None
        assert next_windows(reader, 2, group, torch.device("cuda")) == (13, None)
        with pytest.raises(RuntimeError, match="unexpected end of temporal window schedule"):
            next_windows(reader, 2, group, torch.device("cuda"))
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("sp", [False, True])
def test_tp_sp_dense_input_gradient_parity(tmp_path_dist_ckpt, run_config, sp, monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    reference = None
    checkpoint = tmp_path_dist_ckpt / f"temporal-tp-sp-{int(sp)}"
    for tp in (1, 2):
        Utils.initialize_model_parallel(tp, 1)
        try:
            model_parallel_cuda_manual_seed(34)
            pg = ProcessGroupCollection.use_mpu_process_groups()
            config = TransformerConfig(
                num_layers=1,
                hidden_size=64,
                num_attention_heads=4,
                tensor_model_parallel_size=tp,
                sequence_parallel=sp and tp == 2,
                attention_dropout=0,
                hidden_dropout=0,
                gradient_accumulation_fusion=False,
            )
            model = TemporalEncoder(
                config,
                get_bert_layer_with_transformer_engine_spec(),
                slot_dim=4,
                geometry_dim=3,
                channels=2,
                modalities=1,
                pg_collection=pg,
            ).cuda()
            # Replicas share the oracle weights before storing their actual Core shard metadata.
            if tp == 1:
                with torch.no_grad():
                    for param in model.parameters():
                        dist.broadcast(param, 0)
            shards = model.sharded_state_dict(metadata={"dp_cp_group": pg.dp_cp})
            if tp == 1:
                if dist.get_rank() == 0:
                    checkpoint.mkdir()
                dist.barrier()
                dist_checkpointing.save({"model": shards}, str(checkpoint))
            else:
                restored = dist_checkpointing.load({"model": shards}, str(checkpoint))
                model.load_state_dict(restored["model"], strict=True)
            slots = (torch.arange(28, device="cuda").float().reshape(7, 1, 4) / 7).requires_grad_()
            view = EncodedViewInput(
                slots,
                torch.ones(7, 3, device="cuda"),
                torch.arange(7, device="cuda") % 2,
                torch.zeros(7, device="cuda", dtype=torch.long),
            )
            output = model(view)
            probe = torch.arange(64, device="cuda").float().cos()
            (grad,) = torch.autograd.grad((output * probe).sum(), slots)
            if tp == 1:
                reference = output.detach().clone(), grad.detach().clone()
            else:
                assert pg.tp.size() == 2
                torch.testing.assert_close(output, reference[0], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(grad, reference[1], rtol=1e-4, atol=1e-5)
        finally:
            Utils.destroy_model_parallel()
