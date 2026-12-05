# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Strict digest coverage for a current Torch Distributed Checkpoint generation."""

import torch
import torch.distributed.checkpoint as dcp

from examples.jepa.checkpoint import _generation_digest


def test_digest_current_checkpoint_without_common_file(tmp_path):
    dcp.save({"online.weight": torch.ones(2)}, checkpoint_id=tmp_path)
    assert not (tmp_path / "common.pt").exists()
    original = _generation_digest(tmp_path)
    assert len(original) == 64
    shard = next(tmp_path.glob("*.distcp"))
    with shard.open("ab") as stream:
        stream.write(b"modified")
    assert _generation_digest(tmp_path) != original
