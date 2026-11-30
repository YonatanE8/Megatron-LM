# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch.distributed as dist
from torch.distributed.distributed_c10d import _world


@pytest.fixture(autouse=True)
def release_test_process_groups():
    """Release subgroups created by this test after its model-parallel teardown."""
    existing = set(_world.pg_map)
    yield
    # PyTorch keeps communicators registered after Core clears its group references.
    # Use creation order on all ranks, preserving WORLD and groups owned by callers.
    for group in list(_world.pg_map):
        if group is not dist.group.WORLD and group not in existing:
            dist.destroy_process_group(group)
