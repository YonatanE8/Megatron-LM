# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import sys

import pytest


@pytest.fixture(autouse=True)
def release_test_process_groups():
    """Release subgroups created by this test after its model-parallel teardown."""
    dist = sys.modules.get("torch.distributed")
    if dist is None or not dist.is_available():
        yield
        return
    groups = dist.distributed_c10d._world.pg_map
    existing = set(groups)
    yield
    # PyTorch keeps communicators registered after Core clears its group references.
    # Use creation order on all ranks, preserving WORLD and groups owned by callers.
    for group in list(groups):
        if group is not dist.group.WORLD and group not in existing:
            dist.destroy_process_group(group)
