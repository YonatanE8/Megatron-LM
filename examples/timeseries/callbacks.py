# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Attach target initialization and updates to the Megatron training lifecycle."""

from copy import copy

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback


class MomentumCallback(Callback):
    """Forward replays and skipped optimizer steps must leave the target unchanged."""

    def on_train_start(self, context):
        for chunk in unwrap_model(context.model):
            chunk.initialize_from_online()

    def on_train_step_end(self, context):
        if not context.skipped_iter:
            for chunk in unwrap_model(context.model):
                chunk.update_after_success()


class PipelineReaderCallback(Callback):
    """Read one bounded global batch before any pipeline activation can be posted."""

    def __init__(self, recipe):
        self.recipe = recipe

    def _prepare(self, split):
        recipe = self.recipe
        error = None
        payloads = {}
        try:
            schedule = copy(recipe.schedules[split])
            for _ in range(schedule.microbatches):
                window = next(schedule)
                if (
                    parallel_state.get_pipeline_model_parallel_rank() == 0
                    and window not in payloads
                ):
                    payloads[window] = recipe.read_input(window)
        except Exception as exc:
            error = f"rank {dist.get_rank()} {split} {type(exc).__name__}: {exc}"
        failed = torch.tensor(
            int(error is not None), device=torch.cuda.current_device(), dtype=torch.int32
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        if failed.item():
            reasons = [None] * dist.get_world_size()
            dist.all_gather_object(reasons, error)
            raise RuntimeError(
                "temporal pipeline reader failed before activation transfer: "
                + ", ".join(reason for reason in reasons if reason is not None)
            )
        recipe.prepared_inputs = payloads

    def on_train_step_start(self, context):
        self._prepare("train")

    def on_eval_step_start(self, context):
        self._prepare("validation")

    def on_test_step_start(self, context):
        self._prepare("test")
