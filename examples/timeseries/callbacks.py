# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Attach target initialization and updates to the Megatron training lifecycle."""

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
