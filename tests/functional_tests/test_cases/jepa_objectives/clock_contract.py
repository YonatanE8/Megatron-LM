# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Inject one unsupported real batch through the normal JEPA training command."""

import json

import torch

import examples.jepa.pretrain as cli
from examples.jepa.shared_training import SharedTraining
from examples.jepa.step import STEP_SUPPORT


class UnsupportedAttempt(SharedTraining):
    """Check that data advances while the optimizer and BN clocks pause once."""

    def on_train_step_start(self, context):
        super().on_train_step_start(context)
        self.inject = context.train_state.iteration == 1

    def forward_step(self, iterator, model):
        output, compute = super().forward_step(iterator, model)
        if not self.inject:
            return output, compute

        def unsupported(tensor):
            loss, windows, metrics = compute(tensor)
            metrics[STEP_SUPPORT] = tuple(torch.zeros_like(x) for x in metrics[STEP_SUPPORT])
            return loss, windows, metrics

        return output, unsupported

    def on_train_step_end(self, context):
        super().on_train_step_end(context)
        if bool(context.skipped_iter) != self.inject:
            raise AssertionError("unexpected skipped or accepted attempt")

    def on_train_end(self, context):
        step = int(self.model.accepted_updates)
        attempts = context.train_state.iteration
        epochs = self.profile.epochs
        expected_attempts = self.attempts if epochs else self.profile.updates + 1
        assert attempts == expected_attempts and step == attempts - 1
        assert int(self.model.projector[1].num_batches_tracked) == step
        assert context.train_state.consumed_train_samples == attempts * self.profile.global_batch
        if self.group.rank() == 0:
            print(
                json.dumps({"attempts": attempts, "updates": step, "skips": 1, "bn_updates": step})
            )


if __name__ == "__main__":
    cli.SharedTraining = UnsupportedAttempt
    cli.main()
