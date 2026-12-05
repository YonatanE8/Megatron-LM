# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Inject one unsupported real batch through the normal JEPA training command."""

import json
from contextlib import redirect_stdout
from io import StringIO

import torch

import examples.jepa.pretrain as cli
from examples.jepa.shared_training import SharedTraining
from examples.jepa.step import STEP_SUPPORT
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker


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
        average = self.model.evaluation_average
        if average is not None:
            assert self.model.committed_updates.item() == step
            assert self.model.eval_average_updates.item() == step // average.interval

        active = self.model.training
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device)
        tracked = {
            name: state.clone() for name, state in get_cuda_rng_tracker().get_states().items()
        }
        projector = dict(self.model.projector.named_buffers())
        buffers = {name: value.clone() for name, value in projector.items()}
        positions = (self.state.iteration, self.state.consumed_train_samples)
        validation = self.state.consumed_valid_samples
        log = StringIO()
        with redirect_stdout(log):
            self.run_eval(prefix="validation replay", iteration=attempts)
            self.run_eval(prefix="validation replay", iteration=attempts)
        assert self.model.training == active and int(self.model.accepted_updates) == step
        assert (self.state.iteration, self.state.consumed_train_samples) == positions
        assert self.state.consumed_valid_samples == validation + 2 * len(self.sources["validation"])
        assert torch.equal(torch.random.get_rng_state(), cpu_rng)
        assert torch.equal(torch.cuda.get_rng_state(self.device), cuda_rng)
        after = get_cuda_rng_tracker().get_states()
        assert after.keys() == tracked.keys()
        assert all(torch.equal(after[key], before) for key, before in tracked.items())
        assert all(torch.equal(projector[name], buffer) for name, buffer in buffers.items())
        if self.group.rank() == 0:
            reports = [
                json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")
            ]
            assert len(reports) == 2 and reports[0] == reports[1]
            assert all(term["count"] > 0 for term in reports[0]["terms"].values())
            print(
                json.dumps(
                    {
                        "attempts": attempts,
                        "updates": step,
                        "skips": 1,
                        "bn_updates": step,
                        "validation": reports[0],
                    }
                )
            )


if __name__ == "__main__":
    cli.SharedTraining = UnsupportedAttempt
    cli.main()
