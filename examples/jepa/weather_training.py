# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Epoch-driven TS-JEPA training on immutable Weather row grids."""

import json
import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from examples.jepa.mfu import weather_model_flops, weather_projection_flops
from examples.jepa.regular import RegularGridDataset, weather_clock
from examples.jepa.step import CountedStep, synchronized_preflight
from megatron.core.models.jepa.objectives import (
    AdapterCapabilities,
    TargetSource,
    TargetSpec,
    TensorSpec,
    compile_objectives,
)
from megatron.core.models.jepa.terms import additive_definitions
from megatron.core.models.timeseries.regular_grid import RegularGridJEPA
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.utils import unwrap_model
from megatron.training.callbacks import Callback


@dataclass(frozen=True)
class WeatherProfile:
    """Resolved Weather training and checkpoint compatibility parameters."""

    version: int
    profile: str
    epochs: int
    layers: int
    width: int
    heads: int
    global_batch: int
    micro_batch: int
    seed: int
    lr: float
    teacher: str
    precision: str
    prefix_limit: int | None = None
    vectorized: bool = True
    predictor_fp32: bool = False
    layout_fp32: bool = False
    tensor_parallel: int = 1
    sequence_parallel: bool = False
    distributed_optimizer: bool = False
    three_patch_attention: bool = False

    def __post_init__(self):
        if type(self.version) is not int or self.version != 2 or self.profile != "ts_jepa_weather":
            raise ValueError("Weather profiles require integer version 2 and ts_jepa_weather")
        fields = (
            self.epochs,
            self.layers,
            self.width,
            self.heads,
            self.global_batch,
            self.micro_batch,
        )
        if any(type(v) is not int or v < 1 for v in fields) or self.width % (2 * self.heads):
            raise ValueError("invalid Weather depth, width, heads or global/local batch")
        if type(self.seed) is not int or not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Weather profile requires finite positive LR and an integer seed")
        if self.teacher not in ("full_window", "masked_only") or self.precision not in (
            "fp32",
            "bf16",
        ):
            raise ValueError("unsupported Weather teacher policy or precision")
        if self.prefix_limit is not None and (
            type(self.prefix_limit) is not int or self.prefix_limit < 1
        ):
            raise ValueError("prefix limit must be a positive integer")
        if type(self.three_patch_attention) is not bool or (
            self.three_patch_attention
            and (
                self.precision != "bf16"
                or self.width // self.heads != 64
                or self.tensor_parallel != 1
                or self.layout_fp32
            )
        ):
            raise ValueError(
                "three-patch attention requires a dense BF16 encoder with head width 64"
            )
        if type(self.tensor_parallel) is not int or self.tensor_parallel not in (1, 2):
            raise ValueError("Weather tensor parallel size must be one or two")
        if self.tensor_parallel == 2 and (self.precision != "bf16" or self.heads % 2):
            raise ValueError("Weather TP2 requires BF16 and an even head count")
        if self.tensor_parallel == 1 and (self.sequence_parallel or self.distributed_optimizer):
            raise ValueError("Weather sequence or optimizer sharding requires TP2")
        if type(self.predictor_fp32) is not bool or (
            self.predictor_fp32 and (self.precision != "bf16" or self.tensor_parallel != 1)
        ):
            raise ValueError("the FP32 predictor requires a dense BF16 Weather profile")
        if type(self.layout_fp32) is not bool or (self.layout_fp32 and self.precision != "bf16"):
            raise ValueError("the FP32 layout control requires a BF16 Weather launch")


class WeatherTraining(Callback):
    """Provide deterministic per-step readers and native row-count evaluation."""

    def __init__(self, manifest, profile):
        self.profile = profile
        self.audit_dir = None
        self.benchmark = None
        self.reader_pool = None
        self.source, self.validation = (
            RegularGridDataset(manifest, split) for split in ("train", "validation")
        )
        self.size = min(len(self.source), profile.prefix_limit or len(self.source))
        if not self.size or not len(self.validation):
            raise ValueError("Weather training and validation require nonempty eligible windows")
        self.epoch_attempts = math.ceil(self.size / profile.global_batch)
        self.attempts = self.epoch_attempts * profile.epochs
        space = TensorSpec("latent", (profile.width,), "1")
        self.program = compile_objectives(
            {
                "version": 2,
                "profile": profile.profile,
                "model": {"teacher": profile.teacher},
                "terms": [
                    {
                        "name": "prediction",
                        "kind": "latent_mae",
                        "version": 1,
                        "input": "masked_predictions",
                        "target": "teacher_latents",
                        "weight": 1,
                    }
                ],
            },
            adapter_capabilities=AdapterCapabilities(
                "regular_row_grid",
                {"masked_predictions": space},
                {},
                {"teacher_latents": TargetSpec(space, TargetSource.EMA)},
            ),
            factories=additive_definitions(),
        )

    def prefix_inventory(self):
        """Return admitted stable row offsets for a bounded compact run."""
        return (
            list(self.source.windows[: self.size])
            if self.profile.prefix_limit is not None
            else None
        )

    def model_provider(self, *, config, pg_collection, **_):
        return RegularGridJEPA(
            config,
            pg_collection=pg_collection,
            teacher_policy=self.profile.teacher,
            vectorized=self.profile.vectorized,
            predictor_fp32=self.profile.predictor_fp32,
            three_patch_attention=self.profile.three_patch_attention,
            layout_fp32=self.profile.layout_fp32,
        )

    def on_data_init_start(self, context):
        self.state = context.train_state
        self.model = unwrap_model(context.model[0])
        self.group = self.model.pg_collection.dp
        tp = self.model.pg_collection.tp
        self.tensor_group = tp if tp.size() > 1 else None
        self.reader_owner = self.tensor_group is None or self.tensor_group.rank() == 0
        self.device = next(self.model.parameters()).device
        self.model.initialize_from_online()

    def on_train_step_start(self, context):
        epoch = context.train_state.iteration // self.epoch_attempts
        lr, momentum = weather_clock(epoch, epochs=self.profile.epochs, peak_lr=self.profile.lr)
        self.model.momentum = momentum
        for group in context.optimizer.param_groups:
            group["lr"] = lr
        if self.audit_dir is not None:
            self._trace["optimizer_lr"] = lr
            self._trace["teacher_momentum"] = momentum

    def on_train_step_end(self, context):
        if not context.skipped_iter:
            self.model.update_after_success()
        if self.benchmark is not None:
            self.benchmark.record(context, context.train_state.iteration, self._work, self._trace)
        if self.audit_dir is not None and self.reader_owner:
            path = self.audit_dir / f"rank-{self.group.rank()}.jsonl"
            with path.open("a") as stream:
                stream.write(json.dumps({**self._trace, "skipped": context.skipped_iter}) + "\n")

    def _records(self, dataset, indices, *, epoch, validation=False):
        if len(indices) == 0:
            # The physical fallback keeps every trainable parameter in the graph
            # on an empty lane. Its targets and windows are cut before the loss.
            arrays = (
                torch.zeros(1, 10, 32, device=self.device),
                torch.arange(3, device=self.device).reshape(1, 3),
                torch.arange(3, 10, device=self.device).reshape(1, 7),
            )
            return arrays, 0
        if self.reader_pool is None:
            origins, patches = dataset.read_windows(indices)
        else:
            split = "validation" if validation else "train"
            data = self.reader_pool.read("regular", dataset.manifest, split, indices)
            origins, rows = zip(*data, strict=True)
            patches = torch.stack(rows)
        # Keep the original per-origin CPU RNG stream, independent of rank and batch size.
        base_seed = self.profile.seed + epoch * 1_000_003 + int(validation) * 2**47
        generator = torch.Generator()
        permutations = []
        for origin in origins:
            generator.manual_seed((base_seed + origin * 104729) % 2**63)
            permutations.append(torch.randperm(10, generator=generator))
        permutations = torch.stack(permutations)
        visible = permutations[:, 7:].sort(dim=1).values
        arrays = tuple(x.to(self.device) for x in (patches, visible, permutations[:, :7]))
        return arrays, len(origins)

    def _replicated_records(self, dataset, indices, *, epoch, validation=False):
        group = self.tensor_group
        if group is None:
            return self._records(dataset, indices, epoch=epoch, validation=validation)
        total = len(indices)

        def read():
            if self.reader_owner:
                return self._records(dataset, indices, epoch=epoch, validation=validation)[0]
            rows = max(1, total)
            return (
                torch.empty(rows, 10, 32, device=self.device),
                torch.empty(rows, 3, device=self.device, dtype=torch.int64),
                torch.empty(rows, 7, device=self.device, dtype=torch.int64),
            )

        arrays = synchronized_preflight(read, dist.group.WORLD, self.device)
        for value in arrays:
            dist.broadcast(value, group_src=0, group=group)
        return arrays, total

    def next_train_iterator(self, attempt, _):
        """Materialize one finite, replayable logical step before Core dispatch."""
        epoch, ordinal = divmod(attempt, self.epoch_attempts)
        batch, local_batch = self.profile.global_batch, self.profile.micro_batch
        rank, lanes = self.group.rank(), self.group.size()
        order = torch.randperm(
            self.size, generator=torch.Generator().manual_seed(self.profile.seed + epoch)
        ).tolist()
        ids = order[ordinal * batch : (ordinal + 1) * batch]
        local = ids[rank::lanes]
        microbatches = batch // (lanes * local_batch)

        def read():
            return [
                self._replicated_records(
                    self.source, local[i * local_batch : (i + 1) * local_batch], epoch=epoch
                )
                for i in range(microbatches)
            ]

        def admit_inputs():
            return synchronized_preflight(read, self.group, self.device)

        items = (
            admit_inputs() if self.benchmark is None else self.benchmark.read_inputs(admit_inputs)
        )
        if self.audit_dir is not None or self.benchmark is not None:
            self._trace = {
                "attempt": attempt,
                "epoch": epoch,
                "origins": [self.source.windows[i] for i in local],
                "masked": [item[0][2][: item[1]].cpu().tolist() for item in items],
            }
        if self.benchmark is not None:
            tokenizer = self.model.online.tokenizer
            self._work = (
                len(local),
                3 * len(local),
                7 * len(local) * self.profile.width,
                weather_projection_flops(
                    len(local), self.profile.width, self.profile.layers, self.profile.teacher
                ),
                weather_model_flops(
                    len(local),
                    self.profile.width,
                    self.profile.layers,
                    self.profile.teacher,
                    patch_length=tokenizer.patch_length,
                    kernel=tokenizer.conv.kernel_size[0],
                ),
            )
        plan = CountedStep.preflight(
            self.program,
            local_counts={"prediction": 7 * len(local)},
            local_windows=len(local),
            successful_updates=int(self.model.committed_updates),
            group=self.group,
            device=self.device,
        )
        return RerunDataIterator(iter((plan, item, i == 0) for i, item in enumerate(items)))

    def forward_step(self, iterator, model):
        plan, (arrays, count), first = next(iterator)
        outputs = model(*arrays)

        def loss(results):
            pred, target = (x[:count].flatten(0, 1) for x in results)
            # The Weather fixture defines a one-to-one match at every masked ordinal.
            rows = torch.arange(len(pred), dtype=torch.int64, device=pred.device)
            result = self.term.additive(pred, target, (rows, rows, rows))
            return plan.transport(
                pred, additive={"prediction": result}, local_windows=count, report_step=first
            )

        return outputs, loss

    def on_train_start(self, _):
        self.term = self.program.build_terms()["prediction"]

    @torch.no_grad()
    def run_eval(self, *, prefix, iteration, **_):
        """Score sparse numerators and integer counts once across all held-out batches."""
        model = self.model
        was_training = model.training
        model.eval()
        totals = torch.zeros(2, dtype=torch.float64, device=self.device)
        rank, lanes = self.group.rank(), self.group.size()
        try:
            for start in range(0, len(self.validation), self.profile.global_batch):
                indices = range(
                    start + rank,
                    min(start + self.profile.global_batch, len(self.validation)),
                    lanes,
                )
                arrays, count = self._replicated_records(
                    self.validation, indices, epoch=0, validation=True
                )
                pred, target = model(*arrays)
                totals[0] += (
                    (pred[:count].float() - target[:count]).abs().mean(-1).sum(dtype=torch.float64)
                )
                totals[1] += count * 7
            dist.all_reduce(totals, group=self.group)
        finally:
            model.train(was_training)
        self.state.consumed_valid_samples += len(self.validation)
        if rank == 0 and self.reader_owner:
            total, count = totals.tolist()
            print(
                json.dumps(
                    {
                        "prefix": prefix,
                        "iteration": iteration,
                        "latent_mae": total / count,
                        "sum": total,
                        "queries": int(count),
                    }
                ),
                flush=True,
            )
