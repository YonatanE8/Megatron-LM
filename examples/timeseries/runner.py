# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Finite deterministic external iteration and smoke-recipe configuration."""

import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import yaml

from examples.timeseries.data import TemporalDataset, digest, json_bytes
from megatron.temporal_data.features import coordinates, materialize
from megatron.temporal_data.patches import PatchPolicy
from megatron.temporal_data.schema import TemporalBatch
from megatron.temporal_data.views import ViewPolicy, make_views


def hash_arrays(arrays):
    """Fingerprint the dtype, shape and ordered bytes of each CPU field."""
    h = hashlib.sha256()
    for value in arrays:
        h.update(value.dtype.str.encode())
        h.update(np.asarray(value.shape, dtype="<i8").tobytes())
        h.update(value.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class SmokeConfig:
    """Physical-time geometry, encoder and optimizer-update profile for the UCI fixture."""

    version: int
    cell_minutes: int
    slots: int
    max_tokens: int
    period_minutes: list[int]
    layers: int
    width: int
    heads: int
    predictor_width: int
    predictor_heads: int
    predictor_layers: int
    momentum: float | dict
    mask_fraction: float
    seed: int
    global_batch_size: int
    train_iters: int
    view: dict | None = None
    bucket_windows: int = 1
    pool_weights: dict | None = None

    @classmethod
    def read(cls, path):
        with open(path, encoding="utf8") as stream:
            cfg = cls(**yaml.safe_load(stream))
        if (
            cfg.version != 1
            or type(cfg.bucket_windows) is not int
            or cfg.bucket_windows < 1
            or min(
                cfg.cell_minutes,
                cfg.max_tokens,
                cfg.slots,
                cfg.layers,
                cfg.heads,
                cfg.width,
                cfg.predictor_width,
                cfg.predictor_heads,
                cfg.predictor_layers,
                cfg.global_batch_size,
                cfg.train_iters,
                *cfg.period_minutes,
            )
            <= 0
        ):
            raise ValueError("invalid temporal recipe version or dimensions")
        if cfg.pool_weights is not None:
            if (
                not isinstance(cfg.pool_weights, dict)
                or cfg.pool_weights.keys() - {"cell", "window"}
                or any(
                    type(w) not in (int, float) or not np.isfinite(w) or w < 0
                    for w in cfg.pool_weights.values()
                )
            ):
                raise ValueError("invalid cell/window pooled loss weights")
        if cfg.global_batch_size * cfg.max_tokens >= 2**31:
            raise ValueError("configured global supervision count exceeds int32")
        return cfg


class WindowSchedule:
    """Reconstruct the next real IDs from the trainer's committed count after prefetch or replay."""

    def __init__(
        self, indices, *, rank, size, global_batch, committed=None, eval_batches=None, micro_batch=1
    ):
        self.indices = tuple(indices)
        self.rank, self.size = rank, size
        if micro_batch <= 0 or not 0 <= rank < size or global_batch % (size * micro_batch):
            raise ValueError("incompatible data lane and global batch")
        self.micro_batch = micro_batch
        self.microbatches = global_batch // (size * micro_batch)
        self.eval_batches = eval_batches
        self.committed = committed
        self.last_commit = None
        self.micro = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.committed is not None:
            start = self.committed()
            if start != self.last_commit:
                self.last_commit, self.micro = start, 0
            if start >= len(self.indices):
                raise StopIteration
            if self.micro >= self.microbatches:
                raise RuntimeError("external iterator advanced beyond uncommitted batch")
            position = start + self.rank + self.micro * self.size * self.micro_batch
            self.micro += 1
        else:
            position = self.micro * self.size * self.micro_batch + self.rank
            self.micro = (self.micro + 1) % (self.eval_batches * self.microbatches)
        positions = range(position, position + self.micro_batch * self.size, self.size)
        windows = tuple(self.indices[i] if i < len(self.indices) else None for i in positions)
        return windows[0] if self.micro_batch == 1 else windows


class ViewReader:
    """Materialize independent deterministic CPU views from an immutable recording index."""

    def __init__(self, manifest, cfg):
        self.manifest_path = manifest
        self.ds = TemporalDataset(manifest)
        self.cfg = cfg
        self.patches = PatchPolicy(
            {c: cfg.cell_minutes * 60_000_000 for c in self.ds.channels}, cfg.slots, cfg.max_tokens
        )
        self.periods = [p * 60_000_000 for p in cfg.period_minutes]
        settings = dict(cfg.view or {})
        settings.setdefault("fraction", cfg.mask_fraction)
        self.policy = ViewPolicy(self.patches, **settings)

    def evidence_end(self, window):
        """Bound the teacher read by the public schedule, independently of future observations."""
        return max(
            [
                window.b_us,
                *(
                    window.origin_us + dt + self.patches.widths_us[cid]
                    for dt, cid in self.policy.future_cells
                ),
            ]
        )

    def views(self, index):
        index_or_first = 0 if index is None else index
        w = self.ds.windows[index_or_first]
        end = self.evidence_end(w) if self.policy.mode == "future" and index is not None else w.b_us
        batch = self.ds.read_window(index_or_first, evidence_end_us=end)
        if index is None:
            batch = TemporalBatch(batch.window, batch.events.select(slice(0, 0)))
        return self.views_for_batch(batch)

    def views_for_batch(self, batch):
        """Construct identical features and alignment for any reader satisfying TemporalBatch."""
        v = make_views(batch, self.ds.channels, self.policy, seed=self.cfg.seed)

        def features(index):
            return materialize(
                batch, index, self.ds.channels, self.ds.normalizer, self.patches, self.periods
            )

        coords, channel, _ = coordinates(v.queries, self.ds.channels, self.periods)
        query = np.column_stack(
            (coords, np.log1p(v.queries[:, 2]), np.eye(len(self.ds.channels), dtype="<f4")[channel])
        ).astype("<f4")
        return features(v.context), query, features(v.teacher), v


class RecipeData(ViewReader):
    """Bind source views to the canonical training and evaluation schedules."""

    def __init__(self, manifest, cfg, *, supervised=False):
        super().__init__(manifest, cfg)
        self.indices = {key: [] for key in ("train", "validation", "test")}
        for i, w in enumerate(self.ds.windows):
            if self.policy.mode == "future" and not supervised:
                if (
                    self.ds.splits["mode"] == "chronological"
                    and self.evidence_end(w) > self.ds.splits["intervals"][w.split][1]
                ):
                    continue
            elif w.split == "train" and not supervised:
                # Admission for this retrospective recipe depends on history only.
                if make_views(self.ds[i], self.ds.channels, self.policy, seed=cfg.seed).reason:
                    continue
            self.indices[w.split].append(i)
        np.random.Generator(np.random.PCG64(cfg.seed)).shuffle(self.indices["train"])
        if cfg.bucket_windows > 1:
            # Bound lookahead within the seeded training order. Only the visible prefix
            # determines the sort key, including for prospective prediction.
            train = self.indices["train"]

            def visible_length(i):
                return len(
                    make_views(
                        self.ds[i], self.ds.channels, self.policy, seed=cfg.seed
                    ).context.keys
                )

            for start in range(0, len(train), cfg.bucket_windows):
                span = slice(start, start + cfg.bucket_windows)
                train[span] = sorted(train[span], key=visible_length)
        self.eval_batches = max(
            1,
            max(
                (len(self.indices[s]) + cfg.global_batch_size - 1) // cfg.global_batch_size
                for s in ("validation", "test")
            ),
        )
        self.contract = {
            "format": 1,
            "manifest": digest(manifest),
            "registry": self.ds.registry,
            "normalizer": self.ds.normalizer,
            "geometry": {
                k: v
                for k, v in asdict(cfg).items()
                if k not in ("view", "bucket_windows", "pool_weights")
            },
            "schedule": hashlib.sha256(json_bytes(self.indices)).hexdigest(),
        }
        if cfg.pool_weights and not supervised:
            self.contract["pool_weights"] = cfg.pool_weights
        if cfg.bucket_windows > 1:
            self.contract["bucket_windows"] = cfg.bucket_windows
        if cfg.view is not None and not supervised:
            self.contract["view_policy"] = cfg.view
        self.query_width = 2 * len(self.periods) + 2 + len(self.ds.channels)


_worker_source = None


def _open_worker(manifest, cfg):
    global _worker_source
    _worker_source = ViewReader(manifest, cfg)


def _worker_view(index):
    return _worker_source.views(index)


class PrefetchedViews:
    """Schedule a bounded lookahead on one data lane without advancing its committed cursor."""

    def __init__(self, data, workers):
        if type(workers) is not int or workers < 1:
            raise ValueError("view worker count must be positive")
        self.data = data
        self.capacity = 2 * workers
        self.positions = {
            i: (order, pos) for order in data.indices.values() for pos, i in enumerate(order)
        }
        self.pending = {}
        self.pool = ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_open_worker,
            initargs=(data.manifest_path, data.cfg),
        )

    def get(self, index, stride):
        if index is None:
            return self.data.views(None)
        order, pos = self.positions[index]
        next_ids = order[pos : pos + self.capacity * stride : stride]
        for stale in self.pending.keys() - set(next_ids):
            future = self.pending.pop(stale)
            if not future.cancel():
                future.result()
        for i in next_ids:
            if i not in self.pending:
                self.pending[i] = self.pool.submit(_worker_view, i)
        return self.pending.pop(index).result()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
