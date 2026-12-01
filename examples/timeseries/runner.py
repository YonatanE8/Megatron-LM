# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Finite deterministic external iteration and smoke-recipe configuration."""

import fcntl
import hashlib
import json
import multiprocessing
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from examples.timeseries.data import TemporalDataset, digest, json_bytes
from megatron.temporal_data.features import coordinates, materialize
from megatron.temporal_data.patches import PatchPolicy, index_patches
from megatron.temporal_data.schema import SchemaError, TemporalBatch, int64
from megatron.temporal_data.views import ViewPolicy, make_views, scheduled_context, selection_seed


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
    attention_budget: int | None = None
    predictor_attention_dropout: float | None = None
    predictor_hidden_dropout: float | None = None
    channel_widths_us: dict[str, int] | None = None

    @classmethod
    def read(cls, path):
        """Load and validate the versioned public-data training recipe."""
        with open(path, encoding="utf8") as stream:
            cfg = cls(**yaml.safe_load(stream))
        if (
            int64(cfg.version, "recipe version") != 1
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
        for value in (cfg.predictor_attention_dropout, cfg.predictor_hidden_dropout):
            if value is not None and (type(value) not in (int, float) or not 0 <= value < 1):
                raise ValueError("predictor dropout must be in [0,1)")
        if cfg.attention_budget is not None and (
            type(cfg.attention_budget) is not int or cfg.attention_budget <= 0
        ):
            raise ValueError("attention_budget must be positive")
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
        self,
        indices,
        *,
        rank,
        size,
        global_batch,
        committed=None,
        eval_batches=None,
        micro_batch=1,
        epoch_order=None,
    ):
        self.indices = tuple(indices)
        self.epoch_order = epoch_order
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
        indices = self.indices
        if self.committed is not None:
            start = self.committed()
            if start != self.last_commit:
                self.last_commit, self.micro = start, 0
            if self.epoch_order is not None:
                if not indices:
                    raise ValueError("training split has no admitted windows")
                epoch, start = divmod(start, len(indices))
                indices = self.epoch_order(epoch)
            if start >= len(indices):
                raise StopIteration
            if self.micro >= self.microbatches:
                raise RuntimeError("external iterator advanced beyond uncommitted batch")
            position = start + self.rank + self.micro * self.size * self.micro_batch
            self.micro += 1
        else:
            position = self.micro * self.size * self.micro_batch + self.rank
            self.micro = (self.micro + 1) % (self.eval_batches * self.microbatches)
        positions = range(position, position + self.micro_batch * self.size, self.size)
        windows = tuple(indices[i] if i < len(indices) else None for i in positions)
        return windows[0] if self.micro_batch == 1 else windows


class ViewReader:
    """Materialize independent deterministic CPU views from an immutable recording index."""

    def __init__(self, manifest, cfg):
        self.manifest_path = manifest
        self.ds = TemporalDataset(manifest, lazy_records=True)
        self.cfg = cfg
        widths = {c: cfg.cell_minutes * 60_000_000 for c in self.ds.channels}
        overrides = cfg.channel_widths_us
        if overrides is not None:
            if not isinstance(overrides, dict) or overrides.keys() - {str(c) for c in widths}:
                raise SchemaError("channel_widths_us requires registered channel IDs as strings")
            widths.update((int(cid), width) for cid, width in overrides.items())
        self.patches = PatchPolicy(widths, cfg.slots, cfg.max_tokens)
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
        """Build context, query and teacher inputs for the scheduled epoch and window."""
        epoch, index_or_first = divmod(0 if index is None else index, len(self.ds.windows))
        w = self.ds.windows[index_or_first]
        end = self.evidence_end(w) if self.policy.mode == "future" and index is not None else w.b_us
        batch = self.ds.read_window(index_or_first, evidence_end_us=end)
        if index is None:
            batch = TemporalBatch(batch.window, batch.events.select(slice(0, 0)))
        return self.views_for_batch(batch, epoch=epoch)

    def views_for_batch(self, batch, *, epoch=0):
        """Construct identical features and alignment for any reader satisfying TemporalBatch."""
        v = make_views(
            batch,
            self.ds.channels,
            replace(self.policy, epoch=self.policy.epoch + epoch),
            seed=self.cfg.seed,
        )

        def features(index):
            return materialize(
                batch, index, self.ds.channels, self.ds.normalizer, self.patches, self.periods
            )

        coords, channel, _ = coordinates(v.queries, self.ds.channels, self.periods)
        query = np.zeros((len(coords), coords.shape[1] + 1 + len(self.ds.channels)), dtype="<f4")
        query[:, : coords.shape[1]] = coords
        query[:, coords.shape[1]] = np.log1p(v.queries[:, 2])
        query[np.arange(len(coords)), coords.shape[1] + 1 + channel] = 1
        return features(v.context), query, features(v.teacher), v


class RecipeData(ViewReader):
    """Bind source views to the canonical training and evaluation schedules."""

    def __init__(self, manifest, cfg, *, supervised=False, distributed_launch=False):
        super().__init__(manifest, cfg)
        manifest_hash = digest(manifest)
        self._cache_epoch = None
        identity = {
            "version": 2,
            "manifest": manifest_hash,
            "view": asdict(self.policy),
            "seed": cfg.seed,
            "supervised": supervised,
            "attention_budget": cfg.attention_budget,
        }
        admission = self._admission_index(identity, supervised, distributed_launch)
        self.lengths = admission["lengths"]
        self.rejected = admission["rejected"]
        self._orders = admission["indices"]
        self.indices = {**self._orders, "train": self.train_order(0)}
        self.eval_batches = max(
            1,
            max(
                (len(self.indices[s]) + cfg.global_batch_size - 1) // cfg.global_batch_size
                for s in ("validation", "test")
            ),
        )
        self.contract = {
            "format": 1,
            "manifest": manifest_hash,
            "registry": self.ds.registry,
            "normalizer": self.ds.normalizer,
            "geometry": {
                k: v
                for k, v in asdict(cfg).items()
                if (k != "channel_widths_us" or v)
                and k
                not in (
                    "view",
                    "bucket_windows",
                    "pool_weights",
                    "attention_budget",
                    "predictor_attention_dropout",
                    "predictor_hidden_dropout",
                )
            },
            "schedule": hashlib.sha256(json_bytes(self.indices)).hexdigest(),
        }
        self.contract["epoch_schedule"] = {
            "version": 1,
            "windows": len(self.indices["train"]),
            "view_seed": "pcg64-length-prefixed-v1",
        }
        if cfg.attention_budget is not None:
            self.contract["attention_budget"] = cfg.attention_budget
        if cfg.pool_weights and not supervised:
            self.contract["pool_weights"] = cfg.pool_weights
        if cfg.bucket_windows > 1:
            self.contract["bucket_windows"] = cfg.bucket_windows
        if cfg.view is not None and not supervised:
            self.contract["view_policy"] = cfg.view
        self.query_width = 2 * len(self.periods) + 2 + len(self.ds.channels)

    def _admission_index(self, identity, supervised, distributed_launch):
        world = int(os.getenv("WORLD_SIZE", "1"))
        if world == 1 and not os.getenv("MEGATRON_TEMPORAL_INDEX_DIR"):
            return self._admission(supervised)
        directory = Path(
            os.getenv(
                "MEGATRON_TEMPORAL_INDEX_DIR",
                Path(tempfile.gettempdir()) / f"megatron-temporal-{os.getuid()}",
            )
        )
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = hashlib.sha256(json_bytes(identity)).hexdigest()
        path = directory / (key + ".json")

        def read_or_build():
            with (directory / (key + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists():
                    index = self._admission(supervised)
                    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as staged:
                        staged.write(json_bytes(index))
                        staged.flush()
                        os.fsync(staged.fileno())
                    os.replace(staged.name, path)
                return path.read_bytes()

        if not distributed_launch or world == 1:
            return json.loads(read_or_build())
        from datetime import timedelta

        from torch.distributed import FileStore

        # Megatron constructs its groups after configuration. The torchrun workers
        # share admission metadata here before model creation and restore validation.
        launch = [
            os.environ.get(k)
            for k in (
                "TORCHELASTIC_RUN_ID",
                "TORCHELASTIC_RESTART_COUNT",
                "MASTER_ADDR",
                "MASTER_PORT",
            )
        ]
        session = hashlib.sha256(json_bytes([key, launch])).hexdigest()
        store = FileStore(str(directory / (session + ".rendezvous")), world)
        store.set_timeout(timedelta(minutes=10))
        if int(os.environ["RANK"]) == 0:
            try:
                content = read_or_build()
            except Exception as exc:
                store.set("admission", b"E" + str(exc).encode())
                raise
            store.set("admission", b"S" + content)
        message = store.get("admission")
        if not message.startswith(b"S"):
            raise ValueError(f"temporal admission failed on rank zero: {message[1:].decode()}")
        return json.loads(message[1:])

    def _admission(self, supervised):
        indices = {s: [] for s in ("train", "validation", "test")}
        rejected = Counter()
        lengths = []
        for i, w in enumerate(self.ds.windows):
            length = None
            reason = ""
            if (
                not supervised
                and self.policy.mode == "future"
                and self.ds.splits["mode"] == "chronological"
                and self.evidence_end(w) > self.ds.splits["intervals"][w.split][1]
            ):
                reason = "split_horizon"
            else:
                try:
                    future = not supervised and self.policy.mode == "future"
                    batch = self.ds.read_window(
                        i, evidence_end_us=self.evidence_end(w) if future else None
                    )
                    if future:
                        prefix, queries = scheduled_context(batch, self.ds.channels, self.policy)
                        sc, sq = len(prefix.keys), len(queries)
                        st = sq * self.policy.teacher_subpatch_cap
                    elif supervised:
                        e = batch.events
                        idx = index_patches(
                            e,
                            w,
                            self.patches,
                            include=e.available_time_known
                            & (e.available_time_us <= w.origin_us)
                            & (e.event_time_us <= w.origin_us),
                        )
                        sc, st, sq = len(idx.keys), 0, 0
                    else:
                        plan = make_views(batch, self.ds.channels, self.policy, seed=self.cfg.seed)
                        sc, st, sq = (
                            len(plan.context.keys),
                            len(plan.teacher.keys),
                            len(plan.queries),
                        )
                        if w.split == "train":
                            reason = plan.reason
                    length = [sc, st, sq]
                    # For later retrospective epochs, branches can span the unmasked window.
                    work = sc**2 + st**2 + (sc + sq) ** 2
                    if (
                        self.cfg.attention_budget is not None
                        and not supervised
                        and self.policy.mode != "future"
                    ):
                        total = len(index_patches(batch.events, w, self.patches).keys)
                        work = max(work, 3 * total**2)
                    if self.cfg.attention_budget is not None and work > self.cfg.attention_budget:
                        reason = "attention_budget"
                except SchemaError as exc:
                    if "budget exceeded" not in str(exc):
                        raise
                    reason = "patch_budget"
            lengths.append(length)
            if reason:
                rejected[f"{w.split}/{reason}"] += 1
            else:
                indices[w.split].append(i)
        for split in ("validation", "test"):
            indices[split].sort(
                key=lambda i: (self.ds.windows[i].origin_us, self.ds.windows[i].window_id)
            )
        return {"indices": indices, "lengths": lengths, "rejected": dict(rejected)}

    def train_order(self, epoch):
        """Encode logical epoch in the sample ID passed to every rank and reader."""
        if self._cache_epoch != epoch:
            train = self._orders["train"].copy()
            seed = (
                self.cfg.seed
                if epoch == 0
                else selection_seed(self.cfg.seed, epoch, "train", 0, "order-v1")
            )
            np.random.Generator(np.random.PCG64(seed)).shuffle(train)
            span = self.cfg.bucket_windows
            if span > 1:
                for start in range(0, len(train), span):
                    train[start : start + span] = sorted(
                        train[start : start + span], key=lambda i: self.lengths[i][0]
                    )
            self._train_order = [epoch * len(self.ds.windows) + i for i in train]
            self._cache_epoch = epoch
        return self._train_order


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
        """Return the requested view and prefetch subsequent windows for this data lane."""
        if index is None:
            return self.data.views(None)
        epoch, physical = divmod(index, len(self.data.ds.windows))
        if epoch and self.data.ds.windows[physical].split == "train":
            order = self.data.train_order(epoch)
            if getattr(self, "_epoch", None) != epoch:
                self._epoch = epoch
                self._epoch_positions = {i: p for p, i in enumerate(order)}
            pos = self._epoch_positions[index]
        else:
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
        """Wait for running reads and cancel queued work."""
        self.pool.shutdown(wait=True, cancel_futures=True)
