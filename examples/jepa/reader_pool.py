# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Bounded ordered workers for immutable JEPA input windows."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from examples.jepa.media import ClipDataset, ImageDataset
from examples.jepa.regular import RegularGridDataset
from examples.timeseries.data import TemporalDataset


@lru_cache(maxsize=8)
def _reader(kind, manifest, split, options):
    if kind == "image":
        return ImageDataset(manifest, split)
    if kind == "video":
        return ClipDataset(manifest, split, **dict(options))
    if kind == "regular":
        return RegularGridDataset(manifest, split)
    if kind == "temporal":
        return TemporalDataset(manifest, lazy_records=True)
    raise ValueError("unknown JEPA reader kind")


def _read(item):
    kind, manifest, split, options, index = item
    return _reader(kind, manifest, split, options)[index]


class OrderedReadPool:
    """Read one local microbatch at a time and preserve scheduled ordering."""

    def __init__(self, workers):
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("reader workers must be an integer in [1,16]")
        self.executor = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )

    def read(self, kind, manifest, split, indices, **options):
        arguments = (
            (kind, str(manifest), split, tuple(sorted(options.items())), index) for index in indices
        )
        return tuple(self.executor.map(_read, arguments))

    def close(self):
        self.executor.shutdown(cancel_futures=True)
