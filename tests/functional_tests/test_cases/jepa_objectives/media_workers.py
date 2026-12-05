# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Check independent reader workers and threaded transforms on immutable media."""

import argparse
import json
from pathlib import Path

import torch

from examples.jepa.config import read_profile
from examples.jepa.reader_pool import OrderedReadPool
from examples.jepa.shared_training import SharedProfile, SharedTraining


def check(profile_path, manifest):
    """Confirm exact ordered bytes before copying public input to the training device."""
    preset = read_profile(profile_path)
    configurations = ((0, 0), (0, 4), (2, 4))
    original = None
    for workers, threads in configurations:
        config = SharedProfile(**{**preset, "view_threads": threads, "shape_batching": True})
        runner = SharedTraining(manifest, config)
        try:
            if workers:
                runner.reader_pool = OrderedReadPool(workers)
            count = min(4, runner.size)
            schedule = tuple((index, draw) for draw, index in enumerate(reversed(range(count))))
            batch = runner._microbatch("train", schedule, 17, 93, device="cpu")
            if original is None:
                original = batch
            else:
                assert (batch.samples, batch.queries) == (original.samples, original.queries)
                for actual, expected in zip(batch.views, original.views, strict=True):
                    assert (actual.key, actual.token_ids, actual.coordinates) == (
                        expected.key,
                        expected.token_ids,
                        expected.coordinates,
                    )
                    torch.testing.assert_close(actual.payload, expected.payload, atol=0, rtol=0)
        finally:
            if runner.reader_pool is not None:
                runner.reader_pool.close()
            if runner.transform_pool is not None:
                runner.transform_pool.shutdown(cancel_futures=True)
    return {
        "profile": preset["profile"],
        "samples": original.real_count,
        "views": len(original.views),
        "worker_thread_layouts": configurations,
        "exact_pixels_and_keys": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.profile, args.manifest), sort_keys=True))


if __name__ == "__main__":
    main()
