# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Inject an unexpected end of one data lane in the normal distributed trainer."""

import argparse
from pathlib import Path

from examples.timeseries.callbacks import MomentumCallback
from examples.timeseries.pretrain_jepa import Pretraining, launch
from examples.timeseries.runner import RecipeData, SmokeConfig
from megatron.core import parallel_state


class TruncatedSource(Pretraining):
    def read_input(self, index):
        if parallel_state.get_data_parallel_rank() == 0:
            raise EOFError("truncated temporal acceptance fixture")
        return super().read_input(index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    opts, rest = parser.parse_known_args()
    data = RecipeData(
        opts.data_manifest, SmokeConfig.read(opts.run_config), distributed_launch=True
    )
    launch(TruncatedSource(data), data, opts, rest, callbacks=[MomentumCallback()])
