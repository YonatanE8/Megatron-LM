# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Global sum/count reduction with locally empty owners and large integer support."""

import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.training import _supervision_report, _supervision_totals
from tests.unit_tests.test_utilities import Utils


def test_supervision_totals_across_actual_dp():
    Utils.initialize_model_parallel(1, 1)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        rank = pg.dp.rank()
        assert pg.dp.size() >= 2
        device = torch.device("cuda", torch.cuda.current_device())
        x = torch.tensor(1.0, device=device, dtype=torch.float64)
        for counts, expected in [((1, 3), 4), ((2**24, 1), 2**24 + 1), ((0, 0), 0)]:
            reports = [
                {
                    "loss": (
                        x * (1 if rank == 0 else 0),
                        torch.tensor(counts[0] if rank == 0 else 0, device=device),
                    )
                },
                {
                    "loss": (
                        x * (9 if rank == 1 else 0),
                        torch.tensor(counts[1] if rank == 1 else 0, device=device),
                    )
                },
            ]
            if not expected:
                reports = [{"loss": (x * 0, s["loss"][1])} for s in reports]
            value, count = _supervision_totals(reports, "loss", pg, device)
            output = _supervision_report("loss", value, count)
            assert output["loss-sum"].item() == (10 if expected else 0)
            assert output["loss-has-support"].item() == int(expected > 0)
            assert output["loss-count"].item() == expected
            assert output["loss"].item() == (10 / expected if expected else 0.0)
    finally:
        Utils.destroy_model_parallel()
