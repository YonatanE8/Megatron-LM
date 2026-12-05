# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Change supported validation labels without changing training bytes or queries."""

from dataclasses import replace

from examples.jepa import pretrain
from examples.jepa.shared_training import SharedTraining


class PermutedValidationTargets(SharedTraining):
    """Rotate observed power targets within each validation forward."""

    def _targets(self, batch, split):
        records = super()._targets(batch, split)
        if split != "validation":
            return records
        supported = tuple(
            key
            for key, (raw, _) in records.items()
            if key.coordinate == (0,) and raw is not None and bool(raw.valid.item())
        )
        if len(supported) < 2:
            return records
        validation = records.copy()
        for key, source in zip(supported, (*supported[1:], *supported[:1]), strict=True):
            raw, latent = records[key]
            validation[key] = replace(raw, values=records[source][0].values), latent
        return validation


if __name__ == "__main__":
    pretrain.SharedTraining = PermutedValidationTargets
    pretrain.main()
