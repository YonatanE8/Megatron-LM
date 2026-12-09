# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Precision policy for JEPA modules containing FP32 state."""

from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32


class JepaModule(MegatronModule):
    """Carry precision annotations across device moves that replace tensors."""

    def _apply(self, fn, recurse=True):
        marked = [
            (lookup, name)
            for items, lookup in (
                (self.named_parameters(recurse=recurse), self.get_parameter),
                (self.named_buffers(recurse=recurse), self.get_buffer),
            )
            for name, tensor in items
            if getattr(tensor, "keep_in_fp32", False)
        ]
        converted = super()._apply(fn, recurse=recurse)
        for lookup, name in marked:
            mark_keep_in_fp32(lookup(name))
        return converted
