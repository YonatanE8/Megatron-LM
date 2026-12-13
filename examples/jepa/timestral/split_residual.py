# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Run common BF16 residual rows densely and apply the FP32 correction only to CLS rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _patch_rows(
    patches,
    update,
    weight,
    out,
    y,
    inv,
    skip_grad,
    output_grad,
    update_grad,
    partial,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.arange(0, BLOCK_WIDTH)
    offset = row[:, None] * WIDTH + columns[None, :]
    valid = (row[:, None] < ROWS) & (columns[None, :] < WIDTH)
    residual = tl.load(patches + offset, valid, 0).to(tl.float32)
    weight = tl.load(weight + columns, columns < WIDTH, 0).to(tl.float32)
    if not BACKWARD:
        update = tl.load(update + offset, valid, 0).to(tl.float32)
        summed = (residual + update).to(tl.bfloat16).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(summed * summed, 1) / WIDTH + 1.0e-6)
        tl.store(out + offset, summed, valid)
        tl.store(y + offset, summed * (rstd[:, None] * weight[None, :]), valid)
        tl.store(inv + row, rstd, row < ROWS)
    else:
        rstd = tl.load(inv + row, row < ROWS, 0)
        normalized = residual * rstd[:, None]
        upstream = tl.load(output_grad + offset, valid, 0).to(tl.float32)
        weighted_grad = upstream * weight[None, :]
        proj = tl.sum(normalized * weighted_grad, 1) / WIDTH
        skip = tl.load(skip_grad + offset, valid, 0).to(tl.float32)
        tl.store(
            update_grad + offset,
            skip + rstd[:, None] * (weighted_grad - normalized * proj[:, None]),
            valid,
        )
        tl.store(
            partial + tile * WIDTH + columns, tl.sum(upstream * normalized, 0), columns < WIDTH
        )


@triton.jit
def _cls_rows(
    cls,
    update,
    weight,
    out,
    cls_output,
    y,
    inv,
    cls_inv,
    skip_grad,
    output_grad,
    update_grad,
    cls_grad,
    partial,
    GLOBAL_SEQUENCES: tl.constexpr,
    GLOBAL_LENGTH: tl.constexpr,
    LOCAL_LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    tile = tl.program_id(0)
    sequence = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.arange(0, BLOCK_WIDTH)
    row = tl.where(
        sequence < GLOBAL_SEQUENCES,
        (sequence + 1) * GLOBAL_LENGTH - 1,
        GLOBAL_SEQUENCES * GLOBAL_LENGTH + (sequence - GLOBAL_SEQUENCES + 1) * LOCAL_LENGTH - 1,
    )
    valid = (sequence[:, None] < GLOBAL_SEQUENCES * 7) & (columns[None, :] < WIDTH)
    cls_offset = sequence[:, None] * WIDTH + columns[None, :]
    offset = row[:, None] * WIDTH + columns[None, :]
    residual = tl.load(cls + cls_offset, valid, 0).to(tl.float32)
    weight = tl.load(weight + columns, columns < WIDTH, 0).to(tl.float32)
    if not BACKWARD:
        update = tl.load(update + offset, valid, 0).to(tl.float32)
        summed = residual + update
        rstd = tl.rsqrt(tl.sum(summed * summed, 1) / WIDTH + 1.0e-6)
        tl.store(out + offset, summed, valid)
        tl.store(cls_output + cls_offset, summed, valid)
        tl.store(y + offset, summed * (rstd[:, None] * weight[None, :]), valid)
        tl.store(cls_inv + sequence, rstd, sequence < GLOBAL_SEQUENCES * 7)
        # Exclude CLS from the dense normalization gradient; this kernel supplies it.
        tl.store(inv + row, 0.0, sequence < GLOBAL_SEQUENCES * 7)
    else:
        rstd = tl.load(cls_inv + sequence, sequence < GLOBAL_SEQUENCES * 7, 0.0)
        normalized = residual * rstd[:, None]
        upstream = tl.load(output_grad + offset, valid, 0).to(tl.float32)
        weighted_grad = upstream * weight[None, :]
        proj = tl.sum(normalized * weighted_grad, 1) / WIDTH
        skip = tl.load(skip_grad + cls_offset, valid, 0).to(tl.float32)
        total = skip + rstd[:, None] * (weighted_grad - normalized * proj[:, None])
        tl.store(update_grad + offset, total, valid)
        tl.store(cls_grad + cls_offset, total, valid)
        tl.store(
            partial + tile * WIDTH + columns, tl.sum(upstream * normalized, 0), columns < WIDTH
        )


class InitialPatchResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, global_sequences, global_length, local_length):
        ctx.layout = global_sequences, global_length, local_length
        return rows.bfloat16()

    @staticmethod
    def backward(ctx, update_grad):
        # All later residual layers replace the patch-slot CLS adjoint with the
        # FP32 CLS branch. Discard that redundant slot when returning to the stem.
        global_sequences, global_length, local_length = ctx.layout
        input_grad = update_grad.clone()
        input_grad[global_length - 1 : global_sequences * global_length : global_length].zero_()
        input_grad[global_sequences * global_length + local_length - 1 :: local_length].zero_()
        return input_grad, None, None, None


class SplitResidualRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, patches, cls, update, weight, global_sequences, global_length, local_length):
        rows, width = patches.shape
        out = torch.empty_like(patches)
        cls_output = torch.empty_like(cls)
        y = torch.empty_like(update)
        v = torch.empty(rows, device=patches.device, dtype=torch.float32)
        cls_inv = torch.empty(global_sequences * 7, device=patches.device, dtype=torch.float32)
        block_width = triton.next_power_of_2(width)
        _patch_rows[(triton.cdiv(rows, 8),)](
            patches,
            update,
            weight,
            out,
            y,
            v,
            patches,
            update,
            patches,
            weight,
            rows,
            width,
            block_width,
            8,
            False,
            num_warps=4,
        )
        _cls_rows[(triton.cdiv(global_sequences * 7, 8),)](
            cls,
            update,
            weight,
            out,
            cls_output,
            y,
            v,
            cls_inv,
            cls,
            update,
            patches,
            cls,
            weight,
            global_sequences,
            global_length,
            local_length,
            width,
            block_width,
            8,
            False,
            num_warps=4,
        )
        ctx.save_for_backward(out, cls_output, weight, v, cls_inv)
        ctx.layout = global_sequences, global_length, local_length
        return out, cls_output, y

    @staticmethod
    def backward(ctx, skip_grad, cls_skip_grad, output_grad):
        patches, cls, weight, v, cls_inv = ctx.saved_tensors
        global_sequences, global_length, local_length = ctx.layout
        rows, width = patches.shape
        block_width = triton.next_power_of_2(width)
        update_grad = torch.empty_like(patches)
        cls_grad = torch.empty_like(cls)
        patch_tiles = triton.cdiv(rows, 16)
        cls_tiles = triton.cdiv(7 * global_sequences, 16)
        partial = torch.empty(
            patch_tiles + cls_tiles, width, device=patches.device, dtype=torch.float32
        )
        output_grad = output_grad.contiguous()
        _patch_rows[(patch_tiles,)](
            patches,
            output_grad,
            weight,
            patches,
            output_grad,
            v,
            skip_grad.contiguous(),
            output_grad,
            update_grad,
            partial,
            rows,
            width,
            block_width,
            16,
            True,
            num_warps=8,
        )
        _cls_rows[(cls_tiles,)](
            cls,
            output_grad,
            weight,
            patches,
            cls,
            output_grad,
            v,
            cls_inv,
            cls_skip_grad.contiguous(),
            output_grad,
            update_grad,
            cls_grad,
            partial[patch_tiles:],
            global_sequences,
            global_length,
            local_length,
            width,
            block_width,
            16,
            True,
            num_warps=8,
        )
        # The two BF16 branches share the patch gradient. Every subsequent
        # residual layer reads the separate FP32 adjoint at CLS positions.
        return update_grad, cls_grad, update_grad, partial.sum(0), None, None, None
