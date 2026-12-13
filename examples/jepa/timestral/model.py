# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Timestral's two-axis encoder with a LeVJEPA readout and no forecast tokens."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .parallel import project_views


@dataclass(frozen=True)
class Architecture:
    width: int = 768
    layers: int = 24
    heads: int = 12
    hidden: int = 2048
    patch: int = 32
    projection: int = 256
    projector_hidden: int = 2048


def patch_features(x, patch):
    """Causal end-of-patch sample moments over observed values in each input window."""
    values = x.float().unflatten(-1, (-1, patch))
    valid = values.isfinite()
    clean = values.masked_fill(~valid, 0)
    # Center first for series with large offsets and small variance.
    doubles = clean.double()
    count = valid.sum(-1).cumsum(-1).clamp_min(1)
    anchor = doubles.flatten(-2).gather(-1, valid.flatten(-2).int().argmax(-1, keepdim=True))
    centered = (doubles - anchor.unsqueeze(-1)).masked_fill(~valid, 0)
    total = centered.sum(-1).cumsum(-1)
    mean = total / count
    m2 = centered.square().sum(-1).cumsum(-1) - total * mean
    std = (m2.clamp_min(0) / (count - 1).clamp_min(1)).sqrt().clamp_min(1e-6)
    scaled = ((centered - mean.unsqueeze(-1)) / std.unsqueeze(-1)).asinh().float()
    return torch.cat((scaled.masked_fill(~valid, 0), (~valid).float()), -1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.gate = nn.Linear(c.width, c.width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)

    def forward(self, x, rotary=None, segments=None):
        batch, length, width = x.shape
        qkv = self.qkv(x)
        gate = self.gate(x)
        q, k, v = qkv.reshape(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        if rotary is not None:
            cos, sin = rotary
            q, k = [
                t * cos + torch.cat((-t.chunk(2, -1)[1], t.chunk(2, -1)[0]), -1) * sin
                for t in (q, k)
            ]
        if segments is None:
            # Flash backward rounds the sequence dimension up to a tile. Its scratch
            # indices can overflow int32 even though the four-variate input itself fits.
            padded_length = 128 * ((length + 127) // 128)
            padded_dim = 32 * ((q.size(-1) + 31) // 32)
            max_batch = max(1, (2**31 - 1) // (self.heads * padded_length * padded_dim))
            if (
                rotary is None
                and q.is_cuda
                and q.dtype in (torch.float16, torch.bfloat16)
                and batch > max_batch
            ):
                y = torch.cat(
                    [
                        F.scaled_dot_product_attention(qi, ki, vi)
                        for qi, ki, vi in zip(
                            q.split(max_batch), k.split(max_batch), v.split(max_batch)
                        )
                    ]
                )
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=rotary is not None)
        else:
            # GEMMs span every view; attention stays inside each view. Folding
            # the six equal-length locals into batch avoids a dense block mask.
            global_len, local_len = segments
            global_y = F.scaled_dot_product_attention(
                q[:, :, :global_len], k[:, :, :global_len], v[:, :, :global_len], is_causal=True
            )
            locals_qkv = [
                t[:, :, global_len:]
                .unflatten(2, (-1, local_len))
                .transpose(1, 2)
                .reshape(-1, self.heads, local_len, t.shape[-1])
                for t in (q, k, v)
            ]
            local_y = F.scaled_dot_product_attention(*locals_qkv, is_causal=True)
            local_y = local_y.unflatten(0, (batch, -1)).transpose(1, 2).flatten(2, 3)
            y = torch.cat((global_y, local_y), 2)
        return self.out(y.transpose(1, 2).reshape(batch, length, width) * gate.sigmoid())


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class Block(nn.Module):
    def __init__(self, c, variate):
        super().__init__()
        self.bf16_patch_residual = False
        self.time = Attention(c)
        self.time_norm = RMSNorm(c.width, eps=1e-6)
        self.variate = Attention(c) if variate else None
        if variate:
            self.variate_norm = RMSNorm(c.width, eps=1e-6)
        self.mlp_norm = RMSNorm(c.width, eps=1e-6)
        self.gate_up = nn.Linear(c.width, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.width, bias=False)

    def forward(self, x, rotary, segments=None, *, hopper=False, previous=None):
        if hopper:
            from .hopper import run_hopper_block

            return run_hopper_block(self, x, previous, rotary, segments)
        if x.ndim == 2:
            from .short_views import run_block

            return run_block(self, x, rotary, segments)
        b, v, t, d = x.shape
        time_x = self.time_norm(x).to(x.dtype).reshape(b * v, t, d)
        x = x + self.time(time_x, rotary, segments).reshape_as(x)
        if self.variate is not None:
            var_x = self.variate_norm(x).to(x.dtype).transpose(1, 2).reshape(b * t, v, d)
            x = x + self.variate(var_x).reshape(b, t, v, d).transpose(1, 2)
        gate, up = self.gate_up(self.mlp_norm(x).to(x.dtype)).chunk(2, -1)
        return x + self.down(gate * F.silu(up))


class Encoder(nn.Module):
    def __init__(self, c, fp32_residual=False):
        super().__init__()
        self.c = c
        self.fp32_residual = fp32_residual
        self.bf16_fp16_residual = False
        self.recompute_blocks = False
        self.embed_hidden = nn.Linear(2 * c.patch, 4 * c.width)
        self.embed_out = nn.Linear(4 * c.width, c.width)
        self.embed_skip = nn.Linear(2 * c.patch, c.width)
        self.cls = nn.Parameter(torch.zeros(1, 1, 1, c.width))
        self.blocks = nn.ModuleList(Block(c, i % 4 == 3) for i in range(c.layers))
        self.norm = RMSNorm(c.width, eps=1e-6)
        head = c.width // c.heads
        freq = torch.zeros(head // 2)
        freq[: head // 4] = 10000 ** (-torch.arange(0, head // 2, 2).float() / (head // 2))
        self.register_buffer("frequencies", freq, persistent=False)

    def tokens(self, features):
        """Embed [view batch, variate, retained patch, 2 * patch] and append CLS."""
        x = self.embed_skip(features) + self.embed_out(F.silu(self.embed_hidden(features)))
        b, v, t, d = x.shape
        # Placing CLS last makes its all-token visibility and the no-patch-to-CLS
        # rule exactly triangular. Its rotary coordinate stays separate from data.
        x = torch.cat((x, self.cls.to(x.dtype).expand(b, v, 1, d)), dim=2)
        # Small BF16 residual additions otherwise accumulate rounding through all 24 layers.
        return x.float() if self.fp32_residual and x.dtype in (torch.bfloat16, torch.float16) else x

    def transform(self, x, positions, segments=None):
        v = x.size(1)
        phase = positions.float().unsqueeze(-1) * self.frequencies
        phase = torch.cat((phase, phase), -1).repeat_interleave(v, dim=0).unsqueeze(1)
        rotary = (phase.cos().to(x.dtype), phase.sin().to(x.dtype))
        for block in self.blocks:
            if self.recompute_blocks:
                from torch.utils.checkpoint import checkpoint

                x = checkpoint(
                    block, x, rotary, segments, use_reentrant=False, preserve_rng_state=False
                )
            else:
                x = block(x, rotary, segments)
        return x

    def forward(self, features, positions):
        x = self.transform(self.tokens(features), F.pad(positions, (0, 1)))
        return self.norm(x[:, :, -1]).mean(1)


class ReadoutProjector(nn.Sequential):
    def forward(self, readouts):
        # Keep the small projector and its batch normalization in master-weight precision.
        with torch.autocast(readouts.device.type, enabled=False):
            return super().forward(readouts.to(self[0].weight.dtype))


class TrainingModel(nn.Module):
    def __init__(self, c, readout="fp32"):
        super().__init__()
        self.window_group = None
        self.encoder = Encoder(c, fp32_residual=readout != "legacy")
        projector = nn.Sequential if readout == "legacy" else ReadoutProjector
        self.projector = projector(
            nn.Linear(c.width, c.projector_hidden),
            nn.BatchNorm1d(c.projector_hidden),
            nn.GELU(),
            nn.Linear(c.projector_hidden, c.projection),
        )

        if readout != "legacy":
            nn.init.trunc_normal_(self.encoder.cls, std=0.02)

    def forward(self, features, indices, packed=False, short_views=False, selected_views=None):
        if short_views or selected_views is not None:
            from .short_views import encode_views

            return encode_views(self, features, indices, selected_views=selected_views)
        # All seven views use independent ordered draws from the same interval.
        # The six locals use subintervals of that interval and are batched together.
        results, positions = [], []
        for idx in indices:
            b, views, t = idx.shape
            batch = torch.arange(b, device=idx.device)[:, None, None]
            selected = features.transpose(1, 2)[batch, idx].permute(0, 1, 3, 2, 4).flatten(0, 1)
            if packed:
                tokens = self.encoder.tokens(selected).unflatten(0, (b, views))
                results.append(tokens.transpose(1, 2).flatten(2, 3))
                positions.append(F.pad(idx, (0, 1)).flatten(1))
            else:
                results.append(
                    self.encoder(selected, idx.reshape(b * views, t)).reshape(b, views, -1)
                )
        if packed:
            g, local = (idx.size(-1) + 1 for idx in indices)
            hidden = self.encoder.transform(
                torch.cat(results, 2), torch.cat(positions, 1), (g, local)
            )
            cls = torch.cat((hidden[:, :, g - 1 : g], hidden[:, :, g + local - 1 :: local]), 2)
            readouts = self.encoder.norm(cls).mean(1)
        else:
            readouts = torch.cat(results, dim=1)
        return project_views(self, readouts)


def view_indices(batch, patches, device, keep=0.05):
    local = max(1, patches // 2)
    starts = torch.randint(patches - local + 1, (batch, 6, 1), device=device)

    def draw(views, length):
        count = max(1, round(length * keep))
        return torch.rand(batch, views, length, device=device).topk(count).indices.sort().values

    return draw(1, patches), starts + draw(6, local)


def sigreg(z, directions):
    """N-scaled Epps–Pulley statistic, averaged over views and unit directions."""
    knots = torch.linspace(0, 3, 17, device=z.device)
    phi = (-0.5 * knots.square()).exp()
    angles = (z.float() @ F.normalize(directions.float(), dim=0)).unsqueeze(-1) * knots
    error = (angles.cos().mean(0) - phi).square() + angles.sin().mean(0).square()
    return 2 * z.size(0) * torch.trapezoid(error * phi, knots).mean()


def objective(z, directions, regularizer=sigreg):
    agreement = (z[:, 1:] - z[:, :1]).square().mean()
    gaussian = regularizer(z, directions)
    return agreement + 0.06 * gaussian, agreement, gaussian
