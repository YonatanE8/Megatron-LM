# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Same-time LeVJEPA clip views and deterministic patch keep sets."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from examples.jepa.image_views import ImageCrop, draw_crop, render_crop, transform
from megatron.core.models.jepa.multiview import PublicView, ViewKey, ViewRole
from megatron.core.models.vision.jepa_video import RetainedVideoPatches

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def retained_patches(key, *, frames, grid, keep, profile, seed, epoch, per_frame=False):
    """Preserve the two source rounding conventions and actual flattened IDs."""
    if profile not in ("v1", "v2", "v16") or not 0 < keep <= 1:
        raise ValueError("video drop requires a supported profile and keep fraction in (0,1]")
    height, width = grid
    spatial = height * width
    if not min(frames, height, width):
        raise ValueError("video patch grid may not be empty")
    if profile in ("v1", "v16"):
        if per_frame:
            raise ValueError(f"{profile} drop is defined across the clip")
        n = max(1, round(frames * spatial * keep))
    else:
        n = frames * math.ceil(spatial * keep)
    if not per_frame:
        return key.retain(
            tuple((i,) for i in range(frames * spatial)), n, run_seed=seed, epoch=epoch
        )
    return tuple(
        index
        for frame in range(frames)
        for index in key.retain(
            tuple((i,) for i in range(frame * spatial, (frame + 1) * spatial)),
            n // frames,
            run_seed=seed,
            epoch=epoch,
            transform=f"video_drop_frame_{frame}",
        )
    )


def _aligned_crop(x, box, size, ratio):
    """Average aligned bilinear ROI samples on a regularly subdivided pixel grid."""
    left, top, right, bottom = box
    n = size * ratio
    pixel = torch.arange(n, dtype=torch.float32, device=x.device) + 0.5
    yy = (top + (bottom - top) * pixel / n) * (2 / x.size(-2)) - 1
    xx = (left + (right - left) * pixel / n) * (2 / x.size(-1)) - 1
    y, u = torch.meshgrid(yy, xx, indexing="ij")
    grid = torch.stack((u, y), dim=-1).unsqueeze(0).expand(x.size(0), -1, -1, -1)
    output = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return F.avg_pool2d(output, ratio, stride=ratio)


def _float_frames(frames):
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255


def _normalize_rgb(rgb):
    mean = rgb.new_tensor(MEAN)[None, :, None, None]
    std = rgb.new_tensor(STD)[None, :, None, None]
    return (rgb - mean) / std


def _retained_v1_crop(source, crop, size, patch, coordinates):
    """Render only frames with retained patches and normalize those RGB values."""
    positions = np.asarray(coordinates, dtype=np.int64)
    selected = np.empty((len(positions), 3, patch, patch), dtype=np.uint8)
    grid = size // patch
    for frame in np.unique(positions[:, 0]):
        owners = np.flatnonzero(positions[:, 0] == frame)
        rendered = render_crop(source[frame], crop, size, resample=Image.Resampling.BICUBIC)
        patches = np.asarray(rendered).reshape(grid, patch, grid, patch, 3).transpose(0, 2, 4, 1, 3)
        selected[owners] = patches[positions[owners, 1], positions[owners, 2]]
    rgb = torch.from_numpy(selected).float() / 255
    pixels = _normalize_rgb(rgb).flatten(1)
    return RetainedVideoPatches(pixels, torch.from_numpy(positions), len(source), grid)


def _view_pixels(
    frames, key, *, profile, seed, epoch, size, scale, crop_source, retained, patch_size
):
    local = key.role == ViewRole.LOCAL
    if profile == "v1":
        crop = draw_crop(
            frames[0],
            key,
            seed=seed,
            epoch=epoch,
            scale=scale,
            jitter_strength=(0.4, 0.4, 0.2, 0.1),
            blur_probability=0,
            solarize_probability=0,
        )
        if not local:
            crop = ImageCrop(crop.left, crop.top, crop.right, crop.bottom)
        source = frames if crop_source is None else crop_source
        if retained is not None:
            return _retained_v1_crop(source, crop, size, patch_size, retained)
        rgb = torch.stack(
            [
                transform(frame, crop, size, normalize=False, resample=Image.Resampling.BICUBIC)
                for frame in source
            ]
        )
    else:
        height, width = frames.shape[1:3]
        geometry = np.random.default_rng(key.seed(seed, epoch, "video_aligned_crop"))
        area = height * width * geometry.uniform(*scale)
        r = math.exp(geometry.uniform(math.log(3 / 4), math.log(4 / 3)))
        w, h = min(width, math.sqrt(area * r)), min(height, math.sqrt(area / r))
        left, top = geometry.uniform(0, width - w), geometry.uniform(0, height - h)
        x = _float_frames(frames) if crop_source is None else crop_source
        ratio = max(1, math.ceil(math.sqrt(scale[1] * height * width * (4 / 3)) / size))
        rgb = _aligned_crop(x, (left, top, left + w, top + h), size, ratio)
        photo = np.random.default_rng(key.seed(seed, epoch, "video_photometric"))
        if photo.random() < 0.5:
            rgb = rgb.flip(-1)
        gray = rgb.new_tensor((0.299, 0.587, 0.114))[None, :, None, None]
        if local and photo.random() < 0.8:
            brightness, contrast = photo.uniform(0.6, 1.4, size=2).tolist()
            saturation = photo.uniform(0.8, 1.2)
            rgb = (rgb * brightness).clamp(0, 1)
            mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
            rgb = (mean + contrast * (rgb - mean)).clamp(0, 1)
            luminance = (rgb * gray).sum(1, keepdim=True)
            rgb = (luminance + saturation * (rgb - luminance)).clamp(0, 1)
        if local and photo.random() < 0.2:
            rgb = (rgb * gray).sum(1, keepdim=True).expand_as(rgb)
        if retained is not None:
            grid = size // patch_size
            ids = tuple((frame * grid + row) * grid + col for frame, row, col in retained)
            kept = RetainedVideoPatches.from_clip(rgb, ids, patch_size)
            pixels = _normalize_rgb(kept.pixels.reshape(-1, 3, patch_size, patch_size)).flatten(1)
            return RetainedVideoPatches(pixels, kept.positions, kept.frames, kept.grid_height)
    return _normalize_rgb(rgb)


def video_views(
    frames,
    sample,
    *,
    profile,
    seed,
    epoch,
    global_size,
    local_size,
    local_views,
    patch_size=16,
    keep=0.05,
    per_frame=False,
    reuse_source=False,
    pack_patches=False,
):
    """Crop one scheduled interval with fixed per-view photometric parameters."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("video view expects canonical uint8 [T,H,W,3] frames")
    if not len(frames) or any(
        size < patch_size or size % patch_size for size in (global_size, local_size)
    ):
        raise ValueError("video crops must be nonempty and divisible by patch size")
    crop_source = None
    if reuse_source:
        crop_source = (
            tuple(Image.fromarray(frame) for frame in frames)
            if profile == "v1"
            else _float_frames(frames)
        )
    views = []
    for ordinal in range(local_views + 1):
        role = ViewRole.GLOBAL if ordinal == 0 else ViewRole.LOCAL
        key = ViewKey(sample, ordinal, role, f"levjepa_video_{profile}")
        size = global_size if ordinal == 0 else local_size
        scale = (0.8, 1.0) if ordinal == 0 else (0.02, 0.4)
        grid = size // patch_size
        token_ids = retained_patches(
            key,
            frames=len(frames),
            grid=(grid, grid),
            keep=keep,
            profile=profile,
            seed=seed,
            epoch=epoch,
            per_frame=per_frame,
        )
        coordinates = tuple((i // grid**2, (i % grid**2) // grid, i % grid) for (i,) in token_ids)
        pixels = _view_pixels(
            frames,
            key,
            profile=profile,
            seed=seed,
            epoch=epoch,
            size=size,
            scale=scale,
            crop_source=crop_source,
            retained=coordinates if pack_patches else None,
            patch_size=patch_size,
        )
        views.append(
            PublicView(
                key,
                token_ids,
                pixels,
                coordinates=coordinates,
                readout_position=len(token_ids) if profile == "v2" else 0,
            )
        )
    return tuple(views)
