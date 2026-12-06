# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Deterministic LeJEPA crop draws over canonical RGB image bytes."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from megatron.core.models.jepa.multiview import PublicView, ViewKey, ViewRole

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ImageCrop:
    """Original image rectangle and its photometric transform draws."""

    left: int
    top: int
    right: int
    bottom: int
    flip: bool = False
    jitter: tuple = ()
    grayscale: bool = False
    blur: float | None = None
    solarize: bool = False


def draw_crop(
    image,
    key,
    *,
    seed,
    epoch,
    scale,
    jitter_strength=(0.8, 0.8, 0.8, 0.2),
    blur_probability=0.5,
    solarize_probability=0.2,
):
    """Sample geometry and photometric parameters in independent seed domains."""
    height, width = image.shape[:2]
    geometry = np.random.default_rng(key.seed(seed, epoch, "image_crop"))
    low, high = 3 / 4, 4 / 3
    for _ in range(10):
        area = geometry.uniform(*scale) * width * height
        ratio = math.exp(geometry.uniform(math.log(low), math.log(high)))
        w, h = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
        if 0 < w <= width and 0 < h <= height:
            left, top = int(geometry.integers(width - w + 1)), int(
                geometry.integers(height - h + 1)
            )
            break
    else:
        w, h = width, height
        if width / height < low:
            h = round(width / low)
        elif width / height > high:
            w = round(height * high)
        left, top = (width - w) // 2, (height - h) // 2
    photo = np.random.default_rng(key.seed(seed, epoch, "image_photometric"))
    jitter = ()
    if photo.random() < 0.8:
        factors = [photo.uniform(1 - strength, 1 + strength) for strength in jitter_strength[:3]]
        factors.append(photo.uniform(-jitter_strength[-1], jitter_strength[-1]))
        jitter = tuple((int(i), float(factors[i])) for i in photo.permutation(4))
    grayscale = photo.random() < 0.2
    blur = float(photo.uniform(0.1, 2.0)) if photo.random() < blur_probability else None
    solarize = photo.random() < solarize_probability
    return ImageCrop(
        left, top, left + w, top + h, photo.random() < 0.5, jitter, grayscale, blur, solarize
    )


def render_crop(image, crop, size, *, resample=Image.Resampling.BILINEAR):
    """Apply recorded crop and photometric draws, returning the rendered RGB image."""
    pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
    pil = pil.crop((crop.left, crop.top, crop.right, crop.bottom)).resize(
        (size, size), resample=resample
    )
    enhancers = (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color)
    for operation, factor in crop.jitter:
        if operation == 3:
            hsv = np.asarray(pil.convert("HSV")).copy()
            hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + round(255 * factor)) % 256).astype(
                np.uint8
            )
            pil = Image.frombytes("HSV", pil.size, hsv.tobytes()).convert("RGB")
        else:
            pil = enhancers[operation](pil).enhance(factor)
    if crop.grayscale:
        pil = ImageOps.grayscale(pil).convert("RGB")
    if crop.blur is not None:
        pil = pil.filter(ImageFilter.GaussianBlur(crop.blur))
    if crop.solarize:
        pil = ImageOps.solarize(pil, 128)
    if crop.flip:
        pil = ImageOps.mirror(pil)
    return pil


def transform(image, crop, size, *, normalize=True, resample=Image.Resampling.BILINEAR):
    """Convert the recorded crop and photometric draws to a normalized pixel tensor."""
    pil = render_crop(image, crop, size, resample=resample)
    result = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float() / 255
    if normalize:
        result = (result - result.new_tensor(MEAN)[:, None, None]) / result.new_tensor(STD)[
            :, None, None
        ]
    return result


def image_views(
    image,
    sample,
    *,
    seed,
    epoch,
    global_size,
    local_size,
    patch_size,
    global_views=2,
    local_views=6,
    reuse_source=False,
):
    """Make named global and local crops from one image and independently drawn seeds."""
    if any(
        type(size) is not int or size < 1 or size % patch_size for size in (global_size, local_size)
    ):
        raise ValueError("crop resolution must be divisible by patch size")
    pixels = Image.fromarray(image) if reuse_source else image
    views = []
    for ordinal in range(global_views + local_views):
        global_view = ordinal < global_views
        size = global_size if global_view else local_size
        role = ViewRole.GLOBAL if global_view else ViewRole.LOCAL
        key = ViewKey(sample, ordinal, role, "lejepa_image")
        crop = draw_crop(
            image, key, seed=seed, epoch=epoch, scale=(0.4, 1.0) if global_view else (0.08, 0.4)
        )
        n = size // patch_size
        token_ids = tuple((r, c) for r in range(n) for c in range(n))
        # Coordinate numerators in units of 1/n source pixels, at patch upper-lefts.
        coordinates = tuple(
            (
                n * crop.top + r * (crop.bottom - crop.top),
                n * crop.left + (n - 1 - c if crop.flip else c) * (crop.right - crop.left),
            )
            for r, c in token_ids
        )
        views.append(
            PublicView(
                key,
                token_ids,
                transform(pixels, crop, size),
                coordinates=coordinates,
                readout_position=0,
            )
        )
    return tuple(views)
