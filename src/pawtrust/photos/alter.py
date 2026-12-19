"""Alterations a scammer applies to a stolen photo before reusing it.

Each function takes a PIL image and a numpy Generator and returns a new image.
They are applied to real Pawpularity photos to measure how well the detector
recognises a recycled photo.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

Alter = Callable[[Image.Image, np.random.Generator], Image.Image]


def _crop(img: Image.Image, rng: np.random.Generator, keep: float) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    x = int(rng.integers(0, w - cw + 1))
    y = int(rng.integers(0, h - ch + 1))
    return img.crop((x, y, x + cw, y + ch))


def crop_80(img, rng):
    return _crop(img, rng, 0.80)


def crop_60(img, rng):
    return _crop(img, rng, 0.60)


def mirror(img, rng):
    return ImageOps.mirror(img)


def color_filter(img, rng):
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.3))
    return ImageEnhance.Color(img).enhance(rng.uniform(0.4, 1.6))


def jpeg_low(img, rng):
    from io import BytesIO
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=20)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def downscale(img, rng):
    w, h = img.size
    return img.resize((max(32, w // 3), max(32, h // 3)), Image.BILINEAR)


def text_overlay(img, rng):
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    size = max(12, h // 10)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                      # older Pillow
        font = ImageFont.load_default()
    d.rectangle((0, int(h * 0.82), w, h), fill=(0, 0, 0))
    d.text((int(w * 0.04), int(h * 0.84)), "URGENT! Help needed - DuitNow", fill=(255, 255, 255), font=font)
    return img


def rotate_small(img, rng):
    return img.rotate(float(rng.uniform(-8, 8)), resample=Image.BILINEAR, expand=False, fillcolor=(255, 255, 255))


def combo(img, rng):
    """What a careful scammer does: crop, mirror, re-colour, add text, recompress."""
    return jpeg_low(text_overlay(color_filter(mirror(crop_80(img, rng), rng), rng), rng), rng)


ALTERATIONS: dict[str, Alter] = {
    "crop_80": crop_80,
    "crop_60": crop_60,
    "mirror": mirror,
    "color_filter": color_filter,
    "jpeg_low": jpeg_low,
    "downscale": downscale,
    "text_overlay": text_overlay,
    "rotate_small": rotate_small,
    "combo": combo,
}
