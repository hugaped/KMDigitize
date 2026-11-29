"""Deskewing utility estimating small scan rotations (-6 to +6 deg) from axis-spine projections."""

from __future__ import annotations

import numpy as np
from PIL import Image


def estimate_skew_angle(img: Image.Image, max_angle_deg: float = 6.0, step_deg: float = 0.25) -> float:
    """Estimate scan skew angle (degrees CCW needed to upright the plot) via projection variance.

    Maximizes sharpness of horizontal & vertical dark-pixel projections (axis spines & step lines!).
    """
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    # Downsample moderately for fast ~30 ms sweep
    scale = min(1.0, 500.0 / max(gray.shape))
    if scale < 1.0:
        small = img.convert("L").resize(
            (int(img.width * scale), int(img.height * scale)), resample=Image.Resampling.BILINEAR
        )
        gray = np.asarray(small, dtype=np.float32)

    dark = (gray < 180.0).astype(np.float32)
    angles = np.arange(-max_angle_deg, max_angle_deg + 1e-6, step_deg)
    best_angle = 0.0
    best_score = -1.0

    dark_img = Image.fromarray((dark * 255).astype(np.uint8), mode="L")
    for ang in angles:
        rot = np.asarray(
            dark_img.rotate(float(ang), resample=Image.Resampling.NEAREST, fillcolor=0),
            dtype=np.float32,
        ) / 255.0
        # Sharp horizontal & vertical spines create high peak variance in row/column sums
        h_proj = rot.sum(axis=1)
        v_proj = rot.sum(axis=0)
        score = float(np.var(np.diff(h_proj)) + np.var(np.diff(v_proj)))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

    return best_angle


def deskew_image(img: Image.Image, max_angle_deg: float = 6.0) -> tuple[Image.Image, float]:
    """Return upright image and applied rotation angle (degrees)."""
    ang = estimate_skew_angle(img, max_angle_deg=max_angle_deg)
    if abs(ang) < 0.2:
        return img, 0.0
    upright = img.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    return upright, ang
