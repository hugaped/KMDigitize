"""Synchronous geometric & photometric image degradations preserving exact pixel alignment.

Every rotation or scale transform is applied with the exact same affine matrix to:
- The RGB image
- Per-arm segmentation masks (K, H, W) and nuisance mask (H, W)
- Every (x, y) point (curve vertices, censoring keypoints, tick-spine intersections)
- Every bounding box (panel, axes, legend swatches, risk table cells, inset boxes)
"""

from __future__ import annotations

import io
import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from kmdigitize.schema import BBox, DegradationParams, SampleMetadata


def _rotate_point(
    x: float,
    y: float,
    cx: float,
    cy: float,
    angle_deg: float,
    new_cx: float,
    new_cy: float,
) -> tuple[float, float]:
    """Rotate (x, y) around (cx, cy) by PIL's counter-clockwise angle_deg into expanded canvas."""
    rad = math.radians(-angle_deg)  # Image y points downward; PIL rotates CCW
    dx = x - cx
    dy = y - cy
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    nx = cos_a * dx - sin_a * dy + new_cx
    ny = sin_a * dx + cos_a * dy + new_cy
    return float(nx), float(ny)


def _rotate_bbox(
    box: Optional[BBox],
    cx: float,
    cy: float,
    angle_deg: float,
    new_cx: float,
    new_cy: float,
    new_w: int,
    new_h: int,
) -> Optional[BBox]:
    if box is None:
        return None
    corners = [
        _rotate_point(box.x1, box.y1, cx, cy, angle_deg, new_cx, new_cy),
        _rotate_point(box.x2, box.y1, cx, cy, angle_deg, new_cx, new_cy),
        _rotate_point(box.x1, box.y2, cx, cy, angle_deg, new_cx, new_cy),
        _rotate_point(box.x2, box.y2, cx, cy, angle_deg, new_cx, new_cy),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return BBox(
        x1=float(np.clip(min(xs), 0.0, new_w)),
        y1=float(np.clip(min(ys), 0.0, new_h)),
        x2=float(np.clip(max(xs), 0.0, new_w)),
        y2=float(np.clip(max(ys), 0.0, new_h)),
    )


def _apply_rotation_sync(
    img: Image.Image,
    arm_masks: np.ndarray,
    nuisance_mask: Optional[np.ndarray],
    meta: SampleMetadata,
    angle_deg: float,
) -> tuple[Image.Image, np.ndarray, Optional[np.ndarray], SampleMetadata]:
    """Apply identical expand=True rotation to image, masks, points, and boxes."""
    if abs(angle_deg) < 1e-3:
        return img, arm_masks, nuisance_mask, meta

    w, h = img.size
    cx, cy = w / 2.0, h / 2.0

    rot_img = img.rotate(
        angle_deg,
        resample=Image.Resampling.BICUBIC,
        expand=True,
        fillcolor=(255, 255, 255),
    )
    new_w, new_h = rot_img.size
    new_cx, new_cy = new_w / 2.0, new_h / 2.0

    # Rotate each binary arm mask with nearest-neighbor to keep masks sharp & exact
    rot_arms = np.zeros((arm_masks.shape[0], new_h, new_w), dtype=np.uint8)
    for k in range(arm_masks.shape[0]):
        m_img = Image.fromarray((arm_masks[k] > 0).astype(np.uint8) * 255, mode="L")
        rm = m_img.rotate(angle_deg, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)
        rot_arms[k] = (np.asarray(rm) > 127).astype(np.uint8)

    rot_nuis: Optional[np.ndarray] = None
    if nuisance_mask is not None:
        n_img = Image.fromarray((nuisance_mask > 0).astype(np.uint8) * 255, mode="L")
        rn = n_img.rotate(angle_deg, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)
        rot_nuis = (np.asarray(rn) > 127).astype(np.uint8)

    # Update all metadata coordinates
    meta.image_width = new_w
    meta.image_height = new_h
    meta.layout.plot_panel = _rotate_bbox(meta.layout.plot_panel, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)  # type: ignore[assignment]
    meta.layout.x_axis_region = _rotate_bbox(meta.layout.x_axis_region, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
    meta.layout.y_axis_region = _rotate_bbox(meta.layout.y_axis_region, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
    meta.layout.legend_box = _rotate_bbox(meta.layout.legend_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
    meta.layout.risk_table_box = _rotate_bbox(meta.layout.risk_table_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
    meta.layout.inset_boxes = [
        b
        for b in (_rotate_bbox(ib, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h) for ib in meta.layout.inset_boxes)
        if b is not None
    ]

    for tick in meta.x_ticks + meta.y_ticks:
        tick.tick_px_x, tick.tick_px_y = _rotate_point(tick.tick_px_x, tick.tick_px_y, cx, cy, angle_deg, new_cx, new_cy)
        tick.label_box = _rotate_bbox(tick.label_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)

    for arm in meta.arms:
        arm.legend_swatch_box = _rotate_bbox(arm.legend_swatch_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
        arm.legend_text_box = _rotate_bbox(arm.legend_text_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
        arm.steps_px = [_rotate_point(px, py, cx, cy, angle_deg, new_cx, new_cy) for px, py in arm.steps_px]
        for cp in arm.censoring:
            cp.px_x, cp.px_y = _rotate_point(cp.px_x, cp.px_y, cx, cy, angle_deg, new_cx, new_cy)

    meta.risk_table.table_box = _rotate_bbox(meta.risk_table.table_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
    for row in meta.risk_table.rows:
        row.label_box = _rotate_bbox(row.label_box, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h)
        row.cell_boxes = [
            _rotate_bbox(cb, cx, cy, angle_deg, new_cx, new_cy, new_w, new_h) for cb in row.cell_boxes
        ]

    return rot_img, rot_arms, rot_nuis, meta


def apply_realistic_degradations(
    img: Image.Image,
    arm_masks: np.ndarray,
    nuisance_mask: Optional[np.ndarray],
    meta: SampleMetadata,
    rng: np.random.Generator,
    hard_case: bool = False,
    vintage_scan: bool = False,
) -> tuple[Image.Image, np.ndarray, Optional[np.ndarray], SampleMetadata]:
    """Apply realistic publication/scan/PDF-screenshot degradations synchronously."""
    deg = DegradationParams(dpi=meta.degradation.dpi, pdf_roundtrip=meta.degradation.pdf_roundtrip)

    # 1. Mild scan rotation (35% overall, 50% in hard cases, 70% in vintage scans)
    rot_prob = 0.70 if vintage_scan else (0.50 if hard_case else 0.30)
    if rng.random() < rot_prob:
        angle = float(np.clip(rng.normal(0.0, 1.6 if vintage_scan else 1.4), -4.5, 4.5))
        if abs(angle) > 0.15:
            img, arm_masks, nuisance_mask, meta = _apply_rotation_sync(
                img, arm_masks, nuisance_mask, meta, angle
            )
            deg.rotation_deg = round(angle, 3)

    # 2. Optional downscale-upscale pixelation (preserves exact canvas size -> masks remain aligned!)
    down_prob = 0.75 if vintage_scan else (0.35 if hard_case else 0.20)
    if rng.random() < down_prob:
        factor = float(rng.uniform(0.46, 0.72)) if vintage_scan else float(rng.uniform(0.55, 0.85))
        w, h = img.size
        sw, sh = max(200, int(round(w * factor))), max(150, int(round(h * factor)))
        img = img.resize((sw, sh), resample=Image.Resampling.BILINEAR).resize(
            (w, h), resample=Image.Resampling.BILINEAR
        )
        deg.downscale_factor = round(factor, 3)

    # 2b. Vintage photocopy ink-bleed / thinning (blended 3x3 morphological filter, zero spatial shift!)
    if vintage_scan and rng.random() < 0.65:
        morph_img = img.filter(ImageFilter.MinFilter(3) if rng.random() < 0.55 else ImageFilter.MaxFilter(3))
        blend_a = float(rng.uniform(0.22, 0.45))
        img = Image.blend(img, morph_img, blend_a)

    # 3. Mild optical/scan blur
    blur_prob = 0.65 if vintage_scan else (0.30 if hard_case else 0.15)
    if rng.random() < blur_prob:
        sigma = float(rng.uniform(0.45, 1.25)) if vintage_scan else float(rng.uniform(0.3, 1.0))
        img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
        deg.blur_sigma = round(sigma, 3)

    # 4. Photometric scan artifacts (paper tint / page-gutter vignetting / Gaussian noise / halftone & dust speckles)
    arr = np.asarray(img, dtype=np.float32)

    tint_prob = 0.75 if vintage_scan else (0.25 if hard_case else 0.10)
    if rng.random() < tint_prob:
        # Warm yellowed scan tint + subtle uneven illumination / page-gutter shadow
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = 1.0 - float(rng.uniform(0.04, 0.12) if vintage_scan else rng.uniform(0.02, 0.07)) * (
            (xx / max(w, 1) - 0.5) ** 2 + (yy / max(h, 1) - 0.5) ** 2
        )
        if vintage_scan and rng.random() < 0.55:
            # Asymmetric left or right book-binding gutter shadow
            side_x = (xx / max(w, 1)) if rng.random() < 0.5 else (1.0 - xx / max(w, 1))
            gutter = 1.0 - float(rng.uniform(0.05, 0.16)) * np.exp(-side_x * 6.5)
            grad = grad * gutter
        tint = np.array([1.0, float(rng.uniform(0.96, 0.99)), float(rng.uniform(0.90, 0.96))], dtype=np.float32)
        arr = np.clip(arr * grad[:, :, None] * tint[None, None, :], 0, 255)
        deg.paper_tint = True

    if vintage_scan and rng.random() < 0.65:
        # Contrast washout / photocopy tone curve (lifted blacks, slightly compressed whites)
        black_lift = float(rng.uniform(8.0, 28.0))
        white_drop = float(rng.uniform(232.0, 250.0))
        arr = np.clip(black_lift + (arr / 255.0) * (white_drop - black_lift), 0.0, 255.0)

    noise_prob = 0.80 if vintage_scan else (0.30 if hard_case else 0.12)
    if rng.random() < noise_prob:
        noise_sigma = float(rng.uniform(4.0, 14.0)) if vintage_scan else float(rng.uniform(2.0, 9.0))
        arr = np.clip(arr + rng.normal(0.0, noise_sigma, size=arr.shape), 0, 255)
        deg.noise_sigma = round(noise_sigma, 3)

    if vintage_scan and rng.random() < 0.70:
        # Sparse scanner dust speckles & subtle ordered halftone grain
        h, w, _ = arr.shape
        speckle_rate = float(rng.uniform(0.0005, 0.0022))
        u_sp = rng.random((h, w))
        dark_sp = u_sp < (speckle_rate * 0.7)
        light_sp = (u_sp >= (speckle_rate * 0.7)) & (u_sp < speckle_rate)
        arr[dark_sp] = float(rng.uniform(15.0, 75.0))
        arr[light_sp] = float(rng.uniform(225.0, 255.0))
        if rng.random() < 0.45:
            # Subtle 2x2 periodic halftone texture on non-white ink regions
            yy2 = (np.arange(h) % 2)[:, None]
            xx2 = (np.arange(w) % 2)[None, :]
            ht = ((yy2 ^ xx2).astype(np.float32) - 0.5) * float(rng.uniform(10.0, 24.0))
            mid_ink = np.mean(arr, axis=2) < 225.0
            arr[mid_ink] = np.clip(arr[mid_ink] + ht[mid_ink, None], 0.0, 255.0)

    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    # 5. Occasional faint watermark (journal proof / author manuscript)
    if hard_case and rng.random() < 0.12:
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        wm_text = str(rng.choice(["AUTHOR MANUSCRIPT", "PREPROOF", "DRAFT COPY"]))
        w, h = img.size
        draw.text((w * 0.25, h * 0.45), wm_text, fill=(180, 180, 180, 48))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    # 6. Occasional grayscale conversion (photocopied / B&W journal print)
    gray_prob = 0.92 if vintage_scan else (0.20 if hard_case else 0.08)
    if rng.random() < gray_prob:
        img = img.convert("L").convert("RGB")
        deg.grayscale = True
        if "grayscale_scan" not in meta.difficulty_tags:
            meta.difficulty_tags.append("grayscale_scan")

    # 7. JPEG compression ringing (applied in-memory so downstream image matches saved file)
    if vintage_scan or rng.random() < 0.85:
        q = int(rng.integers(36, 64)) if vintage_scan else int(rng.integers(52 if hard_case else 68, 98))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        deg.jpeg_quality = q

    if vintage_scan and "vintage_1990s_scan" not in meta.difficulty_tags:
        meta.difficulty_tags.append("vintage_1990s_scan")
    if deg.blur_sigma > 0 or deg.noise_sigma > 0 or deg.paper_tint or abs(deg.rotation_deg) > 0.5:
        if "degraded_scan" not in meta.difficulty_tags:
            meta.difficulty_tags.append("degraded_scan")

    meta.degradation = deg
    return img, arm_masks, nuisance_mask, meta
