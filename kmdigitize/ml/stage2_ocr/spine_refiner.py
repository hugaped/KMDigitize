"""Sub-pixel 1D intensity-projection spine detector and tick-mark centroid refiner.

Refines coarse Stage 1 YOLO tick-spine boxes or OCR label-center projections onto
the exact physical tick marks along the x- and y-axis spines (< 0.25 px precision
on raster figures, while gracefully preserving coarse estimates on tickless styles).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from kmdigitize.schema import BBox


@dataclass
class SpineGeometry:
    """Sub-pixel locations of the horizontal x-axis and vertical y-axis spines."""

    x_spine_y: float       # Image y-coordinate of horizontal x-axis spine
    y_spine_x: float       # Image x-coordinate of vertical y-axis spine
    x_spine_conf: float    # Peak darkness prominence in [0, 1]
    y_spine_conf: float    # Peak darkness prominence in [0, 1]


@dataclass
class RefinedTick:
    """Result of refining a single coarse tick coordinate against image pixels."""

    coarse_px: float
    refined_px: float
    shift_px: float
    peak_strength: float
    refined: bool


def _to_darkness(image_rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8/float image to darkness in [0, 1] (0=white, 1=black)."""
    arr = np.asarray(image_rgb, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3:
        luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        luma = arr
    return np.clip(1.0 - luma, 0.0, 1.0)


def _subpixel_centroid_1d(profile: np.ndarray, peak_idx: int, half_win: int = 2) -> float:
    """Compute local baseline-subtracted centroid around peak_idx."""
    n = len(profile)
    lo = max(0, peak_idx - half_win)
    hi = min(n, peak_idx + half_win + 1)
    seg = profile[lo:hi]
    bg = float(np.min(seg))
    weights = np.maximum(seg - bg, 0.0)
    total = float(weights.sum())
    if total < 1e-8:
        return float(peak_idx)
    coords = np.arange(lo, hi, dtype=np.float64)
    return float((coords * weights).sum() / total)


def detect_axis_spines(
    image_rgb: np.ndarray,
    plot_panel: BBox,
    search_margin_px: int = 14,
    min_prominence: float = 0.20,
) -> SpineGeometry:
    """Locate exact horizontal x-spine (y-coord) and vertical y-spine (x-coord) via 1D projection.

    Uses the central 70% span along each axis so corner ticks/labels do not bias
    the projection peak. Falls back to plot_panel edges on spineless styles.
    """
    dark = _to_darkness(image_rgb)
    h, w = dark.shape

    x1 = max(0, int(round(plot_panel.x1)))
    x2 = min(w, int(round(plot_panel.x2)))
    y1 = max(0, int(round(plot_panel.y1)))
    y2 = min(h, int(round(plot_panel.y2)))

    pw = max(1, x2 - x1)
    ph = max(1, y2 - y1)

    # 1. Horizontal x-axis spine near y2
    hx1 = min(w - 1, x1 + int(round(0.15 * pw)))
    hx2 = max(hx1 + 1, x2 - int(round(0.15 * pw)))
    hy_lo = max(0, y2 - search_margin_px)
    hy_hi = min(h, y2 + search_margin_px + 1)
    row_prof = dark[hy_lo:hy_hi, hx1:hx2].mean(axis=1) if hy_hi > hy_lo else np.zeros(1)
    row_bg = float(np.median(row_prof))
    row_peak_idx = int(np.argmax(row_prof))
    row_prom = float(row_prof[row_peak_idx] - row_bg)
    if row_prom >= min_prominence:
        x_spine_y = float(hy_lo) + _subpixel_centroid_1d(row_prof, row_peak_idx, half_win=2)
    else:
        x_spine_y = float(plot_panel.y2)

    # 2. Vertical y-axis spine near x1
    vy1 = min(h - 1, y1 + int(round(0.15 * ph)))
    vy2 = max(vy1 + 1, y2 - int(round(0.15 * ph)))
    vx_lo = max(0, x1 - search_margin_px)
    vx_hi = min(w, x1 + search_margin_px + 1)
    col_prof = dark[vy1:vy2, vx_lo:vx_hi].mean(axis=0) if vx_hi > vx_lo else np.zeros(1)
    col_bg = float(np.median(col_prof))
    col_peak_idx = int(np.argmax(col_prof))
    col_prom = float(col_prof[col_peak_idx] - col_bg)
    if col_prom >= min_prominence:
        y_spine_x = float(vx_lo) + _subpixel_centroid_1d(col_prof, col_peak_idx, half_win=2)
    else:
        y_spine_x = float(plot_panel.x1)

    return SpineGeometry(
        x_spine_y=x_spine_y,
        y_spine_x=y_spine_x,
        x_spine_conf=max(0.0, row_prom),
        y_spine_conf=max(0.0, col_prom),
    )


def refine_tick_positions(
    image_rgb: np.ndarray,
    spine: SpineGeometry,
    coarse_positions: list[float],
    axis: Literal["x", "y"] = "x",
    search_radius_px: int = 8,
    tick_band_inner_px: int = 2,
    tick_band_outer_px: int = 7,
    min_tick_prominence: float = 0.15,
    check_inward: bool = True,
) -> list[RefinedTick]:
    """Refine coarse tick pixel coordinates using 1D darkness centroids along the axis spine.

    Samples a narrow strip just outside (and optionally just inside, for inward-tick
    journal styles such as NEJM/SAS) the axis spine, excluding the spine stroke itself.
    If no tick mark is visible within search_radius_px (e.g. tickless minimal theme),
    keeps the coarse coordinate unchanged with refined=False.
    """
    dark = _to_darkness(image_rgb)
    h, w = dark.shape

    if axis == "x":
        s_pos = int(round(spine.x_spine_y))
        # Outward = below x-spine (+y); inward = above x-spine (-y)
        out_lo = max(0, min(h, s_pos + tick_band_inner_px))
        out_hi = max(0, min(h, s_pos + tick_band_outer_px))
        prof_out = dark[out_lo:out_hi, :].mean(axis=0) if out_hi > out_lo else np.zeros(w, dtype=np.float32)

        if check_inward:
            in_lo = max(0, min(h, s_pos - tick_band_outer_px + 1))
            in_hi = max(0, min(h, s_pos - tick_band_inner_px + 1))
            prof_in = dark[in_lo:in_hi, :].mean(axis=0) if in_hi > in_lo else np.zeros(w, dtype=np.float32)
            # Pick whichever side has cleaner tick energy overall
            profile = prof_out if float(np.percentile(prof_out, 98)) >= float(np.percentile(prof_in, 98)) else prof_in
        else:
            profile = prof_out
        axis_len = w
    else:
        s_pos = int(round(spine.y_spine_x))
        # Outward = left of y-spine (-x); inward = right of y-spine (+x)
        out_lo = max(0, min(w, s_pos - tick_band_outer_px + 1))
        out_hi = max(0, min(w, s_pos - tick_band_inner_px + 1))
        prof_out = dark[:, out_lo:out_hi].mean(axis=1) if out_hi > out_lo else np.zeros(h, dtype=np.float32)

        if check_inward:
            in_lo = max(0, min(w, s_pos + tick_band_inner_px))
            in_hi = max(0, min(w, s_pos + tick_band_outer_px))
            prof_in = dark[:, in_lo:in_hi].mean(axis=1) if in_hi > in_lo else np.zeros(h, dtype=np.float32)
            profile = prof_out if float(np.percentile(prof_out, 98)) >= float(np.percentile(prof_in, 98)) else prof_in
        else:
            profile = prof_out
        axis_len = h

    results: list[RefinedTick] = []
    for px0 in coarse_positions:
        c = int(round(px0))
        lo = max(0, c - search_radius_px)
        hi = min(axis_len, c + search_radius_px + 1)
        if hi <= lo:
            results.append(RefinedTick(px0, px0, 0.0, 0.0, False))
            continue

        win = profile[lo:hi]
        bg = float(np.median(win))
        peak_rel = int(np.argmax(win))
        prom = float(win[peak_rel] - bg)
        if prom < min_tick_prominence:
            results.append(RefinedTick(px0, px0, 0.0, max(0.0, prom), False))
            continue

        peak_abs = lo + peak_rel
        refined_px = _subpixel_centroid_1d(profile, peak_abs, half_win=2)
        results.append(
            RefinedTick(
                coarse_px=float(px0),
                refined_px=refined_px,
                shift_px=refined_px - float(px0),
                peak_strength=prom,
                refined=True,
            )
        )

    return results
