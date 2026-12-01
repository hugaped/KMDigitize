"""Sub-pixel 1D intensity-projection spine detector and tick-mark centroid refiner.

Refines coarse Stage 1 YOLO tick-spine boxes or OCR label-center projections onto
the exact physical tick marks along the x- and y-axis spines (< 0.25 px precision
on raster figures, while gracefully preserving coarse estimates on tickless styles).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from kmdigitize.schema import BBox


@dataclass
class SpineGeometry:
    """Sub-pixel locations of the horizontal x-axis and vertical y-axis spines."""

    x_spine_y: float       # Image y-coordinate of horizontal x-axis spine
    y_spine_x: float       # Image x-coordinate of vertical y-axis spine
    x_spine_conf: float    # Peak darkness prominence in [0, 1]
    y_spine_conf: float    # Peak darkness prominence in [0, 1]
    panel_box: Optional[BBox] = None  # Bounding plot_panel for panel-bounded tick strips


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


def _longest_dark_run_frac(mask_1d: np.ndarray) -> float:
    """Return longest contiguous True run length as a fraction of len(mask_1d) (bridging 2-px gaps)."""
    n = int(mask_1d.size)
    if n == 0 or not np.any(mask_1d):
        return 0.0
    # Bridge tiny 1-2 px anti-aliasing or crossing breaks
    m = mask_1d.copy()
    if n >= 4:
        m[1:-1] |= m[:-2] & m[2:]
    best = 0
    cur = 0
    for v in m:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best) / float(n)


def detect_axis_spines(
    image_rgb: np.ndarray,
    plot_panel: BBox,
    search_margin_px: int = 14,
    min_prominence: float = 0.20,
) -> SpineGeometry:
    """Locate exact horizontal x-spine (y-coord) and vertical y-spine (x-coord) via 1D projection.

    Uses the central 70% span along each axis so corner ticks/labels do not bias
    the projection peak. If the narrow edge window finds no spine (e.g. an oversized
    ``plot_panel`` that swallowed the left Y-axis margin or bottom risk table), searches
    inward inside ``plot_panel`` for a strong contiguous interior axis line and tightens
    ``SpineGeometry.panel_box`` cleanly.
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

    # 3. Inward interior spine rescue when plot_panel overshot into the left margin or bottom risk table
    # (also trigger if detected spine sits flush against an image border OR fails solid-line continuity,
    # e.g. vertical Y-axis title text whose column density >= 0.20 but longest contiguous stroke <= 0.25!)
    eff_panel = plot_panel
    y_ix0 = int(np.clip(round(y_spine_x), 0, w - 1))
    y_band0 = dark[vy1:vy2, max(0, y_ix0 - 1) : min(w, y_ix0 + 2)].max(axis=1) if vy2 > vy1 else np.zeros(1)
    y_run0 = _longest_dark_run_frac(y_band0 >= (col_bg + 0.15))
    need_y_rescue = (col_prom < min_prominence) or (y_spine_x < 22.0) or (y_run0 < 0.35)
    if need_y_rescue and pw >= 80 and ph >= 60:
        in_x_lo = max(22, x1 - search_margin_px)
        in_x_hi = min(w, x1 + int(round(0.42 * pw)))
        # Use upper-mid vertical span so bottom risk tables don't dilute the vertical spine
        v_top = max(0, y1 + int(round(0.08 * ph)))
        v_bot = min(h, y1 + int(round(0.75 * ph)))
        if in_x_hi > in_x_lo and v_bot - v_top >= 30:
            c_prof = dark[v_top:v_bot, in_x_lo:in_x_hi].mean(axis=0)
            c_bg = float(np.median(c_prof))
            best_x_score = 0.0
            best_x_idx: Optional[int] = None
            for ci in range(len(c_prof)):
                prom = float(c_prof[ci] - c_bg)
                if prom < min_prominence:
                    continue
                abs_x = in_x_lo + ci
                # Require a genuinely continuous vertical line segment (>= 45% of span)
                col_band = dark[v_top:v_bot, max(0, abs_x - 1) : min(w, abs_x + 2)].max(axis=1)
                run_f = _longest_dark_run_frac(col_band >= (c_bg + 0.15))
                if run_f >= 0.45:
                    score = prom * run_f
                    if score > best_x_score:
                        best_x_score = score
                        best_x_idx = ci
            cur_y_score = max(0.0, col_prom) * y_run0 if y_spine_x >= 22.0 else 0.0
            if best_x_idx is not None and best_x_score > cur_y_score:
                y_spine_x = float(in_x_lo) + _subpixel_centroid_1d(c_prof, best_x_idx, half_win=2)
                col_prom = float(c_prof[best_x_idx] - c_bg)
                if y_spine_x > eff_panel.x1 + 12.0 and y_spine_x < eff_panel.x2 - 0.30 * pw:
                    eff_panel = BBox(x1=y_spine_x, y1=eff_panel.y1, x2=eff_panel.x2, y2=eff_panel.y2)

    x_iy0 = int(np.clip(round(x_spine_y), 0, h - 1))
    x_band0 = dark[max(0, x_iy0 - 1) : min(h, x_iy0 + 2), hx1:hx2].max(axis=0) if hx2 > hx1 else np.zeros(1)
    x_run0 = _longest_dark_run_frac(x_band0 >= (row_bg + 0.15))
    need_x_rescue = (row_prom < min_prominence) or ((float(h) - x_spine_y) < 18.0) or (x_run0 < 0.35)
    if need_x_rescue and pw >= 80 and ph >= 60:
        # Search inward in lower 60% of panel (leaving >= 18 px below for X-tick labels!)
        eff_x1 = max(0, int(round(eff_panel.x1)))
        eff_pw = max(1, x2 - eff_x1)
        ihx1 = min(w - 1, eff_x1 + int(round(0.08 * eff_pw)))
        ihx2 = max(ihx1 + 1, x2 - int(round(0.12 * eff_pw)))
        in_y_lo = min(h - 1, y1 + int(round(0.38 * ph)))
        in_y_hi = min(max(in_y_lo + 1, h - 18), y2 + search_margin_px + 1)
        if in_y_hi > in_y_lo and ihx2 - ihx1 >= 40:
            r_prof = dark[in_y_lo:in_y_hi, ihx1:ihx2].mean(axis=1)
            r_bg = float(np.median(r_prof))
            cands: list[tuple[float, float, int]] = []
            for ri in range(len(r_prof)):
                prom = float(r_prof[ri] - r_bg)
                if prom < min_prominence:
                    continue
                abs_y = in_y_lo + ri
                row_band = dark[max(0, abs_y - 1) : min(h, abs_y + 2), ihx1:ihx2].max(axis=0)
                run_f = _longest_dark_run_frac(row_band >= (r_bg + 0.15))
                if run_f >= 0.45:
                    # Bonus when this horizontal line forms a real L-junction with y_spine_x!
                    yx_i = int(np.clip(round(y_spine_x), 0, w - 1))
                    v_above_lo = max(0, abs_y - 28)
                    v_above_hi = max(v_above_lo + 1, abs_y - 3)
                    ljunc = float(dark[v_above_lo:v_above_hi, max(0, yx_i - 2) : min(w, yx_i + 3)].max(axis=1).mean())
                    score = prom * run_f * (1.0 + 0.8 * ljunc)
                    cands.append((score, prom, ri))
            cur_x_score = max(0.0, row_prom) * x_run0 if (float(h) - x_spine_y) >= 18.0 else 0.0
            if cands:
                # Pick highest-scoring L-junction horizontal spine
                best_sc, best_prom, best_ri = max(cands, key=lambda t: t[0])
                if best_sc > cur_x_score:
                    x_spine_y = float(in_y_lo) + _subpixel_centroid_1d(r_prof, best_ri, half_win=2)
                    row_prom = best_prom
                    if x_spine_y < eff_panel.y2 - 12.0 and x_spine_y > eff_panel.y1 + 0.30 * ph:
                        eff_panel = BBox(x1=eff_panel.x1, y1=eff_panel.y1, x2=eff_panel.x2, y2=x_spine_y)

    return SpineGeometry(
        x_spine_y=x_spine_y,
        y_spine_x=y_spine_x,
        x_spine_conf=max(0.0, row_prom),
        y_spine_conf=max(0.0, col_prom),
        panel_box=eff_panel,
    )


def detect_spine_ticks(
    image_rgb: np.ndarray,
    spine: SpineGeometry,
    axis: Literal["x", "y"] = "x",
    panel_box: Optional[BBox] = None,
    min_prominence: float = 0.18,
    tick_band_inner_px: int = 2,
    tick_band_outer_px: int = 7,
) -> list[float]:
    """Fallback 1D spine-morphology tick-notch detector when Stage 1 yields < 2 ticks.

    Scans a narrow strip just outside (and inside, for inward-tick styles) the axis spine
    for narrow dark tick strokes and returns sub-pixel tick coordinates sorted along the axis.
    """
    dark = _to_darkness(image_rgb)
    h, w = dark.shape
    pbox = panel_box if panel_box is not None else spine.panel_box
    if pbox is None:
        return []

    def _find_narrow_peaks(profile: np.ndarray, lo: int, hi: int, min_sep: int) -> list[tuple[float, float]]:
        if hi - lo < 10:
            return []
        seg = profile[lo:hi]
        bg = float(np.median(seg))
        thr = bg + min_prominence
        above = seg >= thr
        if not np.any(above):
            return []
        # Extract narrow runs (1..7 px wide; wider blobs are text/legends/axis arrows, not tick notches!)
        peaks: list[tuple[float, float]] = []
        i = 0
        n = len(seg)
        while i < n:
            if not above[i]:
                i += 1
                continue
            j = i
            while j < n and above[j]:
                j += 1
            run_w = j - i
            if 1 <= run_w <= 7:
                pk_rel = i + int(np.argmax(seg[i:j]))
                prom = float(seg[pk_rel] - bg)
                pos = _subpixel_centroid_1d(profile, lo + pk_rel, half_win=2)
                peaks.append((pos, prom))
            i = j
        # Non-maximum suppression within min_sep keeping stronger prominence
        peaks.sort(key=lambda t: t[1], reverse=True)
        kept: list[tuple[float, float]] = []
        for pos, prom in peaks:
            if all(abs(pos - kp) >= float(min_sep) for kp, _ in kept):
                kept.append((pos, prom))
        kept.sort(key=lambda t: t[0])
        return kept

    if axis == "x":
        s_pos = int(round(spine.x_spine_y))
        lo = max(0, int(np.floor(pbox.x1)) - 4)
        hi = min(w, int(np.ceil(pbox.x2)) + 5)
        span = max(1, hi - lo)
        min_sep = max(14, int(round(0.035 * span)))
        out_lo, out_hi = max(0, min(h, s_pos + tick_band_inner_px)), max(0, min(h, s_pos + tick_band_outer_px))
        in_lo, in_hi = max(0, min(h, s_pos - tick_band_outer_px + 1)), max(0, min(h, s_pos - tick_band_inner_px + 1))
        p_out = _find_narrow_peaks(dark[out_lo:out_hi, :].mean(axis=0), lo, hi, min_sep) if out_hi > out_lo else []
        p_in = _find_narrow_peaks(dark[in_lo:in_hi, :].mean(axis=0), lo, hi, min_sep) if in_hi > in_lo else []
    else:
        s_pos = int(round(spine.y_spine_x))
        lo = max(0, int(np.floor(pbox.y1)) - 4)
        hi = min(h, int(np.ceil(pbox.y2)) + 5)
        span = max(1, hi - lo)
        min_sep = max(14, int(round(0.045 * span)))
        out_lo, out_hi = max(0, min(w, s_pos - tick_band_outer_px + 1)), max(0, min(w, s_pos - tick_band_inner_px + 1))
        in_lo, in_hi = max(0, min(w, s_pos + tick_band_inner_px)), max(0, min(w, s_pos + tick_band_outer_px))
        p_out = _find_narrow_peaks(dark[:, out_lo:out_hi].mean(axis=1), lo, hi, min_sep) if out_hi > out_lo else []
        p_in = _find_narrow_peaks(dark[:, in_lo:in_hi].mean(axis=1), lo, hi, min_sep) if in_hi > in_lo else []

    chosen = p_out if (len(p_out) >= 2 and len(p_out) >= len(p_in) - 1) else (p_in if len(p_in) >= 2 else p_out)
    # Guard against dense noise (dotted gridlines or axis noise): cap at 20 ticks
    if len(chosen) > 20:
        chosen = sorted(sorted(chosen, key=lambda t: t[1], reverse=True)[:20], key=lambda t: t[0])
    return [float(pos) for pos, _ in chosen]


def _median_window_prominence(
    profile: np.ndarray,
    coarse_positions: list[float],
    search_radius_px: int,
    bound_lo: int,
    bound_hi: int,
) -> float:
    """Measure median local tick-peak prominence strictly inside the coarse tick search windows."""
    proms: list[float] = []
    for px0 in coarse_positions:
        c = int(round(px0))
        lo = max(bound_lo, c - search_radius_px)
        hi = min(bound_hi, c + search_radius_px + 1)
        if hi - lo < 3:
            continue
        win = profile[lo:hi]
        proms.append(float(np.max(win) - np.median(win)))
    return float(np.median(proms)) if proms else 0.0


def refine_tick_positions(
    image_rgb: np.ndarray,
    spine: SpineGeometry,
    coarse_positions: list[float],
    axis: Literal["x", "y"] = "x",
    search_radius_px: int = 6,
    tick_band_inner_px: int = 2,
    tick_band_outer_px: int = 7,
    min_tick_prominence: float = 0.15,
    check_inward: bool = True,
    panel_box: Optional[BBox] = None,
) -> list[RefinedTick]:
    """Refine coarse tick pixel coordinates using panel-bounded 1D darkness centroids along the axis spine.

    Samples a narrow strip just outside (and optionally just inside, for inward-tick
    journal styles such as NEJM/SAS) the axis spine, bounded to ``panel_box`` (or
    ``spine.panel_box``) and choosing inward vs. outward strictly by local prominence
    within the ``coarse_positions`` windows so curves/legends/tables cannot hijack the side.
    """
    dark = _to_darkness(image_rgb)
    h, w = dark.shape
    pbox = panel_box if panel_box is not None else spine.panel_box

    if axis == "x":
        axis_len = w
        if pbox is not None:
            bound_lo = max(0, int(np.floor(pbox.x1)) - search_radius_px)
            bound_hi = min(w, int(np.ceil(pbox.x2)) + search_radius_px + 1)
        else:
            bound_lo, bound_hi = 0, w
        s_pos = int(round(spine.x_spine_y))
        # Outward = below x-spine (+y); inward = above x-spine (-y)
        out_lo = max(0, min(h, s_pos + tick_band_inner_px))
        out_hi = max(0, min(h, s_pos + tick_band_outer_px))
        prof_out = dark[out_lo:out_hi, :].mean(axis=0) if out_hi > out_lo else np.zeros(w, dtype=np.float32)

        if check_inward:
            in_lo = max(0, min(h, s_pos - tick_band_outer_px + 1))
            in_hi = max(0, min(h, s_pos - tick_band_inner_px + 1))
            prof_in = dark[in_lo:in_hi, :].mean(axis=0) if in_hi > in_lo else np.zeros(w, dtype=np.float32)
            out_score = _median_window_prominence(prof_out, coarse_positions, search_radius_px, bound_lo, bound_hi)
            in_score = _median_window_prominence(prof_in, coarse_positions, search_radius_px, bound_lo, bound_hi)
            # Prefer outward ticks whenever outward ticks are clearly present (curves sit inward!)
            if out_score >= min_tick_prominence or out_score >= in_score:
                profile = prof_out
            else:
                profile = prof_in
        else:
            profile = prof_out
    else:
        axis_len = h
        if pbox is not None:
            bound_lo = max(0, int(np.floor(pbox.y1)) - search_radius_px)
            bound_hi = min(h, int(np.ceil(pbox.y2)) + search_radius_px + 1)
        else:
            bound_lo, bound_hi = 0, h
        s_pos = int(round(spine.y_spine_x))
        # Outward = left of y-spine (-x); inward = right of y-spine (+x)
        out_lo = max(0, min(w, s_pos - tick_band_outer_px + 1))
        out_hi = max(0, min(w, s_pos - tick_band_inner_px + 1))
        prof_out = dark[:, out_lo:out_hi].mean(axis=1) if out_hi > out_lo else np.zeros(h, dtype=np.float32)

        if check_inward:
            in_lo = max(0, min(w, s_pos + tick_band_inner_px))
            in_hi = max(0, min(w, s_pos + tick_band_outer_px))
            prof_in = dark[:, in_lo:in_hi].mean(axis=1) if in_hi > in_lo else np.zeros(h, dtype=np.float32)
            out_score = _median_window_prominence(prof_out, coarse_positions, search_radius_px, bound_lo, bound_hi)
            in_score = _median_window_prominence(prof_in, coarse_positions, search_radius_px, bound_lo, bound_hi)
            if out_score >= min_tick_prominence or out_score >= in_score:
                profile = prof_out
            else:
                profile = prof_in
        else:
            profile = prof_out

    results: list[RefinedTick] = []
    for px0 in coarse_positions:
        c = int(round(px0))
        lo = max(bound_lo, c - search_radius_px)
        hi = min(bound_hi, c + search_radius_px + 1)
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
