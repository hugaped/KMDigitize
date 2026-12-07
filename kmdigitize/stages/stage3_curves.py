"""Stage 3: Axis-guide cleaning, neural curve/censoring extraction, Viterbi decoding, and arm matching."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional, Sequence

import numpy as np

from kmdigitize.ml.decoding.step_decoder import (
    decode_monotonic_step_curve,
    extract_and_snap_censoring_peaks,
    refine_plateaus_fullres,
)
from kmdigitize.ml.onnx_runners import crop_panel_for_stage3
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, y_scale_divisor
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken
from kmdigitize.ml.stage3_curves.model import propose_arm_seeds_from_pass1
from kmdigitize.schema import BBox
from kmdigitize.stages.arm_matching import (
    _extract_legend_labels_for_swatches,
    _match_traced_arms_to_floating_labels,
    _match_traced_arms_to_legend,
    match_arms_to_risk_table,
)
from kmdigitize.stages.state import (
    DigitizationState,
    ExtractedArm,
    _compact_stage3_raw,
    _effective_curve_type,
    _sample_dominant_color,
    extract_n_from_label,
)


def _detect_horizontal_50pct_ref_line(
    panel_rgb: np.ndarray,
    crop_y0: int,
    calib: AxisCalibration,
) -> Optional[float]:
    """Detect a printed horizontal 50% median-survival reference line (solid or dotted) in ``panel_rgb``.

    Returns the line's vertical coordinate in panel pixels when confirmed across >= 50% of panel width
    AND present inside the leftmost 10% of panel width (where survival curves start near 100%, not 50%).
    """
    if calib.y_residual_px >= 5.0 or calib.y_scale not in ("proportion", "percent"):
        return None
    orig_h, orig_w = panel_rgb.shape[:2]
    if orig_h < 40 or orig_w < 60:
        return None
    y50_val = 50.0 if calib.y_scale == "percent" else 0.50
    _, y50_img = calib.data_to_px(np.array([0.0]), np.array([y50_val]))
    y50_p = float(y50_img[0]) - float(crop_y0)
    if not (0.12 * orig_h <= y50_p <= 0.88 * orig_h):
        return None

    arr = panel_rgb.astype(np.float32)
    bg = np.median(arr.reshape(-1, 3), axis=0)
    yc = int(round(y50_p))
    y_lo = max(0, yc - 3)
    y_hi = min(orig_h, yc + 4)
    strip = arr[y_lo:y_hi, :]
    ink_strip = (np.linalg.norm(strip - bg[None, None, :], axis=2) > 22.0).any(axis=0)

    # Require dotted/solid presence across >= 10 of 20 horizontal bins spanning the panel
    bx0 = int(round(0.02 * orig_w))
    bx1 = int(round(0.92 * orig_w))
    if bx1 - bx0 < 20:
        return None
    edges = np.linspace(bx0, bx1, 21, dtype=int)
    n_hit = sum(1 for i in range(20) if bool(ink_strip[edges[i] : max(edges[i] + 1, edges[i + 1])].any()))
    if n_hit < 10:
        return None

    # Confirm left-margin presence (x in [1%..10%]) AND thin horizontal profile (not a shaded block/steep drop)
    lx0 = max(0, int(round(0.01 * orig_w)))
    lx1 = max(lx0 + 4, int(round(0.10 * orig_w)))
    left_on = float(ink_strip[lx0:lx1].mean())
    if left_on < 0.08:
        return None
    above_lo, above_hi = max(0, yc - 12), max(0, yc - 6)
    below_lo, below_hi = min(orig_h, yc + 7), min(orig_h, yc + 13)
    flank_vals: list[float] = []
    if above_hi > above_lo:
        flank_vals.append(float((np.linalg.norm(arr[above_lo:above_hi, lx0:lx1] - bg[None, None, :], axis=2) > 22.0).mean()))
    if below_hi > below_lo:
        flank_vals.append(float((np.linalg.norm(arr[below_lo:below_hi, lx0:lx1] - bg[None, None, :], axis=2) > 22.0).mean()))
    if flank_vals and max(flank_vals) > 0.70 * left_on and max(flank_vals) > 0.20:
        return None
    return y50_p


def _clean_axis_reference_lines(
    panel_rgb: np.ndarray,
    crop_x0: int,
    crop_y0: int,
    calib: AxisCalibration,
) -> tuple[np.ndarray, Optional[float], list[float]]:
    """Non-destructively remove axis-touching dashed/dotted median & landmark guide lines before Stage 3.

    Detects two classic KM publication guide lines that hijack curve tracing:
      1. Vertical dashed/dotted drop-lines running straight down to the X-axis spine (median/landmark drops).
      2. Horizontal dashed/dotted 50% median reference lines starting at the left Y-axis spine (full or partial).

    Preserves every pixel where a real KM curve crosses a guide line by only erasing guide pixels whose
    perpendicular flanking neighbors are background. Solid KM curves and solid vertical steps are never touched.
    """
    y50_existing = _detect_horizontal_50pct_ref_line(panel_rgb, crop_y0, calib)
    if calib.x_residual_px >= 3.0 or calib.y_residual_px >= 3.0:
        return panel_rgb, y50_existing, []
    orig_h, orig_w = panel_rgb.shape[:2]
    if orig_h < 60 or orig_w < 80:
        return panel_rgb, y50_existing, []

    arr = panel_rgb.astype(np.float32)
    bg = np.median(arr.reshape(-1, 3), axis=0)
    bg_u8 = np.clip(np.round(bg), 0, 255).astype(np.uint8)
    dist_bg = np.linalg.norm(arr - bg[None, None, :], axis=2)
    # Guide-line ink requires either high-contrast dark strokes (lum < 115 on light bg) OR chromatic strokes
    # (max-min >= 40, e.g. colored red/blue median drop-lines); neutral light-gray landmark gridlines
    # (e.g. RGB ~175) are already ignored by Stage 3 and should NEVER be altered.
    # Crossing protection uses a sensitive threshold (>22) so even faint colored curves/censoring ticks are 100% preserved!
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
    bg_lum = float(0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2])
    if bg_lum >= 180.0:
        ink = (dist_bg > 95.0) & ((lum < 115.0) | (chroma >= 40.0))
    else:
        ink = dist_bg > 95.0
    curve_ink = dist_bg > 22.0

    # Calibrated bottom X-axis spine y and left Y-axis spine x in panel coordinates
    x0_img, y0_img = calib.data_to_px(np.array([0.0]), np.array([0.0]))
    x_left_p = float(x0_img[0]) - float(crop_x0)
    if not (-8.0 <= x_left_p <= 0.30 * orig_w):
        x_left_p = 0.0
    y_bot_p = float(y0_img[0]) - float(crop_y0)
    if not (0.65 * orig_h <= y_bot_p <= orig_h + 6.0):
        # Truncated Y-axis: look for bottom horizontal axis spine near bottom 15% of panel
        bot_start = int(round(0.85 * orig_h))
        row_dens = ink[bot_start:, :].mean(axis=1)
        if row_dens.size > 0 and float(np.max(row_dens)) >= 0.55:
            y_bot_p = float(bot_start + int(np.argmax(row_dens)))
        else:
            y_bot_p = float(orig_h - 1)

    cleaned = panel_rgb.copy()
    erased_vxs: list[float] = []

    def _runs_1d(mask: np.ndarray) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        s = -1
        for i_m, flg in enumerate(mask.tolist()):
            if flg and s < 0:
                s = i_m
            elif not flg and s >= 0:
                runs.append((s, i_m - 1))
                s = -1
        if s >= 0:
            runs.append((s, len(mask) - 1))
        return runs

    # 1. Vertical dashed/dotted drop-lines touching the X-axis spine
    y_search_bot = min(orig_h - 1, max(10, int(round(y_bot_p)) - 2))
    min_vspan = max(35, int(round(0.18 * y_search_bot)))
    x_scan_lo = max(8, int(round(x_left_p)) + 10)
    x_scan_hi = orig_w - 6
    x_c = x_scan_lo
    while x_c < x_scan_hi:
        # Must have ink within 15 px above the X-axis spine
        bot_win = ink[max(0, y_search_bot - 15) : y_search_bot + 1, x_c]
        if not bot_win.any():
            x_c += 1
            continue
        # Expand narrow vertical stroke width (1..5 px) that shares ink near bottom
        xc0 = x_c
        xc1 = x_c
        while xc1 + 1 < x_scan_hi and (xc1 - xc0) < 4 and ink[max(0, y_search_bot - 15) : y_search_bot + 1, xc1 + 1].any():
            xc1 += 1
        strip_col = ink[: y_search_bot + 1, xc0 : xc1 + 1].any(axis=1)
        ys_on = np.where(strip_col)[0]
        if ys_on.size < 6 or ys_on[-1] < y_search_bot - 15:
            x_c = xc1 + 1
            continue
        y_end = int(ys_on[-1])
        y_top = y_end
        gap_run = 0
        for ry in range(y_end, -1, -1):
            if strip_col[ry]:
                y_top = ry
                gap_run = 0
            else:
                gap_run += 1
                if gap_run > 16:
                    break
        vspan = y_end - y_top + 1
        if vspan >= min_vspan:
            seg_runs = _runs_1d(strip_col[y_top : y_end + 1])
            if len(seg_runs) >= 3:
                dash_hs = [b - a + 1 for a, b in seg_runs]
                gap_hs = [seg_runs[k + 1][0] - seg_runs[k][1] - 1 for k in range(len(seg_runs) - 1)]
                frac_short_dash = sum(1 for dh in dash_hs if dh <= 18) / len(dash_hs)
                frac_clean_gap = sum(1 for gh in gap_hs if 2 <= gh <= 15) / max(1, len(gap_hs))
                lf_x0, lf_x1 = max(0, xc0 - 6), max(0, xc0 - 1)
                rf_x0, rf_x1 = min(orig_w, xc1 + 2), min(orig_w, xc1 + 7)
                lf_ink = curve_ink[y_top : y_end + 1, lf_x0:lf_x1].any(axis=1) if lf_x1 > lf_x0 else np.zeros(vspan, dtype=bool)
                rf_ink = curve_ink[y_top : y_end + 1, rf_x0:rf_x1].any(axis=1) if rf_x1 > rf_x0 else np.zeros(vspan, dtype=bool)
                flank_clear_frac = float(np.mean(~lf_ink & ~rf_ink))
                if frac_short_dash >= 0.70 and frac_clean_gap >= 0.70 and flank_clear_frac >= 0.60:
                    # Erase ONLY isolated vertical-line rows (never touch rows where a horizontal curve crosses!)
                    erased_any = False
                    ex0 = max(0, xc0)
                    ex1 = min(orig_w, xc1 + 1)
                    for idx_r in range(vspan):
                        if not lf_ink[idx_r] and not rf_ink[idx_r]:
                            ry_abs = y_top + idx_r
                            cleaned[ry_abs, ex0:ex1] = bg_u8
                            erased_any = True
                    if erased_any:
                        erased_vxs.append(0.5 * (xc0 + xc1))
                    x_c = xc1 + 2
                    continue
        x_c = xc1 + 1

    # 2. Horizontal dashed/dotted 50% median reference line starting at the left Y-axis spine (full OR partial!)
    y50_ret = y50_existing
    if calib.y_scale in ("proportion", "percent"):
        y50_val = 50.0 if calib.y_scale == "percent" else 0.50
        _, y50_img = calib.data_to_px(np.array([0.0]), np.array([y50_val]))
        y50_p = float(y50_img[0]) - float(crop_y0)
        if 0.12 * orig_h <= y50_p <= 0.88 * orig_h:
            yc50 = int(round(y50_p))
            ylo = max(0, yc50 - 2)
            yhi = min(orig_h, yc50 + 3)
            h_strip = ink[ylo:yhi, :].any(axis=0)
            xs_lo = max(0, int(round(x_left_p)) + 2)
            xs_init = np.where(h_strip[xs_lo : min(orig_w, xs_lo + 18)])[0]
            if xs_init.size > 0:
                hx_start = xs_lo + int(xs_init[0])
                hx_end = hx_start
                gap_h = 0
                for rx in range(hx_start, orig_w):
                    if h_strip[rx]:
                        hx_end = rx
                        gap_h = 0
                    else:
                        gap_h += 1
                        if gap_h > 18:
                            break
                hspan = hx_end - hx_start + 1
                if hspan >= max(24, int(round(0.08 * orig_w))):
                    h_runs = _runs_1d(h_strip[hx_start : hx_end + 1])
                    if len(h_runs) >= 3:
                        dash_ws = [b - a + 1 for a, b in h_runs]
                        gap_ws = [h_runs[k + 1][0] - h_runs[k][1] - 1 for k in range(len(h_runs) - 1)]
                        frac_short_w = sum(1 for dw in dash_ws if dw <= 22) / len(dash_ws)
                        frac_clean_gw = sum(1 for gw in gap_ws if 2 <= gw <= 16) / max(1, len(gap_ws))
                        ab_y0, ab_y1 = max(0, ylo - 5), max(0, ylo - 1)
                        bl_y0, bl_y1 = min(orig_h, yhi + 1), min(orig_h, yhi + 5)
                        ab_ink = curve_ink[ab_y0:ab_y1, hx_start : hx_end + 1].any(axis=0) if ab_y1 > ab_y0 else np.zeros(hspan, dtype=bool)
                        bl_ink = curve_ink[bl_y0:bl_y1, hx_start : hx_end + 1].any(axis=0) if bl_y1 > bl_y0 else np.zeros(hspan, dtype=bool)
                        h_flank_clear = float(np.mean(~ab_ink & ~bl_ink))
                        if frac_short_w >= 0.70 and frac_clean_gw >= 0.70 and h_flank_clear >= 0.60:
                            y50_ret = y50_p
                            for da, db in h_runs:
                                if (db - da + 1) <= 22:
                                    for idx_x in range(max(0, da - 1), min(hspan, db + 2)):
                                        if not ab_ink[idx_x] and not bl_ink[idx_x]:
                                            cleaned[ylo:yhi, hx_start + idx_x] = bg_u8

    return cleaned, y50_ret, erased_vxs


def _is_spurious_stage3_arm(
    arm: ExtractedArm,
    out: dict[str, np.ndarray],
    calib: AxisCalibration,
    curve_type: Literal["survival", "cuminc"],
    dec_w: int,
) -> Optional[str]:
    """Identify indisputable non-curve Stage 3 artifacts (dead seed, floating table border, flat 50% ref line)."""
    if arm.decoded is None or len(arm.values) < 2:
        return "empty"
    active_xs = np.where(arm.decoded.active_cols)[0]
    if len(active_xs) < 2:
        return "empty"

    # 1. Dead Pass-1 seed (Stage 3 Pass-2 itself assigns < 0.30 existence around the given seed!)
    if arm.prompt_source == "pass1_seed" and arm.seed_xy_panel is not None and "exist_prob" in out:
        ex = np.asarray(out["exist_prob"], dtype=np.float32)
        sx_i = int(np.clip(round(arm.seed_xy_panel[0]), 0, max(0, len(ex) - 1)))
        if float(np.max(ex[max(0, sx_i - 6) : min(len(ex), sx_i + 7)])) < 0.30:
            return "dead_seed"

    x_start_frac = float(active_xs[0]) / float(max(dec_w, 1))
    dec_h_val = float(arm.decoded.dec_h or 512)
    y_px_start = float(arm.decoded.y_per_col[active_xs[0]])
    y_px_end = float(arm.decoded.y_per_col[active_xs[-1]])
    dy_px_frac = abs(y_px_end - y_px_start) / max(dec_h_val, 1.0)
    scale_div = y_scale_divisor(calib.y_scale)
    y_norm = np.asarray(arm.values, dtype=np.float64) / scale_div
    dy_norm = float(abs(y_norm[-1] - y_norm[0]))

    # 2. Floating non-origin horizontal table rule / legend bar (scale-invariant in panel vertical fraction
    # so zoomed low-incidence 0..5% cuminc curves with dy_norm=0.03 but dy_px_frac=0.60 are NEVER rejected!)
    if x_start_frac > 0.22 and dy_px_frac < 0.035:
        return "floating_horizontal_rule"
    if x_start_frac > 0.30 and len(arm.steps_px) <= 3:
        return "floating_short_artifact"

    # 3. Full-width flat horizontal 50% median-survival reference line
    if curve_type == "survival" and dy_norm < 0.02 and 0.47 <= float(np.median(y_norm)) <= 0.53:
        return "flat_50pct_ref_line"

    # 4. Flat upper-margin table rule bridged across an empty exist_prob void from t=0
    # (never fires on genuine high-survival curves like hip implants where exist_prob stays high across the span!)
    if curve_type == "survival" and "exist_prob" in out and len(y_norm) >= 2:
        ex_span = np.asarray(out["exist_prob"], dtype=np.float32)[active_xs[0] : active_xs[-1] + 1]
        void_frac = float(np.mean(ex_span < 0.30)) if len(ex_span) > 0 else 0.0
        t_vals = np.asarray(arm.times, dtype=np.float64)
        t_span = max(float(t_vals[-1] - t_vals[0]), 1e-6)
        tail_mask = (t_vals - t_vals[0]) >= 0.15 * t_span
        tail_dy = float(np.ptp(y_norm[tail_mask])) if int(np.sum(tail_mask)) >= 2 else 0.0
        if void_frac >= 0.20 and float(y_norm[-1]) > 0.85 and tail_dy < 0.02 and len(arm.steps_px) <= 5:
            return "flat_table_rule_void"

    return None


def _deduplicate_extracted_arms(
    arms: list[ExtractedArm],
    overlap_mae_thresh_px: float = 4.0,
    min_overlap_frac: float = 0.60,
) -> tuple[list[ExtractedArm], int]:
    """Drop duplicate Pass-1/Pass-2 traces that landed on the exact same curve arm.

    Two arms are considered duplicates when their active column spans overlap by at least
    ``min_overlap_frac`` of the shorter arm and ``mean(|y_a - y_b|) <= overlap_mae_thresh_px``
    in decoder pixel coordinates (or full-image pixels when decoded arrays are unavailable).
    Keeps the lower-uncertainty / longer trace and re-indexes ``arm_id`` sequentially.
    """
    if len(arms) <= 1:
        return arms, 0

    # Prefer keeping traces with more active columns and lower uncertainty
    def _quality(a: ExtractedArm) -> tuple[float, int]:
        n_act = int(np.sum(a.decoded.active_cols)) if a.decoded is not None else len(a.steps_px)
        return (-float(a.uncertainty_fraction), n_act)

    ordered = sorted(arms, key=_quality, reverse=True)
    kept: list[ExtractedArm] = []
    dropped = 0

    for cand in ordered:
        is_dup = False
        for ref in kept:
            if (
                cand.decoded is not None
                and ref.decoded is not None
                and len(cand.decoded.y_per_col) == len(ref.decoded.y_per_col)
            ):
                ov = cand.decoded.active_cols & ref.decoded.active_cols
                n_ov = int(np.sum(ov))
                min_len = max(1, min(int(np.sum(cand.decoded.active_cols)), int(np.sum(ref.decoded.active_cols))))
                if (n_ov / float(min_len)) >= min_overlap_frac:
                    diffs = np.abs(cand.decoded.y_per_col[ov] - ref.decoded.y_per_col[ov])
                    mae = float(np.mean(diffs))
                    frac_close = float(np.mean(diffs <= overlap_mae_thresh_px))
                    if mae <= overlap_mae_thresh_px or frac_close >= 0.65:
                        is_dup = True
                        break
            elif len(cand.steps_px) >= 2 and len(ref.steps_px) >= 2:
                # Fallback comparison on full-image step coordinates
                cx = np.array([p[0] for p in cand.steps_px], dtype=np.float64)
                cy = np.array([p[1] for p in cand.steps_px], dtype=np.float64)
                rx = np.array([p[0] for p in ref.steps_px], dtype=np.float64)
                ry = np.array([p[1] for p in ref.steps_px], dtype=np.float64)
                lo = max(float(cx.min()), float(rx.min()))
                hi = min(float(cx.max()), float(rx.max()))
                shorter = max(1.0, min(float(cx.max() - cx.min()), float(rx.max() - rx.min())))
                if (hi - lo) / shorter >= min_overlap_frac:
                    grid = np.linspace(lo, hi, 64)
                    yc_g = np.interp(grid, cx, cy)
                    yr_g = np.interp(grid, rx, ry)
                    diffs = np.abs(yc_g - yr_g)
                    if float(np.mean(diffs)) <= overlap_mae_thresh_px or float(np.mean(diffs <= overlap_mae_thresh_px)) >= 0.65:
                        is_dup = True
                        break
        if is_dup:
            dropped += 1
        else:
            kept.append(cand)

    # Restore natural top-to-bottom / left-to-right ordering and clean 0..K-1 arm_ids
    for idx, arm in enumerate(kept):
        arm.arm_id = idx
        if re.fullmatch(r"Arm \d+", arm.label):
            arm.label = f"Arm {idx + 1}"
    return kept, dropped



def _blend_stage3_outputs_near_pins(
    old_out: dict[str, np.ndarray],
    new_out: dict[str, np.ndarray],
    pins_dec: Sequence[tuple[float, float]],
    sigma_cols: Optional[float] = None,
) -> dict[str, np.ndarray]:
    """Spatially blend an existing arm's Stage 3 maps with a pin-reseeded pass.

    Keeps the original arm's probability maps strong far from user pins (so already-accurate
    sections stay rock-solid) while giving the newly seeded pass dominant weight around every
    user pin and wherever the original pass missed/clipped the curve tail.
    """
    old_col = np.asarray(old_out["col_y_prob"], dtype=np.float32)
    new_col = np.asarray(new_out["col_y_prob"], dtype=np.float32)
    if old_col.shape != new_col.shape:
        return new_out

    H, W = new_col.shape
    sig = float(sigma_cols) if sigma_cols is not None else max(48.0, 0.14 * float(W))
    xs = np.arange(W, dtype=np.float32)
    if pins_dec:
        w_near = np.zeros(W, dtype=np.float32)
        for px, _ in pins_dec:
            w_near = np.maximum(w_near, np.exp(-0.5 * ((xs - float(px)) / sig) ** 2).astype(np.float32))
    else:
        w_near = np.ones(W, dtype=np.float32)

    alpha = (0.22 + 0.68 * w_near).astype(np.float32)  # 0.90 at pins, 0.22 far from pins
    old_ex = np.asarray(old_out["exist_prob"], dtype=np.float32)
    new_ex = np.asarray(new_out["exist_prob"], dtype=np.float32)
    tail_missing = (old_ex < 0.45) & (new_ex >= 0.45)
    alpha = np.where(tail_missing, np.maximum(alpha, 0.90), alpha)

    blended_col = (1.0 - alpha[None, :]) * old_col + alpha[None, :] * new_col
    blended_col = np.clip(blended_col, 1e-9, 1.0)
    blended_col /= np.sum(blended_col, axis=0, keepdims=True)

    blended_ex = np.where(
        w_near > 0.25,
        np.maximum(old_ex, new_ex),
        (1.0 - alpha) * old_ex + alpha * new_ex,
    )
    blended: dict[str, np.ndarray] = {
        "col_y_prob": blended_col,
        "exist_prob": blended_ex.astype(np.float32),
        "drop_prob": (
            (1.0 - alpha) * np.asarray(old_out["drop_prob"], dtype=np.float32)
            + alpha * np.asarray(new_out["drop_prob"], dtype=np.float32)
        ).astype(np.float32),
        "censor_hm_prob": (
            (1.0 - alpha[None, :]) * np.asarray(old_out["censor_hm_prob"], dtype=np.float32)
            + alpha[None, :] * np.asarray(new_out["censor_hm_prob"], dtype=np.float32)
        ).astype(np.float32),
    }
    if "censor_dens" in old_out and "censor_dens" in new_out:
        od = np.asarray(old_out["censor_dens"], dtype=np.float32)
        nd = np.asarray(new_out["censor_dens"], dtype=np.float32)
        if od.shape == nd.shape:
            a2 = alpha[None, :] if od.ndim == 2 else alpha[None, None, :]
            blended["censor_dens"] = ((1.0 - a2) * od + a2 * nd).astype(np.float32)
    return blended



def decode_stage3_output(
    out: dict[str, np.ndarray],
    panel_rgb: np.ndarray,
    crop_x0: int,
    crop_y0: int,
    calib: AxisCalibration,
    curve_type: Literal["survival", "cuminc"],
    arm_id: int,
    label: str,
    color_rgb: tuple[int, int, int],
    prompt_source: str,
    swatch_box: Optional[BBox] = None,
    seed_xy: Optional[tuple[float, float]] = None,
    guide_pins: Optional[Sequence[tuple[float, float]]] = None,
) -> ExtractedArm:
    dec = decode_monotonic_step_curve(
        col_y_prob=out["col_y_prob"],
        exist_prob=out["exist_prob"],
        drop_prob=out["drop_prob"],
        curve_type=curve_type,
        guide_pins=guide_pins,
    )
    # Axis-plunge guard: catch Viterbi teleporting straight down (>= 35% of axis height in one step)
    # onto the bottom X-axis spine (or a solid axis-touching reference drop-line) while real curve mass
    # remains above the axis (never triggers on genuine gradual declines to S=0 like 10% -> 4% -> 0%!).
    if (
        curve_type == "survival"
        and guide_pins is None
        and calib.y_residual_px < 3.0
        and len(dec.steps_px) >= 2
        and "col_y_prob" in out
    ):
        orig_h_g = max(1, panel_rgb.shape[0])
        dec_h_g = max(1, int(dec.dec_h or out["col_y_prob"].shape[0]))
        dec_w_g = max(1, int(out["col_y_prob"].shape[1]))
        sy_g = float(orig_h_g) / float(dec_h_g)
        _, y0_img_g = calib.data_to_px(np.array([0.0]), np.array([0.0]))
        y_zero_dec = (float(y0_img_g[0]) - float(crop_y0)) / sy_g
        if 0.60 * dec_h_g <= y_zero_dec <= dec_h_g + 6.0:
            y_axis_cut = min(float(dec_h_g - 1), y_zero_dec) - 6.0
            axis_span_h = max(30.0, min(float(dec_h_g - 1), y_zero_dec))
            plunge_col: Optional[int] = None
            for k_st in range(len(dec.steps_px) - 1):
                _xp, yp_st = dec.steps_px[k_st]
                xc_st, yc_st = dec.steps_px[k_st + 1]
                if (yc_st - yp_st) / axis_span_h >= 0.35 and yc_st >= y_axis_cut:
                    plunge_col = int(round(xc_st))
                    break
            if plunge_col is not None and plunge_col < dec_w_g - 6:
                active_xs_g = np.where(dec.active_cols)[0]
                x_end_g = int(active_xs_g[-1]) if active_xs_g.size else plunge_col
                axis_ride_frac = float(max(0, x_end_g - plunge_col)) / float(dec_w_g)
                cut_row = max(1, int(round(y_axis_cut)))
                post_p = out["col_y_prob"][: max(1, cut_row - 4), min(dec_w_g - 1, plunge_col + 4) : x_end_g + 1]
                above_mass = float(np.mean(np.max(post_p, axis=0))) if post_p.size > 0 else 0.0
                # M5 fix: require actual curve probability mass above the axis before masking the axis band
                # (prevents renormalizing background noise into a phantom plateau after a genuine drop to S=0!).
                if above_mass >= 0.08 and (axis_ride_frac >= 0.04 or above_mass >= 0.15):
                    p_guard = np.array(out["col_y_prob"], dtype=np.float64, copy=True)
                    c_start_g = max(0, plunge_col - 4)
                    p_guard[cut_row:, c_start_g:] = 1e-9
                    col_sums = np.sum(p_guard, axis=0, keepdims=True)
                    p_guard = np.where(col_sums > 1e-12, p_guard / np.maximum(col_sums, 1e-12), out["col_y_prob"])
                    dec_guard = decode_monotonic_step_curve(
                        col_y_prob=p_guard,
                        exist_prob=out["exist_prob"],
                        drop_prob=out["drop_prob"],
                        curve_type=curve_type,
                        guide_pins=None,
                    )
                    post_cols = dec_guard.active_cols.copy()
                    post_cols[:plunge_col] = False
                    if np.any(post_cols) and float(np.median(dec_guard.y_per_col[post_cols])) < y_axis_cut - 6.0:
                        dec = dec_guard
            # Case 2: If a survival curve still ends with a giant (>=35%) single-step plunge onto the X-axis band
            # followed only by a flat ride along the X-axis spine (real curve ended, exist_prob tracked axis spine),
            # truncate cleanly right before the spurious axis plunge — UNLESS drop_prob confirms a genuine
            # terminal event drop to S=0!
            y_axis_band2 = min(float(dec_h_g - 1), y_zero_dec) - 10.0
            drop_arr_g = np.asarray(out.get("drop_prob", np.zeros(dec_w_g, dtype=np.float32)), dtype=np.float64)
            for k_st in range(len(dec.steps_px) - 1):
                _xp, yp_st = dec.steps_px[k_st]
                xc_st, yc_st = dec.steps_px[k_st + 1]
                if (yc_st - yp_st) / axis_span_h >= 0.35 and yc_st >= y_axis_band2:
                    p_col2 = int(round(xc_st))
                    active_xs2 = np.where(dec.active_cols)[0]
                    x_end2 = int(active_xs2[-1]) if active_xs2.size else p_col2
                    ride_len2 = x_end2 - p_col2
                    if p_col2 > int(active_xs2[0]) + 5 and ride_len2 >= max(4, int(round(0.03 * dec_w_g))):
                        post_ys2 = dec.y_per_col[p_col2 : x_end2 + 1]
                        cut_row2 = max(1, int(round(y_axis_band2)))
                        post_p2 = out["col_y_prob"][: max(1, cut_row2 - 4), min(dec_w_g - 1, p_col2 + 4) : x_end2 + 1]
                        above_m2 = float(np.mean(np.max(post_p2, axis=0))) if post_p2.size > 0 else 0.0
                        d_lo = max(0, p_col2 - 2)
                        d_hi = min(len(drop_arr_g), p_col2 + 3)
                        drop_ev2 = float(np.max(drop_arr_g[d_lo:d_hi])) if d_hi > d_lo else 0.0
                        # Preserve genuine terminal drop to S=0 when drop_prob strongly confirms a step event
                        # right at p_col2 and it doesn't ride endlessly along the X-axis spine
                        is_genuine_drop = drop_ev2 >= 0.50 and (float(ride_len2) / float(dec_w_g)) < 0.12
                        if float(np.ptp(post_ys2)) <= 4.0 and above_m2 < 0.08 and not is_genuine_drop:
                            kept_steps = [pt for pt in dec.steps_px if pt[0] < float(p_col2) - 1e-6]
                            if kept_steps:
                                end_x = max(kept_steps[-1][0], float(p_col2 - 1))
                                if end_x > kept_steps[-1][0] + 1e-6:
                                    kept_steps.append((end_x, kept_steps[-1][1]))
                                dec.steps_px = kept_steps
                                dec.active_cols[p_col2:] = False
                                dec.y_per_col[p_col2:] = 0.0
                                dec.uncertainty_cols = [c for c in dec.uncertainty_cols if c < p_col2]
                    break
    extract_and_snap_censoring_peaks(
        censor_hm=out["censor_hm_prob"],
        decoded=dec,
        censor_dens=out.get("censor_dens"),
    )
    refined_panel = refine_plateaus_fullres(
        decoded=dec,
        orig_panel_rgb=panel_rgb,
        arm_rgb_hint=color_rgb if prompt_source == "swatch" else None,
        curve_type=curve_type,
        dec_h=dec.dec_h,
    )
    orig_h, orig_w = panel_rgb.shape[:2]
    dec_w = max(1, len(dec.y_per_col))
    dec_h = max(1, dec.dec_h)
    sx = float(orig_w) / float(dec_w)
    sy = float(orig_h) / float(dec_h)

    steps_full = [(float(crop_x0 + x), float(crop_y0 + y)) for x, y in refined_panel]
    if steps_full:
        xs_arr = np.array([p[0] for p in steps_full], dtype=np.float64)
        ys_arr = np.array([p[1] for p in steps_full], dtype=np.float64)
        times, vals = calib.px_to_data(xs_arr, ys_arr)
    else:
        times = np.array([], dtype=np.float64)
        vals = np.array([], dtype=np.float64)

    cens_full = [(float(crop_x0 + cx * sx), float(crop_y0 + cy * sy)) for cx, cy, _ in dec.censor_px]
    if cens_full:
        cxs = np.array([p[0] for p in cens_full], dtype=np.float64)
        cys = np.array([p[1] for p in cens_full], dtype=np.float64)
        c_times, _ = calib.px_to_data(cxs, cys)
        c_scores = np.array([sc for _, _, sc in dec.censor_px], dtype=np.float64)
        # Expand censoring times by integer multiplicity when fused cluster counts > 1
        exp_t: list[float] = []
        exp_s: list[float] = []
        for ct_val, sc_val, cnt in zip(c_times.tolist(), c_scores.tolist(), dec.censor_counts):
            exp_t.extend([ct_val] * max(1, int(cnt)))
            exp_s.extend([sc_val] * max(1, int(cnt)))
        c_times_out = np.asarray(exp_t, dtype=np.float64)
        c_scores_out = np.asarray(exp_s, dtype=np.float64)
    else:
        c_times_out = np.array([], dtype=np.float64)
        c_scores_out = np.array([], dtype=np.float64)

    active_n = max(1, int(np.sum(dec.active_cols)))
    unc_frac = float(len(dec.uncertainty_cols)) / float(active_n)

    # If stroke colour wasn't known from a swatch, sample directly along the decoded curve mask in full-res panel
    if prompt_source != "swatch" and steps_full:
        pts_rgb: list[np.ndarray] = []
        for px_p, py_p in refined_panel:
            ix = int(np.clip(round(px_p), 0, orig_w - 1))
            iy = int(np.clip(round(py_p), 0, orig_h - 1))
            pts_rgb.append(panel_rgb[max(0, iy - 1) : min(orig_h, iy + 2), ix])
        if pts_rgb:
            color_rgb = _sample_dominant_color(np.concatenate(pts_rgb, axis=0))

    return ExtractedArm(
        arm_id=arm_id,
        label=label,
        steps_px=steps_full,
        times=times,
        values=vals,
        censor_times=c_times_out,
        censor_scores=c_scores_out,
        censor_counts=list(dec.censor_counts),
        censor_px=cens_full,
        color_rgb=color_rgb,
        swatch_box=swatch_box,
        seed_xy_panel=seed_xy,
        prompt_source=prompt_source,
        n_init_hint=extract_n_from_label(label),
        uncertainty_fraction=unc_frac,
        decoded=dec,
        stage3_raw=_compact_stage3_raw(out),
    )


def choose_curve_direction_by_viterbi(
    raw_outputs: Sequence[tuple[dict[str, np.ndarray], str, tuple[int, int, int], str, Optional[BBox], Optional[tuple[float, float]]]],
    calib: AxisCalibration,
    panel_rgb: np.ndarray,
    crop_x0: int,
    crop_y0: int,
    energy_margin_thresh: float = 0.08,
) -> tuple[Literal["survival", "cuminc"], float, bool]:
    """Infer ``survival`` vs ``cuminc`` via dual-direction Viterbi DP energies (M3 fix).

    Decodes every substantive (non-dead, non-floating) candidate trace under BOTH monotone
    directions and compares mean per-column DP energies (negative log-likelihood + step
    penalties). When the curves have non-trivial slope, the true direction wins by a large
    margin regardless of Y-axis zoom or calibration fallback; when curves are nearly flat
    (small energy margin), falls back to calibrated start/end vertical priors and reports
    ``is_ambiguous=True`` if vertical placement is also inconclusive.

    Returns ``(curve_type, energy_margin, is_ambiguous)``.
    """
    if getattr(calib, "is_cumhaz", False):
        return "cuminc", 10.0, False
    if not raw_outputs:
        return "survival", 0.0, False

    orig_h = max(1, panel_rgb.shape[0])
    scale_div = y_scale_divisor(calib.y_scale)
    surv_energies: list[float] = []
    ci_energies: list[float] = []
    start_vals: list[float] = []
    end_vals: list[float] = []

    for out, _lbl, _col, p_src, _sb, s_xy in raw_outputs:
        if "col_y_prob" not in out or "exist_prob" not in out:
            continue
        ex_arr = np.asarray(out["exist_prob"], dtype=np.float32)
        dec_w = max(1, int(out["col_y_prob"].shape[1]))
        # Ignore obvious dead Pass-1 seeds before voting on curve direction (M3)
        if p_src == "pass1_seed" and s_xy is not None:
            sx_i = int(np.clip(round(s_xy[0]), 0, max(0, len(ex_arr) - 1)))
            if float(np.max(ex_arr[max(0, sx_i - 6) : min(len(ex_arr), sx_i + 7)])) < 0.30:
                continue
        active_idx = np.where(ex_arr >= 0.5)[0]
        if len(active_idx) < 4:
            continue
        # Ignore floating right-side clutter fragments when other origin-anchored curves exist
        if float(active_idx[0]) / float(dec_w) > 0.30 and len(raw_outputs) > 1:
            continue

        dec_s = decode_monotonic_step_curve(
            col_y_prob=out["col_y_prob"],
            exist_prob=out["exist_prob"],
            drop_prob=out.get("drop_prob"),
            curve_type="survival",
        )
        dec_c = decode_monotonic_step_curve(
            col_y_prob=out["col_y_prob"],
            exist_prob=out["exist_prob"],
            drop_prob=out.get("drop_prob"),
            curve_type="cuminc",
        )
        if len(dec_s.steps_px) >= 2 and len(dec_c.steps_px) >= 2:
            surv_energies.append(dec_s.dp_energy_per_col)
            ci_energies.append(dec_c.dp_energy_per_col)

        if "y_hat_col" in out:
            y_hat = out["y_hat_col"]
            sy = float(orig_h) / float(max(1, out["col_y_prob"].shape[0]))
            _, y0_d = calib.px_to_data(np.array([crop_x0]), np.array([crop_y0 + y_hat[active_idx[0]] * sy]))
            _, y1_d = calib.px_to_data(np.array([crop_x0]), np.array([crop_y0 + y_hat[active_idx[-1]] * sy]))
            start_vals.append(float(y0_d[0]) / scale_div)
            end_vals.append(float(y1_d[0]) / scale_div)

    if surv_energies and ci_energies:
        mean_es = float(np.mean(surv_energies))
        mean_ec = float(np.mean(ci_energies))
        margin = abs(mean_es - mean_ec)
        if margin >= energy_margin_thresh:
            winner: Literal["survival", "cuminc"] = "cuminc" if mean_ec < mean_es else "survival"
            return winner, margin, False
    else:
        margin = 0.0

    # Nearly flat curves (small DP energy margin): fall back to calibrated start/end vertical prior
    if start_vals and float(np.mean(start_vals)) < 0.25 and float(np.mean(end_vals)) >= float(np.mean(start_vals)):
        return "cuminc", margin, False
    is_ambig = bool(
        surv_energies
        and start_vals
        and (0.20 <= float(np.mean(start_vals)) <= 0.70)
        and margin < energy_margin_thresh
    )
    return "survival", margin, is_ambig


def run_stage3(
    pipeline: Any,
    state: DigitizationState,
    curve_type_override: Optional[Literal["survival", "cuminc"]] = None,
    trace_strategy: Literal["pass1_seed", "swatch_first"] = "pass1_seed",
) -> None:
    assert state.layout is not None and state.calibration is not None
    panel_rgb_raw, crop_x0, crop_y0 = crop_panel_for_stage3(state.image, state.layout.plot_panel)
    state.panel_crop_offset = (crop_x0, crop_y0)
    # Non-destructively remove dashed/dotted axis-touching median & landmark reference lines before Stage 3
    panel_rgb, y50_panel, _erased_vxs = _clean_axis_reference_lines(
        panel_rgb_raw, crop_x0, crop_y0, state.calibration
    )

    legend_tokens: list[OCRToken] = []
    if state.layout.legend_box is not None:
        try:
            legend_tokens = pipeline.ocr.read_crop(state.image, state.layout.legend_box)
        except Exception:
            legend_tokens = []

    swatches = state.layout.legend_swatches
    n_risk_rows = len(state.risk_table.n_risk_matrix) if (state.risk_table and state.risk_table.n_risk_matrix) else None
    # Never let a partial 1-row risk-table parse cap Pass-1 embedding discovery to 1 arm!
    n_arms_hint = (
        n_risk_rows
        if (n_risk_rows is not None and n_risk_rows >= 2)
        else (len(swatches) if len(swatches) >= 2 else None)
    )

    raw_outputs: list[tuple[dict[str, np.ndarray], str, tuple[int, int, int], str, Optional[BBox], Optional[tuple[float, float]]]] = []

    use_swatch_first = (
        trace_strategy == "swatch_first"
        and bool(swatches)
        and (n_risk_rows is None or len(swatches) >= n_risk_rows)
    )

    p1_prob_base: Optional[np.ndarray] = None
    if not use_swatch_first:
        # Primary path: Pass-1 discovery (has_swatch=0, seed_map=0) -> embedding seeds -> Pass-2 seed tracing
        p1_out = pipeline.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=None)
        p1_prob = np.array(p1_out["all_curves_prob"], dtype=np.float32, copy=True)
        # Suppress Pass-1 seeding inside in-panel legend boxes and inset clutter boxes
        # (prevents seeding a spurious curve on a legend swatch drawn inside the plot panel!)
        orig_h, orig_w = panel_rgb.shape[:2]
        dec_h, dec_w = p1_prob.shape[:2]
        panel_area = max(1.0, float(orig_w * orig_h))
        suppress_boxes: list[BBox] = []
        if state.layout.legend_box is not None:
            suppress_boxes.append(state.layout.legend_box)
        suppress_boxes.extend(state.layout.inset_boxes)
        for sbox in suppress_boxes:
            ix1 = max(0.0, sbox.x1 - crop_x0)
            iy1 = max(0.0, sbox.y1 - crop_y0)
            ix2 = min(float(orig_w), sbox.x2 - crop_x0)
            iy2 = min(float(orig_h), sbox.y2 - crop_y0)
            if ix2 > ix1 and iy2 > iy1:
                ov_area = (ix2 - ix1) * (iy2 - iy1)
                if ov_area < 0.45 * panel_area:
                    dx1 = max(0, int(np.floor(ix1 * dec_w / max(orig_w, 1))))
                    dy1 = max(0, int(np.floor(iy1 * dec_h / max(orig_h, 1))))
                    dx2 = min(dec_w, int(np.ceil(ix2 * dec_w / max(orig_w, 1))))
                    dy2 = min(dec_h, int(np.ceil(iy2 * dec_h / max(orig_h, 1))))
                    p1_prob[dy1:dy2, dx1:dx2] = 0.0
        # Suppress Pass-1 seeding directly along a detected horizontal 50% median-survival reference line
        if y50_panel is not None:
            y50_dec = int(round(y50_panel * float(dec_h) / float(max(orig_h, 1))))
            band_50 = max(5, int(round(0.014 * dec_h)))
            p1_prob[max(0, y50_dec - band_50) : min(dec_h, y50_dec + band_50 + 1), :] = 0.0
        p1_prob_base = p1_prob.copy()
        seeds = propose_arm_seeds_from_pass1(
            all_curves_prob=p1_prob,
            inst_embed=p1_out["inst_embed"],
            n_arms_hint=n_arms_hint,
        )
        if len(seeds) > 1 and hasattr(pipeline.stage3, "run_batch"):
            seed_outs = pipeline.stage3.run_batch(panel_rgb, [(None, s_xy) for s_xy in seeds])  # type: ignore[attr-defined]
        else:
            seed_outs = [pipeline.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=s_xy) for s_xy in seeds]
        for k, (seed_xy, out) in enumerate(zip(seeds, seed_outs)):
            raw_outputs.append((out, f"Arm {k + 1}", (30, 90, 180), "pass1_seed", None, seed_xy))

    # Swatch fallback (or explicit swatch_first mode) when Pass-1 found 0 seeds and swatches exist
    if not raw_outputs and swatches:
        sw_labels = _extract_legend_labels_for_swatches(swatches, legend_tokens)
        sw_crops: list[tuple[BBox, str, np.ndarray, tuple[int, int, int]]] = []
        for sb, lbl in zip(swatches, sw_labels):
            sx1, sy1 = max(0, int(np.floor(sb.x1))), max(0, int(np.floor(sb.y1)))
            sx2, sy2 = min(state.image.width, max(sx1 + 2, int(np.ceil(sb.x2)))), min(
                state.image.height, max(sy1 + 2, int(np.ceil(sb.y2)))
            )
            sw_arr = np.asarray(state.image.crop((sx1, sy1, sx2, sy2)).convert("RGB"), dtype=np.uint8)
            dom_col = _sample_dominant_color(sw_arr)
            sw_crops.append((sb, lbl, sw_arr, dom_col))
        if len(sw_crops) > 1 and hasattr(pipeline.stage3, "run_batch"):
            sw_outs = pipeline.stage3.run_batch(panel_rgb, [(item[2], None) for item in sw_crops])  # type: ignore[attr-defined]
        else:
            sw_outs = [pipeline.stage3.run(panel_rgb, swatch_rgb=item[2], seed_xy=None) for item in sw_crops]
        for (sb, lbl, _sw_arr, dom_col), out in zip(sw_crops, sw_outs):
            raw_outputs.append((out, lbl, dom_col, "swatch", sb, None))

    if not raw_outputs:
        state.flag_review("no_arms_detected", latch=False)
        state.warnings.append("Stage 3 Pass-1 discovery found no curve seeds — add a manual click seed.")

    # Auto-detect survival vs cumulative incidence via dual-direction Viterbi DP energies (M3)
    if curve_type_override is not None:
        ct: Literal["survival", "cuminc"] = curve_type_override
    else:
        ct, _ct_margin, ct_ambig = choose_curve_direction_by_viterbi(
            raw_outputs=raw_outputs,
            calib=state.calibration,
            panel_rgb=panel_rgb,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
        )
        if ct_ambig:
            state.flag_review("curve_type_ambiguous", latch=True)
            state.warnings.append(
                f"Ambiguous survival vs cumulative-incidence direction (DP margin={_ct_margin:.3f} nats/col) — confirm curve type."
            )
    state.curve_type = ct

    arms: list[ExtractedArm] = []
    rejected_arms: list[tuple[ExtractedArm, str]] = []
    for arm_i, (out, lbl, dom_col, p_src, sb, s_xy) in enumerate(raw_outputs):
        arm = pipeline._decode_stage3_output(
            out=out,
            panel_rgb=panel_rgb,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
            calib=state.calibration,
            curve_type=ct,
            arm_id=arm_i,
            label=lbl,
            color_rgb=dom_col,
            prompt_source=p_src,
            swatch_box=sb,
            seed_xy=s_xy,
        )
        dec_w_arm = int(out["col_y_prob"].shape[1]) if "col_y_prob" in out else 1024
        spurious_reason = (
            _is_spurious_stage3_arm(arm, out, state.calibration, ct, dec_w_arm)
            if p_src == "pass1_seed"
            else None
        )
        if spurious_reason is not None:
            rejected_arms.append((arm, spurious_reason))
        else:
            arms.append(arm)

    # Deduplicate any duplicate Pass-1 seeds that traced the exact same arm curve
    arms, n_dropped = _deduplicate_extracted_arms(arms)
    if n_dropped > 0:
        state.warnings.append(f"Deduplicated {n_dropped} overlapping Pass-1 curve trace(s).")

    # Residual Pass-1 re-seeding: if any Pass-1 seed hit a floating table border / 50% ref line / dead pixel
    # OR deduplication left fewer valid arms than n_arms_hint, mask out traced & rejected pixels from p1_prob
    # and re-seed on remaining unexplained high-confidence curve ink across [8%..94%] of panel width!
    target_reseed_n = max(n_arms_hint or 0, len(arms) + len(rejected_arms))
    if (
        p1_prob_base is not None
        and (len(rejected_arms) > 0 or (n_arms_hint is not None and len(arms) < n_arms_hint))
        and len(arms) < min(target_reseed_n, 6)
    ):
        from scipy.ndimage import uniform_filter

        resid_prob = p1_prob_base.copy()
        r_h, r_w = resid_prob.shape[:2]
        pad_valid = max(10, int(round(0.025 * r_h)))
        pad_rej = max(14, int(round(0.035 * r_h)))

        def _mask_decoded_curve(prob_map: np.ndarray, a_obj: ExtractedArm, pad_y: int) -> None:
            if a_obj.decoded is not None:
                ac = np.where(a_obj.decoded.active_cols)[0]
                for col_i in ac.tolist():
                    if 0 <= col_i < r_w:
                        yc_i = int(round(float(a_obj.decoded.y_per_col[col_i])))
                        prob_map[max(0, yc_i - pad_y) : min(r_h, yc_i + pad_y + 1), max(0, col_i - 2) : min(r_w, col_i + 3)] = 0.0
            if a_obj.seed_xy_panel is not None:
                sx_m = int(round(a_obj.seed_xy_panel[0]))
                sy_m = int(round(a_obj.seed_xy_panel[1]))
                prob_map[max(0, sy_m - pad_y) : min(r_h, sy_m + pad_y + 1), max(0, sx_m - 16) : min(r_w, sx_m + 17)] = 0.0

        for va in arms:
            _mask_decoded_curve(resid_prob, va, pad_valid)
        for ra, _rsn in rejected_arms:
            _mask_decoded_curve(resid_prob, ra, pad_rej)

        resid_prob[:, : int(round(0.08 * r_w))] = 0.0
        resid_prob[:, int(round(0.94 * r_w)) :] = 0.0

        # Allow up to 6 attempts so multi-rule in-panel HR tables (3-4 horizontal lines) can all be
        # cleared before reaching the remaining real curve; exits immediately once target_reseed_n is met.
        max_attempts = 6
        for _att in range(max_attempts):
            if len(arms) >= min(target_reseed_n, 6):
                break
            hi_mask = resid_prob >= 0.45
            if int(np.sum(hi_mask)) < 40:
                break
            # Local curve-mass density without 0.60*W bias so short arms (ending at 20-35% X) are recovered cleanly!
            density = uniform_filter(resid_prob.astype(np.float32), size=(9, 21), mode="constant")
            density = np.where(hi_mask, density, -1.0)
            flat_idx = int(np.argmax(density))
            if float(density.flat[flat_idx]) <= 0.0:
                break
            sy_new, sx_new = divmod(flat_idx, r_w)
            new_seed = (float(sx_new), float(sy_new))
            cand_out = pipeline.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=new_seed)
            cand_arm = pipeline._decode_stage3_output(
                out=cand_out,
                panel_rgb=panel_rgb,
                crop_x0=crop_x0,
                crop_y0=crop_y0,
                calib=state.calibration,
                curve_type=ct,
                arm_id=len(arms),
                label=f"Arm {len(arms) + 1}",
                color_rgb=(30, 90, 180),
                prompt_source="pass1_seed",
                swatch_box=None,
                seed_xy=new_seed,
            )
            c_reason = _is_spurious_stage3_arm(cand_arm, cand_out, state.calibration, ct, r_w)
            if c_reason is None:
                merged_test, dup_cnt = _deduplicate_extracted_arms(arms + [cand_arm])
                if dup_cnt == 0 and len(merged_test) > len(arms):
                    arms.append(cand_arm)
                    _mask_decoded_curve(resid_prob, cand_arm, pad_valid)
                else:
                    # Traced an already-known arm -> suppress local seed region and try remaining ink
                    resid_prob[
                        max(0, sy_new - pad_rej) : min(r_h, sy_new + pad_rej + 1),
                        max(0, sx_new - 32) : min(r_w, sx_new + 33),
                    ] = 0.0
            else:
                _mask_decoded_curve(resid_prob, cand_arm, pad_rej)

    # If every Pass-1 arm was rejected as spurious (rare degenerate plot), fall back to keeping original traces
    if not arms and rejected_arms:
        arms = [ra for ra, _ in rejected_arms]
        state.flag_review("all_arms_rejected_spurious", latch=True)
    elif rejected_arms:
        state.warnings.append(
            f"Rejected {len(rejected_arms)} spurious non-curve Pass-1 trace(s) "
            f"({', '.join(rsn for _, rsn in rejected_arms)}) and re-seeded on residual curve ink."
        )

    for new_idx, a_obj in enumerate(arms):
        a_obj.arm_id = new_idx
        if re.fullmatch(r"Arm \d+", a_obj.label or ""):
            a_obj.label = f"Arm {new_idx + 1}"

    # Match Pass-1 traced arms back to legend swatches/text by colour so real labels & (n=...) hints are preserved
    if swatches and any(a.prompt_source == "pass1_seed" for a in arms):
        _match_traced_arms_to_legend(
            arms,
            state.image,
            swatches,
            legend_tokens,
            ocr=pipeline.ocr,
            legend_box=state.layout.legend_box,
        )

    # Fallback for swatch-free direct floating labels (NEJM / Lancet / NICE CheckMate-816, AZD1222)
    if any(re.fullmatch(r"Arm \d+", a.label or "") for a in arms):
        _match_traced_arms_to_floating_labels(
            arms,
            state.image,
            panel=state.layout.plot_panel,
            ocr=pipeline.ocr,
            legend_box=state.layout.legend_box,
            inset_boxes=state.layout.inset_boxes,
            risk_table=state.risk_table,
        )

    for arm in arms:
        if arm.uncertainty_fraction > 0.15:
            state.flag_review("high_curve_uncertainty", latch=False)
            state.warnings.append(
                f"Arm '{arm.label}' has elevated crossing/occlusion uncertainty ({arm.uncertainty_fraction:.0%} of columns)."
            )

    state.extracted_arms = arms
    state.arm_matches = match_arms_to_risk_table(
        arms,
        state.risk_table,
        curve_type=_effective_curve_type(state),
        y_scale=state.calibration.y_scale,
        start_time=state.start_time,
    )
    match_warns: list[str] = []
    for m in state.arm_matches:
        if m.needs_review:
            state.flag_review("arm_match_uncertain", latch=False)
            match_warns.append(
                f"Low-confidence arm-to-risk-row match for '{m.arm_label}' -> '{m.risk_row_label}' ({m.match_reason}) — please confirm."
            )
    state._match_warnings = match_warns
    state.warnings.extend(match_warns)
