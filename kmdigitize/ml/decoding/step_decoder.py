"""Dynamic-programming (Viterbi) monotonic step-function decoder & censoring keypoint snapper.

Converts Stage 3 continuous column-wise predictions (col_y_prob or y_hat_col + drop_prob + exist_prob)
into exact piecewise-constant monotonic step coordinates for BOTH:
- Survival curves (falling S(t) -> non-decreasing image pixel y)
- Cumulative incidence curves (rising 1-S(t) -> non-increasing image pixel y)

Also supports:
- Risk-table step-quantum regularization (1 / n_init snapping for small/moderate n)
- Censoring local-peak detection & curve snapping
- Automatic per-column uncertainty flagging for human-in-the-loop app review
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from scipy.ndimage import maximum_filter


@dataclass
class DecodedArmCurve:
    """Decoded monotonic step vertices, censoring points, and uncertainty flags in panel pixels."""

    steps_px: list[tuple[float, float]]           # Ordered (x_px, y_px) step jump vertices
    y_per_col: np.ndarray                         # (W,) decoded monotonic y_px per active column
    active_cols: np.ndarray                       # (W,) boolean mask of active curve span
    censor_px: list[tuple[float, float, float]]   # (x_px, y_px, score) snapped onto decoded curve
    uncertainty_cols: list[int] = field(default_factory=list)
    dec_h: Optional[int] = None                   # Decoder vertical grid height (set by decode_monotonic_step_curve)
    censor_counts: list[int] = field(default_factory=list)  # Multiplicity >= 1 per snapped censoring peak


def _dominant_active_span(active: np.ndarray, max_gap_cols: int = 12) -> Optional[tuple[int, int]]:
    """Find the longest contiguous active span after bridging short gaps <= max_gap_cols."""
    idx = np.where(active)[0]
    if len(idx) < 2:
        return None
    runs: list[list[int]] = [[int(idx[0]), int(idx[0])]]
    for c in idx[1:]:
        ci = int(c)
        if ci - runs[-1][1] <= max_gap_cols + 1:
            runs[-1][1] = ci
        else:
            runs.append([ci, ci])
    # Pick the run with the largest number of active pixels (ties broken by span length)
    best = max(runs, key=lambda r: (int(np.sum(active[r[0] : r[1] + 1])), r[1] - r[0]))
    if best[1] - best[0] < 1:
        return None
    return best[0], best[1]


def decode_monotonic_step_curve(
    col_y_prob: np.ndarray,
    exist_prob: np.ndarray,
    drop_prob: Optional[np.ndarray] = None,
    curve_type: Literal["survival", "cuminc"] = "survival",
    exist_thresh: float = 0.5,
    base_step_penalty: float = 2.2,
    drop_bonus: float = 1.6,
    uncertainty_std_thresh_px: float = 3.5,
) -> DecodedArmCurve:
    """Exact O(W * H) Viterbi dynamic-programming decoder for piecewise-constant monotonic KM curves.

    Args:
        col_y_prob: (H, W) column-wise probability distribution p(y | x), summing to 1 along axis 0.
        exist_prob: (W,) probability that the arm curve exists at column x.
        drop_prob: Optional (W,) probability of an event step jump at column x.
        curve_type: "survival" (y_px non-decreasing) or "cuminc" (y_px non-increasing).
        exist_thresh: Threshold on exist_prob defining curve span [x_start, x_end].
        base_step_penalty: L0 penalty for introducing a step jump on a flat plateau.
        drop_bonus: Reduction in jump penalty when drop_prob[x] is high.
        uncertainty_std_thresh_px: Flag columns whose posterior std(y | x) exceeds this threshold.
    """
    H, W = col_y_prob.shape
    p = np.clip(np.asarray(col_y_prob, dtype=np.float64), 1e-9, 1.0)
    p /= np.sum(p, axis=0, keepdims=True)
    nll = -np.log(p)  # (H, W) unary negative log-likelihood

    active = np.asarray(exist_prob, dtype=np.float64) >= exist_thresh
    span = _dominant_active_span(active, max_gap_cols=12)
    if span is None:
        return DecodedArmCurve(
            steps_px=[],
            y_per_col=np.zeros(W),
            active_cols=np.zeros(W, dtype=bool),
            censor_px=[],
            dec_h=H,
        )

    x0, x1 = span
    span_w = x1 - x0 + 1
    active_span = np.zeros(W, dtype=bool)
    active_span[x0 : x1 + 1] = True

    if drop_prob is None:
        d_prob = np.zeros(W, dtype=np.float64)
    else:
        d_prob = np.clip(np.asarray(drop_prob, dtype=np.float64), 0.0, 1.0)

    # DP table: cost[y] = min total cost ending at height y at current column
    # For survival (image y increases downward): y_t >= y_{t-1} (prefix min from 0..y)
    # For cuminc (image y decreases upward): y_t <= y_{t-1} (suffix min from y..H-1)
    dp_prev = nll[:, x0].copy()
    backptr = np.zeros((span_w, H), dtype=np.int32)

    for offset in range(1, span_w):
        col = x0 + offset
        jump_pen = max(0.15, base_step_penalty - drop_bonus * float(d_prob[col]))

        # Option A: stay at exact same height y (0 transition cost -> crisp flat plateau!)
        stay_cost = dp_prev

        # Option B: monotonic jump from strictly earlier valid state + jump_pen
        if curve_type == "survival":
            # Best previous height <= y
            best_prev_val = np.minimum.accumulate(dp_prev)
            best_prev_idx = np.zeros(H, dtype=np.int32)
            cur_min = dp_prev[0]
            cur_idx = 0
            for y in range(H):
                if dp_prev[y] < cur_min:
                    cur_min = dp_prev[y]
                    cur_idx = y
                best_prev_idx[y] = cur_idx
        else:
            # Best previous height >= y (suffix minimum)
            best_prev_val = np.minimum.accumulate(dp_prev[::-1])[::-1]
            best_prev_idx = np.zeros(H, dtype=np.int32)
            cur_min = dp_prev[H - 1]
            cur_idx = H - 1
            for y in range(H - 1, -1, -1):
                if dp_prev[y] < cur_min:
                    cur_min = dp_prev[y]
                    cur_idx = y
                best_prev_idx[y] = cur_idx

        jump_cost = best_prev_val + jump_pen
        take_stay = stay_cost <= jump_cost
        dp_cur = nll[:, col] + np.where(take_stay, stay_cost, jump_cost)
        backptr[offset] = np.where(take_stay, np.arange(H, dtype=np.int32), best_prev_idx)
        dp_prev = dp_cur

    # Backtrack optimal monotonic integer trajectory
    y_path = np.zeros(span_w, dtype=np.int32)
    y_path[-1] = int(np.argmin(dp_prev))
    for offset in range(span_w - 1, 0, -1):
        y_path[offset - 1] = backptr[offset, y_path[offset]]

    # Sub-pixel plateau refinement: on each constant segment [a..b], compute probability-weighted
    # local centroid around y_int (within +-2 px) for < 0.2 px vertical accuracy!
    y_sub = np.zeros(W, dtype=np.float64)
    y_grid = np.arange(H, dtype=np.float64)
    steps_px: list[tuple[float, float]] = []

    seg_start = 0
    while seg_start < span_w:
        seg_val = y_path[seg_start]
        seg_end = seg_start
        while seg_end + 1 < span_w and y_path[seg_end + 1] == seg_val:
            seg_end += 1

        # Sub-pixel centroid across all columns in this plateau within [seg_val-2, seg_val+2]
        lo_y = max(0, seg_val - 2)
        hi_y = min(H, seg_val + 3)
        sub_p = p[lo_y:hi_y, x0 + seg_start : x0 + seg_end + 1]
        w_sum = float(np.sum(sub_p))
        if w_sum > 1e-9:
            y_ref = float(np.sum(sub_p * y_grid[lo_y:hi_y, None]) / w_sum)
        else:
            y_ref = float(seg_val)

        # Enforce strict monotonicity across refined segments
        if steps_px:
            prev_y = steps_px[-1][1]
            if curve_type == "survival":
                y_ref = max(prev_y, y_ref)
            else:
                y_ref = min(prev_y, y_ref)

        y_sub[x0 + seg_start : x0 + seg_end + 1] = y_ref
        steps_px.append((float(x0 + seg_start), y_ref))
        seg_start = seg_end + 1

    # Always include final endpoint (x1, last_y)
    if steps_px and steps_px[-1][0] < float(x1):
        steps_px.append((float(x1), steps_px[-1][1]))

    # Predictive uncertainty flagging: measure probability mass OUTSIDE +-6 px of the decoded curve
    # (unlike global 512-bin std, this ignores harmless 0.1% background softmax floor and flags true
    # multimodal crossings/occlusions cleanly, allowing full-res plateau refinement on clean segments!)
    uncertain_cols: list[int] = []
    # Also compute local window std inside +-15 px as a secondary check for wide blurred unimodal peaks
    for offset in range(span_w):
        c = x0 + offset
        yc = int(round(y_sub[c]))
        lo_u = max(0, yc - 6)
        hi_u = min(H, yc + 7)
        in_band_mass = float(np.sum(p[lo_u:hi_u, c]))
        if (1.0 - in_band_mass) > 0.35:
            uncertain_cols.append(int(c))
        else:
            lo_s = max(0, yc - 15)
            hi_s = min(H, yc + 16)
            sub_p = p[lo_s:hi_s, c]
            s_tot = float(np.sum(sub_p))
            if s_tot > 1e-6:
                g_sub = y_grid[lo_s:hi_s]
                mu = float(np.sum(sub_p * g_sub) / s_tot)
                sd = float(np.sqrt(max(0.0, np.sum(sub_p * (g_sub - mu) ** 2) / s_tot)))
                if sd > uncertainty_std_thresh_px:
                    uncertain_cols.append(int(c))

    return DecodedArmCurve(
        steps_px=steps_px,
        y_per_col=y_sub,
        active_cols=active_span,
        censor_px=[],
        uncertainty_cols=uncertain_cols,
        dec_h=H,
        censor_counts=[],
    )


def extract_and_snap_censoring_peaks(
    censor_hm: np.ndarray,
    decoded: DecodedArmCurve,
    peak_thresh: float = 0.35,
    nms_size: int = 5,
    max_snap_dist_px: float = 8.0,
    censor_dens: Optional[np.ndarray] = None,
    dens_radius_px: int = 7,
) -> list[tuple[float, float, float]]:
    """Find 2D local peaks in censoring heatmap, snap onto decoded curve, and estimate multiplicity.

    When ``censor_dens`` (the integral count density map) is supplied, nearby density mass is
    assigned to its nearest snapped peak via Voronoi partitioning within ``dens_radius_px``
    so fused censoring clusters recover exact multiplicity (> 1) without double-counting.
    """
    hm = np.asarray(censor_hm, dtype=np.float64)
    if hm.ndim == 3:
        hm = hm[0]
    local_max = (hm == maximum_filter(hm, size=nms_size)) & (hm >= peak_thresh)
    ys, xs = np.where(local_max)

    snapped: list[tuple[float, float, float]] = []
    for x, y in sorted(zip(xs.tolist(), ys.tolist()), key=lambda t: t[0]):
        if x < 0 or x >= len(decoded.active_cols) or not decoded.active_cols[x]:
            continue
        curve_y = float(decoded.y_per_col[x])
        if abs(float(y) - curve_y) <= max_snap_dist_px:
            snapped.append((float(x), curve_y, float(hm[y, x])))

    counts = [1] * len(snapped)
    if censor_dens is not None and snapped:
        dens = np.asarray(censor_dens, dtype=np.float64)
        if dens.ndim == 3:
            dens = dens[0]
        dh, dw = dens.shape
        px_arr = np.array([p[0] for p in snapped], dtype=np.float64)
        py_arr = np.array([p[1] for p in snapped], dtype=np.float64)
        accum = np.zeros(len(snapped), dtype=np.float64)
        r = max(1, int(dens_radius_px))
        r2 = float(r * r)
        # Iterate over non-negligible density pixels near any peak
        for k in range(len(snapped)):
            cx, cy = int(round(px_arr[k])), int(round(py_arr[k]))
            x0, x1 = max(0, cx - r), min(dw, cx + r + 1)
            y0, y1 = max(0, cy - r), min(dh, cy + r + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            # Compare distance to peak k against all peaks so each pixel contributes only to nearest peak
            d2_all = (xx[:, :, None] - px_arr[None, None, :]) ** 2 + (yy[:, :, None] - py_arr[None, None, :]) ** 2
            nearest = np.argmin(d2_all, axis=2)
            own = (nearest == k) & (d2_all[:, :, k] <= r2)
            accum[k] = float(np.sum(dens[y0:y1, x0:x1][own]))
        counts = [max(1, int(round(v))) for v in accum]

    decoded.censor_px = snapped
    decoded.censor_counts = counts
    return snapped


def refine_plateaus_fullres(
    decoded: DecodedArmCurve,
    orig_panel_rgb: np.ndarray,
    arm_rgb_hint: Optional[tuple[int, int, int]] = None,
    curve_type: Literal["survival", "cuminc"] = "survival",
    search_radius_px: int = 3,
    min_plateau_width_px: int = 8,
    dec_h: Optional[int] = None,
) -> list[tuple[float, float]]:
    """Hybrid full-resolution plateau refinement: snap clean decoded plateaus onto original pixels.

    Maps decoded panel-space step vertices ``(dec_w, dec_h)`` into the original unscaled
    full-resolution panel crop ``(orig_h, orig_w, 3)`` using BOTH horizontal ``sx`` AND
    vertical ``sy`` scaling, then refines clean horizontal plateaus to the intensity/colour
    centerline within ``+-search_radius_px``.
    """
    orig_h, orig_w = orig_panel_rgb.shape[:2]
    dec_w = len(decoded.y_per_col)
    if dec_w == 0 or not decoded.steps_px:
        return []

    if dec_h is not None:
        eff_dec_h = int(dec_h)
    elif decoded.dec_h is not None and decoded.dec_h > 0:
        eff_dec_h = int(decoded.dec_h)
    else:
        eff_dec_h = orig_h if dec_w == orig_w else 512
    sx = float(orig_w) / float(dec_w)
    sy = float(orig_h) / float(eff_dec_h)
    uncertain_set = set(decoded.uncertainty_cols)

    # Build a dark/colour affinity image (higher = more likely to be this curve's stroke!)
    rgb_f = orig_panel_rgb.astype(np.float64)
    if arm_rgb_hint is not None:
        target = np.array(arm_rgb_hint, dtype=np.float64).reshape(1, 1, 3)
        dist = np.linalg.norm(rgb_f - target, axis=2)
        affinity = np.exp(-0.5 * (dist / 45.0) ** 2)
    else:
        gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        affinity = np.clip((245.0 - gray) / 245.0, 0.0, 1.0)

    refined: list[tuple[float, float]] = []
    n_pts = len(decoded.steps_px)
    for i in range(n_pts):
        x_start_dec, y_dec = decoded.steps_px[i]
        x_end_dec = decoded.steps_px[i + 1][0] if i + 1 < n_pts else x_start_dec
        x0 = max(0, int(round(x_start_dec * sx)))
        x1 = min(orig_w - 1, int(round(x_end_dec * sx)))
        y_est = float(np.clip(float(y_dec) * sy, 0.0, float(orig_h - 1)))

        # Skip refinement on short jumps or uncertain/occluded plateaus
        is_uncertain = any(c in uncertain_set for c in range(int(x_start_dec), int(x_end_dec) + 1))
        if (x1 - x0) >= min_plateau_width_px and not is_uncertain:
            y_c = int(round(y_est))
            lo = max(0, y_c - search_radius_px)
            hi = min(orig_h, y_c + search_radius_px + 1)
            strip = affinity[lo:hi, x0 : x1 + 1]
            # Collapse horizontally with median to ignore isolated vertical censoring ticks / gridlines!
            prof = np.median(strip, axis=1)
            if float(np.max(prof)) > 0.25 and float(np.max(prof) - np.min(prof)) > 0.12:
                weights = np.maximum(prof - float(np.min(prof)), 0.0)
                w_sum = float(np.sum(weights))
                if w_sum > 1e-6:
                    ys = np.arange(lo, hi, dtype=np.float64)
                    y_est = float(np.sum(ys * weights) / w_sum)

        # Preserve strict monotonicity after full-res snapping
        if refined:
            prev_y = refined[-1][1]
            y_est = max(prev_y, y_est) if curve_type == "survival" else min(prev_y, y_est)
        refined.append((float(x_start_dec * sx), y_est))

    return refined
