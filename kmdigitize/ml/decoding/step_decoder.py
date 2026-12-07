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
from typing import Literal, Optional, Sequence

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
    dp_energy_per_col: float = 0.0                # Mean Viterbi DP cost (NLL + jump penalty) per active column


def _dominant_active_span(
    active: np.ndarray,
    max_gap_cols: Optional[int] = None,
    col_y_prob: Optional[np.ndarray] = None,
    curve_type: Literal["survival", "cuminc"] = "survival",
) -> Optional[tuple[int, int]]:
    """Find the active curve span, bridging DPI-relative gaps and monotonically consistent occlusion segments."""
    W = int(len(active))
    idx = np.where(active)[0]
    if len(idx) < 2:
        return None
    eff_gap = int(max_gap_cols) if max_gap_cols is not None else max(12, int(round(0.035 * W)))
    runs: list[list[int]] = [[int(idx[0]), int(idx[0])]]
    for c in idx[1:]:
        ci = int(c)
        if ci - runs[-1][1] <= eff_gap + 1:
            runs[-1][1] = ci
        else:
            runs.append([ci, ci])

    # Pick the run with the largest number of active pixels (ties broken by span length)
    best_i = max(range(len(runs)), key=lambda i: (int(np.sum(active[runs[i][0] : runs[i][1] + 1])), runs[i][1] - runs[i][0]))
    span_lo, span_hi = runs[best_i][0], runs[best_i][1]

    # Merge any additional substantive active runs (>= 1.5% of width, >= 10 active cols) separated by
    # an occlusion gap (e.g. text callout or curve crossing) when monotonically consistent in y!
    # Guard against bridging a tiny left corner stub across a wide void onto a flat upper-margin table rule.
    min_sub_cols = max(10, int(round(0.015 * W)))
    max_occ_gap = max(eff_gap, int(round(0.22 * W)))
    if len(runs) >= 2 and col_y_prob is not None and col_y_prob.ndim == 2 and col_y_prob.shape[1] == W:
        H = int(col_y_prob.shape[0])
        y_tol = max(8.0, 0.04 * float(H))
        peak_y = np.argmax(col_y_prob, axis=0).astype(np.float64)

        def _run_edge_ys(r0: int, r1: int) -> tuple[float, float, float]:
            ac = np.where(active[r0 : r1 + 1])[0] + r0
            k_e = min(5, len(ac))
            ys_ac = peak_y[ac]
            return float(np.median(ys_ac[:k_e])), float(np.median(ys_ac[-k_e:])), float(np.ptp(ys_ac))

        # Keep only substantive runs (plus the dominant run)
        sub_runs = [
            (r[0], r[1], *_run_edge_ys(r[0], r[1]))
            for i, r in enumerate(runs)
            if i == best_i or int(np.sum(active[r[0] : r[1] + 1])) >= min_sub_cols
        ]
        # Expand left and right from the dominant run across monotonically consistent occlusion gaps
        cur_yl, cur_yr, cur_yspan = _run_edge_ys(span_lo, span_hi)
        cur_lo, cur_hi = span_lo, span_hi
        changed = True
        while changed:
            changed = False
            for r0, r1, r_yl, r_yr, r_yspan in sub_runs:
                if r0 >= cur_lo and r1 <= cur_hi:
                    continue
                if r0 > cur_hi and (r0 - cur_hi) <= max_occ_gap:
                    # Do not bridge across a wide gap (> 8% W) onto a flat upper-margin table rule
                    if (r0 - cur_hi) > int(round(0.08 * W)) and r_yspan <= 3.0 and r_yl < 0.20 * float(H):
                        continue
                    # Do not bridge across an occlusion gap onto a disconnected inset/annotation with > 25% H vertical cliff
                    if abs(r_yl - cur_yr) > 0.25 * float(H):
                        continue
                    mono_ok = (r_yl >= cur_yr - y_tol) if curve_type == "survival" else (r_yl <= cur_yr + y_tol)
                    if mono_ok:
                        cur_hi = r1
                        cur_yr = r_yr
                        changed = True
                elif r1 < cur_lo and (cur_lo - r1) <= max_occ_gap:
                    # Do not let a flat upper-margin table rule pull in a tiny left origin stub across a wide void
                    if (cur_lo - r1) > int(round(0.08 * W)) and cur_yspan <= 3.0 and cur_yl < 0.20 * float(H):
                        continue
                    if abs(cur_yl - r_yr) > 0.25 * float(H):
                        continue
                    mono_ok = (r_yr <= cur_yl + y_tol) if curve_type == "survival" else (r_yr >= cur_yl - y_tol)
                    if mono_ok:
                        cur_lo = r0
                        cur_yl = r_yl
                        changed = True
        span_lo, span_hi = cur_lo, cur_hi

    if span_hi - span_lo < 1:
        return None
    return span_lo, span_hi


def decode_monotonic_step_curve(
    col_y_prob: np.ndarray,
    exist_prob: np.ndarray,
    drop_prob: Optional[np.ndarray] = None,
    curve_type: Literal["survival", "cuminc"] = "survival",
    exist_thresh: float = 0.5,
    base_step_penalty: float = 2.2,
    drop_bonus: float = 1.6,
    uncertainty_std_thresh_px: float = 3.5,
    guide_pins: Optional[Sequence[tuple[float, float]]] = None,
    pin_radius_px: int = 2,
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
        guide_pins: Optional list of user ``(x_dec, y_dec)`` guide waypoints in decoder grid coordinates.
            When supplied, extends the decoded span to cover every pin and smoothly pulls the monotonic
            Viterbi path through ``+-pin_radius_px`` of each pin while still snapping to local neural peaks.
        pin_radius_px: Soft corridor radius around each guide pin inside which neural probabilities dominate.
    """
    H, W = col_y_prob.shape
    p = np.clip(np.asarray(col_y_prob, dtype=np.float64), 1e-9, 1.0)
    p /= np.sum(p, axis=0, keepdims=True)
    nll = -np.log(p)  # (H, W) unary negative log-likelihood

    clamped_pins: list[tuple[int, float]] = []
    if guide_pins:
        for px_raw, py_raw in guide_pins:
            cx = int(np.clip(round(float(px_raw)), 0, max(0, W - 1)))
            cy = float(np.clip(float(py_raw), 0.0, float(max(0, H - 1))))
            clamped_pins.append((cx, cy))

    active = np.asarray(exist_prob, dtype=np.float64) >= exist_thresh
    span = _dominant_active_span(active, max_gap_cols=None, col_y_prob=p, curve_type=curve_type)
    if span is None:
        if len(clamped_pins) >= 2:
            xs_p = [c for c, _ in clamped_pins]
            span = (min(xs_p), max(xs_p))
        elif len(clamped_pins) == 1 and W >= 2:
            cx0 = clamped_pins[0][0]
            span = (max(0, cx0 - 1), min(W - 1, cx0 + 1))
        else:
            return DecodedArmCurve(
                steps_px=[],
                y_per_col=np.zeros(W),
                active_cols=np.zeros(W, dtype=bool),
                censor_px=[],
                dec_h=H,
            )

    x0, x1 = span
    if clamped_pins:
        # Extend active curve span to cover all user guide pins (e.g., recovering a clipped tail!)
        x0 = min(x0, min(c for c, _ in clamped_pins))
        x1 = max(x1, max(c for c, _ in clamped_pins))
        y_idx = np.arange(H, dtype=np.float64)
        rad = float(max(0, int(pin_radius_px)))
        for cx, cy in clamped_pins:
            dist = np.abs(y_idx - cy)
            # Zero-free smooth strong corridor: lets neural peak win inside +-pin_radius_px,
            # forces monotonic Viterbi path sharply back onto the pinned curve outside the corridor.
            pin_pen = 28.0 * np.maximum(0.0, dist - rad) ** 1.5 + 1.5 * dist
            for dx, w_col in ((-1, 0.45), (0, 1.0), (1, 0.45)):
                cc = cx + dx
                if 0 <= cc < W:
                    nll[:, cc] += w_col * pin_pen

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
    idx_arr = np.arange(H, dtype=np.int32)
    is_new_buf = np.empty(H, dtype=bool)
    is_new_buf[0] = True

    for offset in range(1, span_w):
        col = x0 + offset
        jump_pen = max(0.15, base_step_penalty - drop_bonus * float(d_prob[col]))

        # Option A: stay at exact same height y (0 transition cost -> crisp flat plateau!)
        stay_cost = dp_prev

        # Option B: monotonic jump from strictly earlier valid state + jump_pen (vectorized exact prefix/suffix argmin)
        if curve_type == "survival":
            best_prev_val = np.minimum.accumulate(dp_prev)
            is_new_buf[1:] = dp_prev[1:] < best_prev_val[:-1]
            best_prev_idx = np.maximum.accumulate(np.where(is_new_buf, idx_arr, 0))
        else:
            dp_rev = dp_prev[::-1]
            rev_min = np.minimum.accumulate(dp_rev)
            is_new_buf[1:] = dp_rev[1:] < rev_min[:-1]
            rev_arg = np.maximum.accumulate(np.where(is_new_buf, idx_arr, 0))
            best_prev_val = rev_min[::-1]
            best_prev_idx = (H - 1) - rev_arg[::-1]

        jump_cost = best_prev_val + jump_pen
        take_stay = stay_cost <= jump_cost
        dp_cur = nll[:, col] + np.where(take_stay, stay_cost, jump_cost)
        backptr[offset] = np.where(take_stay, idx_arr, best_prev_idx)
        dp_prev = dp_cur

    # Backtrack optimal monotonic integer trajectory
    y_path = np.zeros(span_w, dtype=np.int32)
    y_path[-1] = int(np.argmin(dp_prev))
    mean_dp_energy = float(dp_prev[y_path[-1]]) / float(max(span_w, 1))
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
        dp_energy_per_col=mean_dp_energy,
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

        # M5 fix: when the terminal vertex is the flat right endpoint of the last plateau (no jump at x1),
        # inherit the refined plateau height directly so we never create a spurious 1-px terminal drop!
        if i == n_pts - 1 and n_pts >= 2 and refined and abs(y_dec - decoded.steps_px[i - 1][1]) <= 1e-6:
            y_est = refined[-1][1]
        else:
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


def eval_step_curve_y_at_x(steps_px: Sequence[tuple[float, float]], x_query: float) -> Optional[float]:
    """Evaluate a piecewise-constant right-continuous step curve ``steps_px`` at pixel coordinate ``x_query``."""
    if not steps_px:
        return None
    pts = sorted([(float(x), float(y)) for x, y in steps_px], key=lambda p: p[0])
    if x_query <= pts[0][0]:
        return pts[0][1]
    y_val = pts[0][1]
    for x, y in pts:
        if x <= x_query:
            y_val = y
        else:
            break
    return y_val


def patch_curve_segment_px(
    steps_px: Sequence[tuple[float, float]],
    patch_points_px: Sequence[tuple[float, float]],
    curve_type: Literal["survival", "cuminc"] = "survival",
) -> list[tuple[float, float]]:
    """Splice user-clicked monotonic step waypoints into an existing curve, leaving outside segments intact.

    Everything strictly before the leftmost patch pin and strictly after the rightmost patch pin is
    preserved untouched (with only minimal clamping if an adjacent pre-existing error would violate
    monotonicity with the user's pins). If the rightmost pin extends past the original curve, the tail
    is cleanly extended to that pin.
    """
    if not patch_points_px:
        return [(float(x), float(y)) for x, y in steps_px]

    # Sort user clicks by x and enforce monotonicity among the user's patch anchors
    raw_patch = sorted([(float(x), float(y)) for x, y in patch_points_px], key=lambda p: p[0])
    patch_pts: list[tuple[float, float]] = []
    for px, py in raw_patch:
        if not patch_pts:
            patch_pts.append((px, py))
            continue
        prev_x, prev_y = patch_pts[-1]
        y_mono = max(prev_y, py) if curve_type == "survival" else min(prev_y, py)
        if abs(px - prev_x) < 0.25:
            # Replace at virtually identical x (e.g. accidental double-click)
            patch_pts[-1] = (prev_x, y_mono)
        else:
            patch_pts.append((px, y_mono))

    if not steps_px:
        return patch_pts

    orig = sorted([(float(x), float(y)) for x, y in steps_px], key=lambda p: p[0])
    px_min = patch_pts[0][0]
    px_max = patch_pts[-1][0]
    y_start_anchor = patch_pts[0][1]
    y_end_anchor = patch_pts[-1][1]

    # 1. Keep everything strictly left of px_min (minimally clamp if an earlier error dipped past y_start_anchor)
    left_pts: list[tuple[float, float]] = []
    for x, y in orig:
        if x < px_min - 1e-6:
            y_clamped = min(y, y_start_anchor) if curve_type == "survival" else max(y, y_start_anchor)
            if left_pts:
                prev_y = left_pts[-1][1]
                y_clamped = max(prev_y, y_clamped) if curve_type == "survival" else min(prev_y, y_clamped)
            left_pts.append((x, y_clamped))

    # 2. Keep everything strictly right of px_max (preserving exact tail level at px_max if original continues)
    right_pts: list[tuple[float, float]] = []
    orig_max_x = orig[-1][0]
    if orig_max_x > px_max + 0.5:
        y_resume = eval_step_curve_y_at_x(orig, px_max)
        if y_resume is not None:
            y_resume_c = max(y_end_anchor, y_resume) if curve_type == "survival" else min(y_end_anchor, y_resume)
            if abs(y_resume_c - y_end_anchor) > 0.25:
                right_pts.append((px_max + 0.5, y_resume_c))
        for x, y in orig:
            if x > px_max + 0.5:
                y_clamped = max(y_end_anchor, y) if curve_type == "survival" else min(y_end_anchor, y)
                if right_pts:
                    prev_y = right_pts[-1][1]
                    y_clamped = max(prev_y, y_clamped) if curve_type == "survival" else min(prev_y, y_clamped)
                right_pts.append((x, y_clamped))

    combined = left_pts + patch_pts + right_pts
    # Compact redundant interior flat points while preserving exact first & last endpoints and every step
    if len(combined) <= 2:
        return combined
    compacted: list[tuple[float, float]] = [combined[0]]
    for pt in combined[1:-1]:
        if abs(pt[1] - compacted[-1][1]) > 1e-6:
            compacted.append(pt)
    if abs(combined[-1][0] - compacted[-1][0]) > 1e-6 or abs(combined[-1][1] - compacted[-1][1]) > 1e-6:
        compacted.append(combined[-1])
    return compacted
