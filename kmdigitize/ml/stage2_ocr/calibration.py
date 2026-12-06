"""Sub-pixel RANSAC / Huber linear axis calibration from major tick-spine keypoints + OCR labels.

Handles all audited publication quirks:
- Standard proportion (0.00-1.00) and percent (0-100 / 0%-100%) y-axes
- Truncated y-axes (survival 40-100%, 80-100%; cuminc 0-0.04, 0-15%, 0-30%)
- Non-zero x-start (Day 15 landmark, Age 20-100)
- European decimal commas ("0,25", "1,0") and IBM SPSS leading-decimal ticks (".00")
- Outlier OCR misreads rejected cleanly via RANSAC + Huber IRLS
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


_NUM_RE = re.compile(r"^[+-]?(?:\d+[.,]?\d*|[.,]\d+)\s*%?$")
_PER_100K_RE = re.compile(r"(?:\bper\s+|/\s*)[1lI][0oO]{2}[\s,\.]?[0oO]{3}\b", re.IGNORECASE)
_PER_10K_RE = re.compile(r"(?:\bper\s+|/\s*)[1lI][0oO][\s,\.]?[0oO]{3}\b", re.IGNORECASE)
_PER_1K_RE = re.compile(
    r"(?:(?:\bper\s+|/\s*)[1lI][\s,\.]?[0oO]{3}\b|\bper\s+thousand\b|\b[1lI][\s,][0oO]{3}\s+(?:women|men|patients|persons|subjects|people|person[- ]?years))",
    re.IGNORECASE,
)
_PCT_TITLE_RE = re.compile(r"(?:\(\s*%\s*\)|%|\bpercent(?:age)?\b)", re.IGNORECASE)
_CUMHAZ_TITLE_RE = re.compile(r"(?:\bcumulative\s+(?:event\s+)?hazards?\b|\bnelson[\s\-–]+aalen\b)", re.IGNORECASE)
_TRAILING_DOT_INT_RE = re.compile(r"^\s*\d+\.\s*$")


def y_scale_divisor(y_scale: Optional[str]) -> float:
    """Return numeric divisor mapping calibrated Y values into [0, 1] proportion."""
    s = (y_scale or "proportion").strip().lower()
    if s == "percent":
        return 100.0
    if s == "per_1000":
        return 1000.0
    if s == "per_10000":
        return 10000.0
    if s == "per_100000":
        return 100000.0
    return 1.0


def detect_y_scale_from_title(title_text: str) -> Optional[str]:
    """Detect epidemiological rate denominators ('per 1,000', 'per 10,000', 'per 100,000') in Y-axis title text."""
    s = (title_text or "").strip()
    if not s:
        return None
    if _PER_100K_RE.search(s):
        return "per_100000"
    if _PER_10K_RE.search(s):
        return "per_10000"
    if _PER_1K_RE.search(s):
        return "per_1000"
    return None


def detect_percent_from_title(title_text: str) -> bool:
    """Return True if Y-axis title explicitly denotes percentage units (e.g. 'Cumulative incidence (%)')."""
    s = (title_text or "").strip()
    return bool(s and _PCT_TITLE_RE.search(s))


def detect_cumhaz_from_title(title_text: str) -> bool:
    """Return True if Y-axis title explicitly denotes Nelson-Aalen cumulative hazard H(t)."""
    s = (title_text or "").strip()
    return bool(s and _CUMHAZ_TITLE_RE.search(s))


@dataclass
class TickObservation:
    """One paired tick-spine pixel coordinate and OCR text label."""

    px: float
    raw_text: str
    parsed_value: Optional[float] = None
    has_percent: bool = False
    confidence: float = 1.0


@dataclass
class AxisCalibration:
    """Calibrated linear mapping between image pixel coordinates and (Time, Survival)."""

    # data = slope * px + intercept
    x_slope: float
    x_intercept: float
    y_slope: float
    y_intercept: float
    x_residual_px: float
    y_residual_px: float
    y_scale: str              # "proportion", "percent", "per_1000", "per_10000", or "per_100000"
    x_inliers: int
    y_inliers: int
    warnings: list[str] = field(default_factory=list)
    x_inlier_mask: list[bool] = field(default_factory=list)
    y_inlier_mask: list[bool] = field(default_factory=list)
    is_cumhaz: bool = False

    @property
    def is_fallback(self) -> bool:
        """True when either axis fell back to a heuristic default instead of a valid RANSAC fit."""
        return bool(self.x_residual_px >= 90.0 or self.y_residual_px >= 90.0)

    def px_to_data(self, px_x: np.ndarray | float, px_y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        t = self.x_slope * np.asarray(px_x, dtype=np.float64) + self.x_intercept
        y = self.y_slope * np.asarray(px_y, dtype=np.float64) + self.y_intercept
        return t, y

    def data_to_px(self, time: np.ndarray | float, y_val: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        px_x = (np.asarray(time, dtype=np.float64) - self.x_intercept) / self.x_slope
        px_y = (np.asarray(y_val, dtype=np.float64) - self.y_intercept) / self.y_slope
        return px_x, px_y


def parse_tick_number(raw_text: str) -> tuple[Optional[float], bool]:
    """Parse axis tick label text supporting %, European commas ('0,25'), SPSS '.00', and tick-stroke artifacts."""
    s = raw_text.strip()
    if not s:
        return None, False
    # Strip trailing/leading axis tick-stroke punctuation artifacts (e.g. '100 :', '50 -', '| 0', '60 ·')
    s = re.sub(r"[\s:;|_—–'\"·•∙°]+$", "", s)
    s = re.sub(r"^[\s:;|_—–'\"·•∙°]+", "", s)
    s = re.sub(r"\s*-\s*$", "", s)
    # Fix common OCR letter-digit confusions on numeric axis strips
    s = s.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")
    s = s.replace("−", "-").replace("–", "-")
    has_pct = "%" in s
    s_clean = s.replace("%", "").strip()
    if not _NUM_RE.match(s_clean):
        return None, has_pct
    # Handle European decimal comma (single comma, e.g., "0,25" or "1,0") vs thousands comma ("1,000")
    if "," in s_clean and "." not in s_clean:
        parts = s_clean.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            s_clean = f"{parts[0]}.{parts[1]}"
        else:
            s_clean = s_clean.replace(",", "")
    else:
        s_clean = s_clean.replace(",", "")

    if s_clean.startswith("."):
        s_clean = "0" + s_clean
    try:
        return float(s_clean), has_pct
    except ValueError:
        return None, has_pct


def _fit_ransac_huber_1d(
    px: np.ndarray,
    val: np.ndarray,
    expected_sign: int,
    inlier_tol_px: float = 2.5,
) -> tuple[float, float, float, np.ndarray, bool]:
    """Robust 1D linear fit val = slope * px + intercept with sign constraint.

    Returns ``(slope, intercept, mean_residual_px, inlier_mask, used_fallback_ols)``.
    """
    n = len(px)
    if n < 2:
        raise ValueError(f"Need >= 2 valid ticks to calibrate axis, got {n}")

    best_inliers = np.zeros(n, dtype=bool)
    best_count = -1
    best_err = float("inf")
    best_span = -1.0

    for i in range(n):
        for j in range(i + 1, n):
            dx = px[j] - px[i]
            if abs(dx) < 3.0:
                continue
            slope = (val[j] - val[i]) / dx
            if slope * expected_sign <= 0:
                continue
            intercept = val[i] - slope * px[i]
            # Measure residual in pixel space (scale-invariant across 0-0.04 vs 0-1500!)
            px_pred = (val - intercept) / slope
            err_px = np.abs(px_pred - px)
            inliers = err_px <= inlier_tol_px
            cnt = int(inliers.sum())
            med_err = float(np.median(err_px[inliers])) if cnt >= 2 else float("inf")
            span = float(np.max(px[inliers]) - np.min(px[inliers])) if cnt >= 2 else 0.0
            # Prefer more inliers; on exact ties (especially cnt == 2 where med_err == 0), prefer wider pixel span!
            better = (
                cnt > best_count
                or (cnt == best_count and med_err < best_err - 1e-6)
                or (cnt == best_count and abs(med_err - best_err) <= 1e-6 and span > best_span)
            )
            if better:
                best_count = cnt
                best_err = med_err
                best_span = span
                best_inliers = inliers

    used_fallback = False
    if best_count < 2:
        # Fallback to plain OLS on all points (flagged loudly for caller!)
        best_inliers = np.ones(n, dtype=bool)
        used_fallback = True

    px_in = px[best_inliers]
    val_in = val[best_inliers]
    # Huber IRLS refinement on inliers
    w = np.ones_like(px_in)
    slope, intercept = 1.0, 0.0
    for _ in range(6):
        W = np.diag(w)
        A = np.column_stack([px_in, np.ones_like(px_in)])
        theta = np.linalg.lstsq(A.T @ W @ A, A.T @ W @ val_in, rcond=None)[0]
        slope, intercept = float(theta[0]), float(theta[1])
        if abs(slope) < 1e-12:
            break
        resid_px = np.abs((val_in - intercept) / slope - px_in)
        w = np.where(resid_px <= 1.0, 1.0, 1.0 / np.maximum(resid_px, 1e-6))

    # Enforce strict monotonicity across the final inlier set along increasing px
    # (prevents OCR digit drops like '3, 2, 15, 18, 2' from ever surviving as inliers!)
    if not used_fallback and int(best_inliers.sum()) >= 2:
        in_idx = np.where(best_inliers)[0]
        order_px = in_idx[np.argsort(px[in_idx])]
        keep_mono: list[int] = [int(order_px[0])]
        for idx_k in order_px[1:]:
            prev_v = float(val[keep_mono[-1]])
            cur_v = float(val[int(idx_k)])
            if (cur_v - prev_v) * expected_sign > 1e-9:
                keep_mono.append(int(idx_k))
            else:
                # Drop whichever of the two has larger residual to the fitted line
                err_prev = abs((prev_v - intercept) / slope - float(px[keep_mono[-1]])) if abs(slope) > 1e-12 else 0.0
                err_cur = abs((cur_v - intercept) / slope - float(px[int(idx_k)])) if abs(slope) > 1e-12 else 0.0
                if err_cur < err_prev:
                    keep_mono[-1] = int(idx_k)
        if len(keep_mono) >= 2 and len(keep_mono) < int(best_inliers.sum()):
            new_mask = np.zeros(n, dtype=bool)
            new_mask[keep_mono] = True
            best_inliers = new_mask
            px_in = px[best_inliers]
            val_in = val[best_inliers]
            w = np.ones_like(px_in)
            for _ in range(4):
                W = np.diag(w)
                A = np.column_stack([px_in, np.ones_like(px_in)])
                theta = np.linalg.lstsq(A.T @ W @ A, A.T @ W @ val_in, rcond=None)[0]
                slope, intercept = float(theta[0]), float(theta[1])
                if abs(slope) < 1e-12:
                    break
                resid_px = np.abs((val_in - intercept) / slope - px_in)
                w = np.where(resid_px <= 1.0, 1.0, 1.0 / np.maximum(resid_px, 1e-6))

    final_resid_px = float(np.mean(np.abs((val_in - intercept) / slope - px_in))) if abs(slope) > 1e-12 else 999.0
    return slope, intercept, final_resid_px, best_inliers, used_fallback


def calibrate_axes(
    x_obs: list[TickObservation],
    y_obs: list[TickObservation],
) -> AxisCalibration:
    """Calibrate x (Time) and y (Survival / CumInc) axes with RANSAC + Huber refinement."""
    warnings: list[str] = []

    x_px_list, x_val_list = [], []
    for o in x_obs:
        v, _ = parse_tick_number(o.raw_text) if o.parsed_value is None else (o.parsed_value, o.has_percent)
        if v is not None:
            x_px_list.append(o.px)
            x_val_list.append(v)

    y_px_list, y_val_list, pct_flags, y_raw_list = [], [], [], []
    for o in y_obs:
        v, has_p = parse_tick_number(o.raw_text) if o.parsed_value is None else (o.parsed_value, o.has_percent)
        if v is not None:
            y_px_list.append(o.px)
            y_val_list.append(v)
            pct_flags.append(has_p)
            y_raw_list.append(o.raw_text)

    # Image x increases right (+1); image y increases downward so survival decreases (+y_px -> -1)
    xs, xi, x_res, x_mask, x_fb = _fit_ransac_huber_1d(np.asarray(x_px_list), np.asarray(x_val_list), expected_sign=+1)
    y_px_arr = np.asarray(y_px_list, dtype=np.float64)
    y_val_arr = np.asarray(y_val_list, dtype=np.float64)
    ys, yi, y_res, y_mask, y_fb = _fit_ransac_huber_1d(y_px_arr, y_val_arr, expected_sign=-1)
    x_in = int(x_mask.sum())
    y_in = int(y_mask.sum())

    # Stata leading-decimal recovery (e.g. '.2, .4, .6, .8, 1' or '0, .25, .5, .75, 1'):
    # CRNN frequently drops leading '.' or flips it to trailing '6.', '2.', causing '1' at top to be rejected
    # and shifting the scale by 10x into percent. Recover ONLY under airtight linear proof!
    if not any(pct_flags) and len(y_px_list) >= 3:
        top_idx = int(np.argmin(y_px_arr))
        bot_idx = int(np.argmax(y_px_arr))
        n_trail_dot = sum(1 for raw in y_raw_list if _TRAILING_DOT_INT_RE.match(raw or ""))
        cand_stata = y_val_arr.copy()
        n_converted = 0
        for k_i, (val_k, raw_k) in enumerate(zip(y_val_list, y_raw_list)):
            if k_i == top_idx and abs(val_k - 1.0) <= 1e-6:
                continue
            if abs(val_k) <= 1e-6:
                continue
            if abs(val_k - round(val_k)) <= 1e-6:
                iv = int(round(val_k))
                if 1 <= iv <= 99 and (iv <= 9 or iv % 5 == 0):
                    cand_stata[k_i] = float(f"0.{iv}")
                    n_converted += 1
        if n_converted >= 2:
            s_ys, s_yi, s_res, s_mask, s_fb = _fit_ransac_huber_1d(y_px_arr, cand_stata, expected_sign=-1)
            s_in = int(s_mask.sum())
            # Proof 1: top tick is '1' and was rejected raw, but converting middle ticks yields strictly more linear inliers
            top_is_one = abs(y_val_list[top_idx] - 1.0) <= 1e-6
            proof_top_one = (
                top_is_one
                and not bool(y_mask[top_idx])
                and bool(s_mask[top_idx])
                and not s_fb
                and s_in > y_in
                and s_in >= 3
                and s_res <= 1.5
            )
            # Proof 2: >=2 literal trailing-dot ticks ('6.', '2.', '5.'), no ticks >= 10 except multiples of 5 <= 95,
            # no interior '1' below higher ticks (which proves an integer 0, 1, 2, ..., 8 scale, never Stata .2..1!),
            # and converted decimals fit cleanly with >= raw inliers
            all_small_stata = all(
                abs(v) <= 1e-6 or (abs(v - round(v)) <= 1e-6 and (int(round(v)) <= 9 or int(round(v)) in (25, 50, 75)))
                for v in y_val_list
            )
            has_non_top_one = any(
                abs(v - 1.0) <= 1e-6 and k_i != top_idx for k_i, v in enumerate(y_val_list)
            )
            proof_trail_dot = (
                n_trail_dot >= 2
                and all_small_stata
                and not has_non_top_one
                and not s_fb
                and s_in >= max(3, y_in)
                and s_res <= 1.5
                and (bot_idx != top_idx)
            )
            if proof_top_one or proof_trail_dot:
                ys, yi, y_res, y_mask, y_fb = s_ys, s_yi, s_res, s_mask, s_fb
                y_in = s_in
                y_val_list = cand_stata.tolist()
                y_val_arr = cand_stata
                warnings.append("Recovered Stata leading-decimal Y-ticks (e.g. .2..1.0)")

    # Sparse 3-tick top-of-axis break tie-break (e.g. 0.0, 10.0 // 100.0):
    # RANSAC 2-of-3 tie defaults to wider pixel span (0..100), inflating the lower segment by 6-10x!
    force_pct_from_top_cap = False
    if len(y_px_list) == 3 and y_in == 2 and not y_fb:
        ord_y = np.argsort(y_px_arr)  # top (smallest px) -> mid -> bot (largest px)
        i_top, i_mid, i_bot = int(ord_y[0]), int(ord_y[1]), int(ord_y[2])
        v_top, v_mid, v_bot = float(y_val_arr[i_top]), float(y_val_arr[i_mid]), float(y_val_arr[i_bot])
        px_top, px_mid, px_bot = float(y_px_arr[i_top]), float(y_px_arr[i_mid]), float(y_px_arr[i_bot])
        if (
            v_top > v_mid > v_bot >= -1e-6
            and (abs(v_top - 100.0) <= 1e-3 or abs(v_top - 1.0) <= 1e-3)
            and (v_top - v_mid) / max(v_mid - v_bot, 1e-6) >= 4.0
            and (px_bot - px_mid) / max(px_bot - px_top, 1.0) >= 0.35
            and bool(y_mask[i_top])
            and not bool(y_mask[i_mid])
        ):
            new_slope = (v_mid - v_bot) / (px_mid - px_bot)
            new_intercept = v_bot - new_slope * px_bot
            ys, yi, y_res = float(new_slope), float(new_intercept), 0.0
            y_mask = np.zeros(3, dtype=bool)
            y_mask[i_mid] = True
            y_mask[i_bot] = True
            y_in = 2
            if abs(v_top - 100.0) <= 1e-3:
                force_pct_from_top_cap = True
            warnings.append(
                f"Top-of-axis break detected (cap {v_top:g} excluded; linear calibration on {v_bot:g}..{v_mid:g})"
            )

    # H3: Compute y_scale strictly over RANSAC INLIERS so a rejected OCR outlier (e.g. '1.0' -> '10')
    # cannot flip a [0, 1] proportion axis into 'percent'! Any inlier > 1.05 cannot be a [0, 1] proportion
    # (captures rare-event percent cumulative-incidence axes like 0.0..1.4% without explicit '%' signs).
    y_inlier_vals = [v for v, ok in zip(y_val_list, y_mask.tolist()) if ok]
    y_inlier_pcts = [p for p, ok in zip(pct_flags, y_mask.tolist()) if ok]
    max_y = max(y_inlier_vals) if y_inlier_vals else 1.0
    y_scale = "percent" if (force_pct_from_top_cap or any(y_inlier_pcts) or max_y > 1.05) else "proportion"

    # Detect broken y-axis (lone 0 tick rejected below a tight linear upper scale, e.g. 0 // 50..100)
    y_outlier_vals = [v for v, ok in zip(y_val_list, y_mask.tolist()) if not ok]
    if (
        len(y_outlier_vals) == 1
        and abs(y_outlier_vals[0]) <= 1e-6
        and y_in >= 3
        and min(y_inlier_vals) > 0.15 * max(max_y, 1.0)
        and y_res <= 1.5
    ):
        warnings.append(
            f"Broken y-axis detected (0 tick below break excluded; linear calibration on upper ticks "
            f"{min(y_inlier_vals):g}..{max_y:g})"
        )

    if x_fb or xs <= 0:
        warnings.append("X-axis RANSAC fallback or non-positive slope — review x-axis ticks manually")
    if y_fb or ys >= 0:
        warnings.append("Y-axis RANSAC fallback or non-negative slope — review y-axis ticks manually")
    if x_res > 1.5:
        warnings.append(f"High x-axis calibration residual ({x_res:.2f} px) — review x-axis ticks")
    if y_res > 1.5:
        warnings.append(f"High y-axis calibration residual ({y_res:.2f} px) — review y-axis ticks")
    if x_in < len(x_px_list):
        warnings.append(f"Rejected {len(x_px_list) - x_in} outlier x-tick OCR reading(s)")
    if y_in < len(y_px_list):
        warnings.append(f"Rejected {len(y_px_list) - y_in} outlier y-tick OCR reading(s)")
    if x_in == 2 and len(x_px_list) >= 4:
        warnings.append(
            f"Low x-axis RANSAC inlier support ({x_in}/{len(x_px_list)} ticks) — review x-axis ticks manually"
        )
    if y_in == 2 and len(y_px_list) >= 4:
        warnings.append(
            f"Low y-axis RANSAC inlier support ({y_in}/{len(y_px_list)} ticks) — review y-axis ticks manually"
        )

    return AxisCalibration(
        x_slope=xs,
        x_intercept=xi,
        y_slope=ys,
        y_intercept=yi,
        x_residual_px=x_res,
        y_residual_px=y_res,
        y_scale=y_scale,
        x_inliers=x_in,
        y_inliers=y_in,
        warnings=warnings,
        x_inlier_mask=[bool(b) for b in x_mask.tolist()],
        y_inlier_mask=[bool(b) for b in y_mask.tolist()],
    )
