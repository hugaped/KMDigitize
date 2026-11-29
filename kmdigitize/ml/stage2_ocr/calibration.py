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


@dataclass
class TickObservation:
    """One paired tick-spine pixel coordinate and OCR text label."""

    px: float
    raw_text: str
    parsed_value: Optional[float] = None
    has_percent: bool = False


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
    y_scale: str              # "proportion" or "percent"
    x_inliers: int
    y_inliers: int
    warnings: list[str] = field(default_factory=list)

    def px_to_data(self, px_x: np.ndarray | float, px_y: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        t = self.x_slope * np.asarray(px_x, dtype=np.float64) + self.x_intercept
        y = self.y_slope * np.asarray(px_y, dtype=np.float64) + self.y_intercept
        return t, y

    def data_to_px(self, time: np.ndarray | float, y_val: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        px_x = (np.asarray(time, dtype=np.float64) - self.x_intercept) / self.x_slope
        px_y = (np.asarray(y_val, dtype=np.float64) - self.y_intercept) / self.y_slope
        return px_x, px_y


def parse_tick_number(raw_text: str) -> tuple[Optional[float], bool]:
    """Parse axis tick label text supporting %, European commas ('0,25'), and SPSS '.00'."""
    s = raw_text.strip()
    if not s:
        return None, False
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
) -> tuple[float, float, float, int]:
    """Robust 1D linear fit val = slope * px + intercept with sign constraint.

    Returns (slope, intercept, mean_residual_px, n_inliers).
    """
    n = len(px)
    if n < 2:
        raise ValueError(f"Need >= 2 valid ticks to calibrate axis, got {n}")

    best_inliers = np.zeros(n, dtype=bool)
    best_count = -1
    best_err = float("inf")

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
            if cnt > best_count or (cnt == best_count and med_err < best_err):
                best_count = cnt
                best_err = med_err
                best_inliers = inliers

    if best_count < 2:
        # Fallback to plain OLS on all points
        best_inliers = np.ones(n, dtype=bool)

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

    final_resid_px = float(np.mean(np.abs((val_in - intercept) / slope - px_in))) if abs(slope) > 1e-12 else 999.0
    return slope, intercept, final_resid_px, int(best_inliers.sum())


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

    y_px_list, y_val_list, pct_flags = [], [], []
    for o in y_obs:
        v, has_p = parse_tick_number(o.raw_text) if o.parsed_value is None else (o.parsed_value, o.has_percent)
        if v is not None:
            y_px_list.append(o.px)
            y_val_list.append(v)
            pct_flags.append(has_p)

    # Image x increases right (+1); image y increases downward so survival decreases (+y_px -> -1)
    xs, xi, x_res, x_in = _fit_ransac_huber_1d(np.asarray(x_px_list), np.asarray(x_val_list), expected_sign=+1)
    ys, yi, y_res, y_in = _fit_ransac_huber_1d(np.asarray(y_px_list), np.asarray(y_val_list), expected_sign=-1)

    max_y = max(y_val_list) if y_val_list else 1.0
    y_scale = "percent" if (any(pct_flags) or max_y > 1.5) else "proportion"

    if x_res > 1.5:
        warnings.append(f"High x-axis calibration residual ({x_res:.2f} px) — review x-axis ticks")
    if y_res > 1.5:
        warnings.append(f"High y-axis calibration residual ({y_res:.2f} px) — review y-axis ticks")
    if x_in < len(x_px_list):
        warnings.append(f"Rejected {len(x_px_list) - x_in} outlier x-tick OCR reading(s)")
    if y_in < len(y_px_list):
        warnings.append(f"Rejected {len(y_px_list) - y_in} outlier y-tick OCR reading(s)")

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
    )
