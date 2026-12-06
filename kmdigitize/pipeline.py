"""100% offline staged & editable Kaplan-Meier digitization pipeline.

Supports:
- Cropped raster images (PNG/JPG/TIFF) AND PDFs (page selection + optional crop)
- Exact Vector PDF fast-path with automatic fallback to raster ML vision pipeline
- Stage 1 (ONNX layout + tick-spine detector) -> deskew
- Stage 2 (1D spine/tick refiner + offline RapidOCR + RANSAC calibration + structured risk-table parser)
- Stage 3 (ONNX FP32 ConvNeXt-FPN Pass-1/Pass-2 curve & censoring extractor + Viterbi + full-res refiner)
- Multi-cue Arm <-> Label <-> Risk-Table matching with explicit low-confidence review flags
- Stage 4 (Constrained censoring-aware IPD primary, optional Guyot 2012 comparison & PAVA ensemble uncertainty)
- Direct curve summaries (median, landmarks, RMST) when neither risk table nor N is available (never fabricates N)
- Fast incremental re-computation after user edits (`recompute_from_edits`) + closed-loop QC overlay export
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.ml.decoding.step_decoder import (
    DecodedArmCurve,
    decode_monotonic_step_curve,
    eval_step_curve_y_at_x,
    extract_and_snap_censoring_peaks,
    patch_curve_segment_px,
    refine_plateaus_fullres,
)
from kmdigitize.ml.onnx_runners import (
    CurveExtractorBackend,
    LayoutDetectorBackend,
    Stage1LayoutResult,
    Stage1OnnxDetector,
    Stage3OnnxExtractor,
    crop_panel_for_stage3,
)
from kmdigitize.ml.stage1_layout.deskew import deskew_image
from kmdigitize.ml.stage2_ocr.calibration import (
    AxisCalibration,
    TickObservation,
    _fit_ransac_huber_1d,
    calibrate_axes,
    detect_cumhaz_from_title,
    detect_percent_from_title,
    detect_y_scale_from_title,
    parse_tick_number,
    y_scale_divisor,
)
from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR
from kmdigitize.ml.stage2_ocr.risk_table import (
    OCRToken,
    ParsedRiskTable,
    parse_risk_cell,
    parse_risk_table_tokens,
    sanitize_risk_row_with_curve,
)
from kmdigitize.ml.stage2_ocr.spine_refiner import (
    SpineGeometry,
    detect_axis_spines,
    detect_spine_ticks,
    refine_tick_positions,
)
from kmdigitize.ml.stage3_curves.model import propose_arm_seeds_from_pass1
from kmdigitize.reconstruction.constrained_ipd import (
    EnsembleIPDResult,
    PairwiseEnsembleHR,
    compute_ensemble_pairwise_hr,
    reconstruct_ipd_constrained,
    reconstruct_ipd_ensemble,
)
from kmdigitize.reconstruction.guyot import GuyotResult, _prepare_curve, reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import (
    ArmSummaryStats,
    PairwiseComparisonStats,
    _first_crossing,
    _km_eval_at,
    compute_arm_summary,
    compute_study_summary,
)
from kmdigitize.schema import BBox
from kmdigitize.vector_pdf.extractor import VectorKMExtraction, extract_km_from_pdf


_N_IN_LABEL_RE = re.compile(r"(?:\b[nN]\s*[:=]\s*|\(\s*[nN]\s*[:=]?\s*)([\d,]+)\s*\)?")


@dataclass
class ExtractedArm:
    """Digitized pixel-space and data-space trajectory for a single curve arm."""

    arm_id: int
    label: str
    steps_px: list[tuple[float, float]]           # Full-image (x, y) pixel coordinates
    times: np.ndarray
    values: np.ndarray                            # Raw calibrated y values (survival or cuminc, in y_scale)
    censor_times: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    censor_scores: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    censor_counts: list[int] = field(default_factory=list)
    censor_px: list[tuple[float, float]] = field(default_factory=list)  # Full-image pixel coords
    color_rgb: tuple[int, int, int] = (30, 90, 180)
    swatch_box: Optional[BBox] = None
    seed_xy_panel: Optional[tuple[float, float]] = None
    prompt_source: str = "swatch"                 # swatch, pass1_seed, user_click, vector_pdf
    n_init_hint: Optional[int] = None             # Optional N parsed from legend label "(n=240)"
    uncertainty_fraction: float = 0.0
    decoded: Optional[DecodedArmCurve] = None
    stage3_raw: Optional[dict[str, np.ndarray]] = None  # Cached Stage 3 probability maps for fast pin-guided re-decode


@dataclass
class ArmMatchInfo:
    """Pairing between an extracted curve arm and a parsed risk-table row."""

    arm_id: int
    arm_label: str
    risk_row_idx: Optional[int]
    risk_row_label: Optional[str]
    match_confidence: float
    match_reason: str
    needs_review: bool = False


@dataclass
class DirectCurveSummary:
    """Curve-level summary statistics computed straight from digitized (t, S) without requiring IPD/N."""

    arm_id: int
    arm_label: str
    median: Optional[float]
    rmst: float
    rmst_tau: float
    landmarks: dict[float, float]


@dataclass
class DigitizationState:
    """Complete staged & editable state for one digitized KM figure."""

    source_path: Optional[Path]
    source_kind: Literal["vector_pdf", "raster_ml"]
    image: Image.Image
    deskew_angle_deg: float = 0.0
    layout: Optional[Stage1LayoutResult] = None
    spine: Optional[SpineGeometry] = None
    x_ticks_obs: list[TickObservation] = field(default_factory=list)
    y_ticks_obs: list[TickObservation] = field(default_factory=list)
    calibration: Optional[AxisCalibration] = None
    curve_type: Literal["survival", "cuminc"] = "survival"
    start_time: float = 0.0
    risk_table: Optional[ParsedRiskTable] = None
    extracted_arms: list[ExtractedArm] = field(default_factory=list)
    arm_matches: list[ArmMatchInfo] = field(default_factory=list)
    n_init_overrides: dict[int, int] = field(default_factory=dict)
    direct_curve_summaries: list[DirectCurveSummary] = field(default_factory=list)
    ipd_constrained: Optional[pd.DataFrame] = None
    ipd_guyot: Optional[pd.DataFrame] = None
    arm_results_constrained: list[GuyotResult] = field(default_factory=list)
    arm_results_guyot: list[GuyotResult] = field(default_factory=list)
    ensemble_results: dict[int, EnsembleIPDResult] = field(default_factory=dict)
    ensemble_pairwise_hrs: list[PairwiseEnsembleHR] = field(default_factory=list)
    arm_summaries: list[ArmSummaryStats] = field(default_factory=list)
    pairwise_comparisons: list[PairwiseComparisonStats] = field(default_factory=list)
    vector_extraction: Optional[VectorKMExtraction] = None
    panel_crop_offset: tuple[int, int] = (0, 0)
    use_censoring_ticks: bool = True
    warnings: list[str] = field(default_factory=list)
    _match_warnings: list[str] = field(default_factory=list)
    _stage4_warnings: list[str] = field(default_factory=list)
    needs_review: bool = False


def extract_n_from_label(text: str) -> Optional[int]:
    """Extract sample size N from legend/arm text such as 'Pembrolizumab (n=240)' or 'Placebo, N = 1,050'."""
    m = _N_IN_LABEL_RE.search(text or "")
    if not m:
        return None
    try:
        val = int(m.group(1).replace(",", ""))
        return val if val >= 2 else None
    except ValueError:
        return None


def _sample_dominant_color(rgb_arr: np.ndarray, mask: Optional[np.ndarray] = None) -> tuple[int, int, int]:
    """Sample dominant non-white stroke RGB colour from a swatch crop or curve pixels."""
    if rgb_arr.size == 0:
        return (40, 90, 180)
    pts = rgb_arr[mask] if (mask is not None and np.any(mask)) else rgb_arr.reshape(-1, 3)
    if len(pts) == 0:
        return (40, 90, 180)
    # Exclude near-white background pixels when darker stroke pixels exist
    non_white = pts[np.mean(pts, axis=1) < 230.0]
    use = non_white if len(non_white) >= 5 else pts
    med = np.median(use, axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _pair_ticks_with_ocr(
    tick_coords: list[float],
    ocr_tokens: list[OCRToken],
    axis: Literal["x", "y"],
    max_pair_dist_px: float = 45.0,
) -> list[TickObservation]:
    """Pair refined tick-spine coordinates 1-to-1 with numeric OCR tick labels."""
    parsed_tokens: list[tuple[OCRToken, float, bool]] = []
    for tok in ocr_tokens:
        val, has_pct = parse_tick_number(tok.text)
        if val is not None:
            parsed_tokens.append((tok, val, has_pct))

    if not parsed_tokens:
        return []

    # Fallback when Stage 1 missed tick spines: use OCR label centers directly
    if len(tick_coords) < 2:
        obs = [
            TickObservation(
                px=(tok.cx if axis == "x" else tok.cy),
                raw_text=tok.text,
                parsed_value=val,
                has_percent=has_pct,
                confidence=float(tok.confidence),
            )
            for tok, val, has_pct in parsed_tokens
        ]
        obs.sort(key=lambda o: o.px)
        return obs

    # Build capped 1D distance matrix so an unmatched end tick cannot shift valid interior pairs off by one slot!
    t_arr = np.asarray(tick_coords, dtype=np.float64)
    o_arr = np.asarray([tok.cx if axis == "x" else tok.cy for tok, _, _ in parsed_tokens], dtype=np.float64)
    raw_cost = np.abs(t_arr[:, None] - o_arr[None, :])
    cost = np.minimum(raw_cost, float(max_pair_dist_px) + 1.0)
    r_idx, c_idx = linear_sum_assignment(cost)

    obs: list[TickObservation] = []
    for ri, ci in zip(r_idx.tolist(), c_idx.tolist()):
        if float(raw_cost[ri, ci]) <= max_pair_dist_px:
            tok, val, has_pct = parsed_tokens[ci]
            obs.append(
                TickObservation(
                    px=float(t_arr[ri]),
                    raw_text=tok.text,
                    parsed_value=val,
                    has_percent=has_pct,
                    confidence=float(tok.confidence),
                )
            )
    obs.sort(key=lambda o: o.px)
    return obs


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


_NON_ARM_FLOATING_RE = re.compile(
    r"(\bhr\b|hazard\s+ratio|log[\s-]?rank|\bp\s*[=<>≤≥]|95%\s*ci|\bci\b\s*[,:=]|"
    r"\bmedian\b|\bmonths?\b|\byears?\b|\bdays?\b|\bweeks?\b|follow[\s-]?up|"
    r"no\.?\s*at\s*risk|number\s+at\s+risk|overall\s+survival|progression[\s-]?free|"
    r"event[\s-]?free|cumulative\s+incidence|probability|proportion|percent|\bcensor(?:ed|ing)?\b)",
    re.IGNORECASE,
)


def _match_traced_arms_to_floating_labels(
    arms: list[ExtractedArm],
    image: Image.Image,
    panel: BBox,
    ocr: OfflineOCR,
    legend_box: Optional[BBox] = None,
    inset_boxes: Sequence[BBox] = (),
    risk_table: Optional[ParsedRiskTable] = None,
) -> None:
    """Match swatch-free floating direct curve labels (e.g. NEJM/NICE CheckMate-816, AZD1222) to generic arms.

    Groups vertically stacked multi-line text blocks inside the plot panel and right margin, filters
    numeric/statistical callouts and boxed legends, deduplicates repeated in-panel vs right-margin
    label pairs, and assigns each generic arm to its spatially closest label block via Hungarian matching.
    """
    generic_idx = [i for i, a in enumerate(arms) if re.fullmatch(r"Arm \d+", a.label or "") and len(a.steps_px) >= 2]
    if not generic_idx:
        return

    srch = BBox(
        x1=float(max(0.0, panel.x1 + 0.08 * panel.width)),
        y1=float(max(0.0, panel.y1 - 8.0)),
        x2=float(min(float(image.width), panel.x2 + 0.36 * panel.width)),
        y2=float(min(float(image.height), panel.y2)),
    )
    if srch.width < 30.0 or srch.height < 30.0:
        return

    raw_toks = ocr.read_crop(image, srch)
    if not raw_toks:
        return

    # 1. Keep only alphabetic arm-like text tokens outside a detected legend_box
    #    (Stage 1 frequently tags floating direct arm labels as `inset_clutter`, so filter stat callouts by text,
    #    while excluding compact boxed legends where text position does NOT correspond to individual curve heights!)
    cand_toks: list[OCRToken] = []
    for t in raw_toks:
        txt = (t.text or "").strip()
        if sum(ch.isalpha() for ch in txt) < 3:
            continue
        if _NON_ARM_FLOATING_RE.search(txt):
            continue
        if legend_box is not None and (
            legend_box.x1 - 4.0 <= t.cx <= legend_box.x2 + 4.0
            and legend_box.y1 - 4.0 <= t.cy <= legend_box.y2 + 4.0
        ):
            continue
        cand_toks.append(t)

    if not cand_toks:
        return

    # 2. Group vertically stacked multi-line label fragments into cohesive text blocks
    #    (never merge a new line into a block that ALREADY matches a risk-table row label!)
    rt_real_labels = (
        [rl for rl in risk_table.row_labels if rl and not re.fullmatch(r"Arm \d+", rl.strip())]
        if (risk_table is not None and risk_table.row_labels)
        else []
    )
    cand_toks.sort(key=lambda t: (t.cy, t.cx))
    med_h = float(np.median([max(6.0, t.box.height) for t in cand_toks]))
    blocks: list[dict[str, object]] = []
    for t in cand_toks:
        placed = False
        for blk in blocks:
            bx1, by1, bx2, by2 = float(blk["x1"]), float(blk["y1"]), float(blk["x2"]), float(blk["y2"])
            bcx = 0.5 * (bx1 + bx2)
            bw = max(1.0, bx2 - bx1)
            h_ov = min(t.box.x2, bx2) - max(t.box.x1, bx1)
            aligned_x = (h_ov > 0.0) or (abs(t.cx - bcx) <= 0.45 * max(bw, t.box.width) + 28.0)
            v_gap = t.box.y1 - by2
            same_line = abs(t.cy - 0.5 * (by1 + by2)) <= 0.65 * med_h and abs(t.box.x1 - bx2) <= 2.2 * med_h
            if (aligned_x and -0.4 * med_h <= v_gap <= max(14.0, 1.25 * med_h)) or same_line:
                toks_list = blk["tokens"]
                assert isinstance(toks_list, list)
                if rt_real_labels and not same_line:
                    cur_txt = " ".join(tk.text.strip() for tk in toks_list).strip()
                    cur_best = max(_text_similarity(cur_txt, rl) for rl in rt_real_labels)
                    merged_best = max(_text_similarity(f"{cur_txt} {t.text.strip()}", rl) for rl in rt_real_labels)
                    # Do not glue a separate adjacent arm label onto an already-complete arm label!
                    if cur_best >= 0.80 and merged_best <= cur_best + 0.02:
                        continue
                toks_list.append(t)
                blk["x1"] = min(bx1, t.box.x1)
                blk["y1"] = min(by1, t.box.y1)
                blk["x2"] = max(bx2, t.box.x2)
                blk["y2"] = max(by2, t.box.y2)
                placed = True
                break
        if not placed:
            blocks.append(
                {
                    "tokens": [t],
                    "x1": float(t.box.x1),
                    "y1": float(t.box.y1),
                    "x2": float(t.box.x2),
                    "y2": float(t.box.y2),
                }
            )

    parsed_blocks: list[tuple[str, float, float]] = []
    for blk in blocks:
        toks_list = blk["tokens"]
        assert isinstance(toks_list, list)
        toks_list.sort(key=lambda tk: (round(tk.cy / max(med_h * 0.7, 1.0)), tk.cx))
        full_txt = " ".join(tk.text.strip() for tk in toks_list).strip()
        if sum(ch.isalpha() for ch in full_txt) < 3 or _NON_ARM_FLOATING_RE.search(full_txt):
            continue
        cx = 0.5 * (float(blk["x1"]) + float(blk["x2"]))
        cy = 0.5 * (float(blk["y1"]) + float(blk["y2"]))
        parsed_blocks.append((full_txt, cx, cy))

    if not parsed_blocks:
        return

    # 3. Deduplicate repeated near-identical labels (e.g. in-panel & right-margin copies on CheckMate-816)
    #    Use strict SequenceMatcher ratio (NOT substring bonus!) so 'Chemotherapy' never merges into 'Nivolumab + chemotherapy'!
    def _clean_norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

    groups: list[list[tuple[str, float, float]]] = []
    for pb in parsed_blocks:
        merged = False
        c_pb = _clean_norm(pb[0])
        for grp in groups:
            if SequenceMatcher(None, c_pb, _clean_norm(grp[0][0])).ratio() >= 0.85:
                grp.append(pb)
                merged = True
                break
        if not merged:
            groups.append([pb])

    # When a risk table has real non-generic arm names, prefer floating label groups matching those row labels
    if rt_real_labels:
        rt_matched_groups = [
            grp for grp in groups if max(_text_similarity(grp[0][0], rl) for rl in rt_real_labels) >= 0.45
        ]
        if len(rt_matched_groups) >= len(generic_idx):
            groups = rt_matched_groups

    if not groups:
        return

    # 4. Score vertical/endpoint distance from each label group to each generic arm trajectory
    n_g = len(generic_idx)
    n_l = len(groups)
    dist_mat = np.full((n_g, n_l), 1e6, dtype=np.float64)

    for gi, arm_i in enumerate(generic_idx):
        steps = arms[arm_i].steps_px
        xs = [p[0] for p in steps]
        min_x, max_x = min(xs), max(xs)
        end_y = steps[-1][1]
        for lj, grp in enumerate(groups):
            best_d = 1e6
            for _txt, bx, by in grp:
                if bx > max_x + 15.0:
                    d = abs(by - end_y) + 0.12 * (bx - max_x)
                else:
                    qx = float(np.clip(bx, min_x, max_x))
                    y_at = eval_step_curve_y_at_x(steps, qx)
                    d = abs(by - float(y_at)) if y_at is not None else 1e6
                if d < best_d:
                    best_d = d
            dist_mat[gi, lj] = best_d

    r_ind, c_ind = linear_sum_assignment(dist_mat)
    max_dist = max(95.0, 0.30 * panel.height)
    min_margin = max(12.0, 0.04 * panel.height)
    # Global assignment gap: cost increase if we forbid the chosen pair (captures mutual exclusivity across arms!)
    opt_total = float(sum(dist_mat[r, c] for r, c in zip(r_ind.tolist(), c_ind.tolist())))

    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        d_best = float(dist_mat[ri, ci])
        alts = [float(dist_mat[ri, k]) for k in range(n_l) if k != ci]
        local_margin = (min(alts) - d_best) if alts else 999.0
        # Compute swap/alternative global margin by forbidding (ri, ci)
        global_margin = local_margin
        if n_g >= 2 and n_l >= 2:
            alt_mat = dist_mat.copy()
            alt_mat[ri, ci] = 1e6
            ar, ac = linear_sum_assignment(alt_mat)
            alt_total = float(sum(alt_mat[r, c] for r, c in zip(ar.tolist(), ac.tolist())))
            if alt_total < 5e5:
                global_margin = max(local_margin, alt_total - opt_total)
        if d_best <= max_dist and (global_margin >= min_margin or n_g == 1):
            arm_obj = arms[generic_idx[ri]]
            chosen_lbl = groups[ci][0][0]
            arm_obj.label = chosen_lbl
            if arm_obj.n_init_hint is None:
                arm_obj.n_init_hint = extract_n_from_label(chosen_lbl)


def _rgb_to_lab(rgb: tuple[int, int, int] | np.ndarray) -> np.ndarray:
    """Convert an sRGB 0..255 triple to perceptual CIE Lab (D65) for robust curve/swatch/RT color matching."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    x = (0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]) / 0.95047
    y = (0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]) / 1.00000
    z = (0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f = np.where(np.array([x, y, z]) > eps, np.cbrt(np.maximum(np.array([x, y, z]), 0.0)), (kap * np.array([x, y, z]) + 16.0) / 116.0)
    return np.array([116.0 * f[1] - 16.0, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])], dtype=np.float64)


def _delta_e_lab(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    """Perceptual CIE76 Lab color distance between two RGB triples."""
    return float(np.linalg.norm(_rgb_to_lab(rgb1) - _rgb_to_lab(rgb2)))


def _sample_risk_table_row_colors(
    image: Image.Image,
    rt_box: BBox,
    parsed_rt: ParsedRiskTable,
    panel_left_x: float,
) -> Optional[list[Optional[tuple[int, int, int]]]]:
    """Sample dominant ink RGB color for each risk-table row (handles R survminer colored labels/dashes/digits).

    Returns None on standard all-black monochrome risk tables so color cues are ONLY activated when
    rows are genuinely color-encoded (>=1 chromatic row and meaningful pairwise color spread).
    """
    if not parsed_rt.row_ys or len(parsed_rt.row_ys) != len(parsed_rt.n_risk_matrix) or len(parsed_rt.row_ys) < 2:
        return None
    w, h = image.size
    ys = parsed_rt.row_ys
    steps = [abs(b - a) for a, b in zip(ys, ys[1:]) if abs(b - a) > 4.0]
    hh = max(7, min(18, int(round(0.38 * float(np.median(steps)))))) if steps else 11
    arr_full = np.asarray(image.convert("RGB"), dtype=np.float32)

    lx1 = max(0, int(np.floor(rt_box.x1)))
    lx2 = min(w, int(np.ceil(max(panel_left_x + 4.0, rt_box.x1 + 24.0))))
    rx2 = min(w, int(np.ceil(rt_box.x2)))

    row_cols: list[Optional[tuple[int, int, int]]] = []
    any_chromatic = False

    for ry in ys:
        y1 = max(0, int(round(ry)) - hh)
        y2 = min(h, int(round(ry)) + hh + 1)
        if y2 - y1 < 4 or rx2 - lx1 < 12:
            row_cols.append(None)
            continue
        strip_full = arr_full[y1:y2, lx1:rx2]
        bg = np.median(strip_full.reshape(-1, 3), axis=0)

        def _extract_chromatic_or_ink(patch: np.ndarray, min_chroma_px: int) -> tuple[Optional[tuple[int, int, int]], bool]:
            if patch.size == 0:
                return None, False
            flat = patch.reshape(-1, 3)
            dist = np.linalg.norm(flat - bg[None, :], axis=1)
            ink_px = flat[dist > 35.0]
            if len(ink_px) < 4:
                return None, False
            sat = np.max(ink_px, axis=1) - np.min(ink_px, axis=1)
            chroma_px = ink_px[sat >= 35.0]
            if len(chroma_px) >= min_chroma_px:
                top_n = max(min_chroma_px, len(chroma_px) // 2)
                top_idx = np.argsort(-sat[sat >= 35.0])[:top_n]
                med = np.median(chroma_px[top_idx], axis=0)
                return (int(round(med[0])), int(round(med[1])), int(round(med[2]))), True
            # Achromatic ink (e.g. black row alongside red/green rows in Circulation/survminer!)
            dark_n = max(4, len(ink_px) // 2)
            dark_idx = np.argsort(-dist[dist > 35.0])[:dark_n]
            med = np.median(ink_px[dark_idx], axis=0)
            return (int(round(med[0])), int(round(med[1])), int(round(med[2]))), False

        # 1. Prefer left label / colored-dash swatch region; fall back to full numeric row (e.g. colored digits)
        left_patch = arr_full[y1:y2, lx1:lx2] if lx2 > lx1 + 4 else np.empty((0, 0, 3), dtype=np.float32)
        col_l, is_ch_l = _extract_chromatic_or_ink(left_patch, min_chroma_px=6)
        if is_ch_l and col_l is not None:
            row_cols.append(col_l)
            any_chromatic = True
            continue
        col_f, is_ch_f = _extract_chromatic_or_ink(strip_full, min_chroma_px=15)
        if is_ch_f and col_f is not None:
            row_cols.append(col_f)
            any_chromatic = True
            continue
        row_cols.append(col_l if col_l is not None else col_f)

    if not any_chromatic:
        return None
    valid_cols = [c for c in row_cols if c is not None]
    if len(valid_cols) < 2:
        return None
    # Verify rows actually differ in color (not a uniformly tinted table with all identical blue text!)
    max_pair_de = max(
        _delta_e_lab(valid_cols[a], valid_cols[b])
        for a in range(len(valid_cols))
        for b in range(a + 1, len(valid_cols))
    )
    if max_pair_de < 18.0:
        return None
    return row_cols


def _match_traced_arms_to_legend(
    arms: list[ExtractedArm],
    image: Image.Image,
    swatches: list[BBox],
    legend_tokens: list[OCRToken],
    max_color_dist: float = 80.0,
    min_color_margin: float = 18.0,
    ocr: Optional[OfflineOCR] = None,
    legend_box: Optional[BBox] = None,
) -> None:
    """Attach legend labels, (n=...) hints, and swatch boxes to Pass-1 traced arms by stroke colour.

    Supports both vertical multi-row legends AND horizontal single-line legends (e.g., JACC / R survminer
    top/bottom strips where DBNet merges '— Arm A — Arm B' into one token) by cropping each individual
    swatch's right-hand label slot with batched cell OCR.
    """
    if not arms or not swatches:
        return
    sw_labels = _extract_legend_labels_for_swatches(swatches, legend_tokens)

    # Detect horizontal/multi-column legends (any 2 swatches sharing a row) OR missing/merged legend tokens
    has_horiz_pair = False
    for i in range(len(swatches)):
        cy_i = 0.5 * (swatches[i].y1 + swatches[i].y2)
        for j in range(i + 1, len(swatches)):
            cy_j = 0.5 * (swatches[j].y1 + swatches[j].y2)
            tol_h = max(14.0, 1.2 * max(swatches[i].height, swatches[j].height))
            if abs(cy_i - cy_j) <= tol_h:
                has_horiz_pair = True
                break
        if has_horiz_pair:
            break

    has_generic_or_merged = (
        not legend_tokens
        or any(re.fullmatch(r"Arm \d+", lbl) for lbl in sw_labels)
        or (len(swatches) >= 2 and len(legend_tokens) == 1)
    )
    if ocr is not None and (has_horiz_pair or has_generic_or_merged) and hasattr(ocr, "read_cells_batch"):
        slot_boxes: list[BBox] = []
        slot_indices: list[int] = []
        w_img, h_img = float(image.width), float(image.height)
        for i, sb in enumerate(swatches):
            scy = 0.5 * (sb.y1 + sb.y2)
            tol_y = max(14.0, 1.2 * sb.height)
            next_right_x = min(
                [
                    other.x1 - 3.0
                    for j, other in enumerate(swatches)
                    if j != i and abs(0.5 * (other.y1 + other.y2) - scy) <= tol_y and other.x1 > sb.x2
                ],
                default=(
                    float(legend_box.x2 + 4.0)
                    if (legend_box is not None and legend_box.x2 > sb.x2 + 8.0)
                    else min(w_img, sb.x2 + max(180.0, 0.22 * w_img))
                ),
            )
            sx1 = min(w_img - 4.0, sb.x2 + 2.0)
            sx2 = min(w_img, next_right_x)
            half_h = max(14.0, 0.75 * sb.height)
            sy1 = max(0.0, (legend_box.y1 - 2.0) if (legend_box is not None and not has_horiz_pair is False and legend_box.height <= 90.0) else (scy - half_h))
            sy2 = min(h_img, (legend_box.y2 + 2.0) if (legend_box is not None and not has_horiz_pair is False and legend_box.height <= 90.0) else (scy + half_h))
            if sx2 - sx1 >= 10.0 and sy2 - sy1 >= 8.0:
                slot_boxes.append(BBox(x1=sx1, y1=sy1, x2=sx2, y2=sy2))
                slot_indices.append(i)
        if slot_boxes:
            try:
                slot_res = ocr.read_cells_batch(image, slot_boxes)  # type: ignore[attr-defined]
                import unicodedata

                for idx_s, (stxt, sconf) in zip(slot_indices, slot_res):
                    norm_s = unicodedata.normalize("NFKC", (stxt or "").strip())
                    clean_stxt = re.sub(r"^[\s—–\-•·+|:]+", "", norm_s)
                    clean_stxt = re.sub(r"[\s|:]+$", "", clean_stxt).strip()
                    if clean_stxt and sconf >= 0.25:
                        sw_labels[idx_s] = clean_stxt
            except Exception:
                pass

    sw_colors: list[tuple[int, int, int]] = []
    for sb in swatches:
        sx1, sy1 = max(0, int(np.floor(sb.x1))), max(0, int(np.floor(sb.y1)))
        sx2 = min(image.width, max(sx1 + 2, int(np.ceil(sb.x2))))
        sy2 = min(image.height, max(sy1 + 2, int(np.ceil(sb.y2))))
        sw_arr = np.asarray(image.crop((sx1, sy1, sx2, sy2)).convert("RGB"), dtype=np.uint8)
        sw_colors.append(_sample_dominant_color(sw_arr))

    n_a, n_s = len(arms), len(swatches)
    dist = np.zeros((n_a, n_s), dtype=np.float64)
    for i, arm in enumerate(arms):
        for j, sc in enumerate(sw_colors):
            dist[i, j] = _delta_e_lab(arm.color_rgb, sc)

    # Perceptual Lab distance thresholds (~28 Lab ≈ 75 RGB; margin ~8 Lab ≈ 18 RGB)
    max_lab_dist = 36.0 if max_color_dist >= 75.0 else float(max_color_dist * 0.45)
    min_lab_margin = 7.0 if min_color_margin >= 15.0 else float(min_color_margin * 0.4)
    r_ind, c_ind = linear_sum_assignment(dist)
    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        d_best = float(dist[ri, ci])
        alts = [float(dist[ri, k]) for k in range(n_s) if k != ci]
        margin = (min(alts) - d_best) if alts else 999.0
        if d_best <= max_lab_dist and (margin >= min_lab_margin or (n_a == 1 and n_s == 1)):
            lbl = sw_labels[ci]
            if lbl and not re.fullmatch(r"Arm \d+", lbl):
                arms[ri].label = lbl
                arms[ri].n_init_hint = extract_n_from_label(lbl)
            arms[ri].swatch_box = swatches[ci]


def _extract_legend_labels_for_swatches(
    swatches: list[BBox],
    legend_tokens: list[OCRToken],
) -> list[str]:
    """Pair each legend swatch box with the OCR label text immediately to its right on the same line."""
    if not swatches:
        return []
    if not legend_tokens:
        return [f"Arm {i + 1}" for i in range(len(swatches))]

    labels: list[str] = []
    for i, sb in enumerate(swatches):
        scy = 0.5 * (sb.y1 + sb.y2)
        tol_y = max(12.0, 1.1 * sb.height)
        # Collect tokens to the right of swatch center on the same horizontal row, stopping before any next swatch to the right
        next_right_x = min(
            [other.x1 for j, other in enumerate(swatches) if j != i and abs(0.5 * (other.y1 + other.y2) - scy) <= tol_y and other.x1 > sb.x2],
            default=float("inf"),
        )
        row_toks = [
            t for t in legend_tokens
            if abs(t.cy - scy) <= tol_y and t.cx > sb.x1 and t.cx < next_right_x
        ]
        row_toks.sort(key=lambda t: t.cx)
        txt = " ".join(t.text.strip() for t in row_toks).strip()
        labels.append(txt or f"Arm {i + 1}")
    return labels


def _text_similarity(a: str, b: str) -> float:
    """Normalized fuzzy similarity between an arm legend label and a risk-table row label."""
    ca = re.sub(r"[^a-z0-9]+", " ", (a or "").lower()).strip()
    cb = re.sub(r"[^a-z0-9]+", " ", (b or "").lower()).strip()
    if not ca or not cb:
        return 0.0
    # Ignore generic placeholder labels ("Arm 1", "Arm 2")
    if re.fullmatch(r"arm \d+", ca) or re.fullmatch(r"arm \d+", cb):
        return 0.0
    seq_sim = SequenceMatcher(None, ca, cb).ratio()
    toks_a = set(ca.split())
    toks_b = set(cb.split())
    jaccard = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
    # Only grant substring bonus when strings have comparable lengths (prevents 'Chemotherapy' scoring 0.85 vs 'Nivolumab + chemotherapy'!)
    len_ratio = min(len(ca), len(cb)) / max(1, max(len(ca), len(cb)))
    substr_bonus = 0.85 if ((ca in cb or cb in ca) and min(len(ca), len(cb)) >= 3 and len_ratio >= 0.65) else 0.0
    return max(seq_sim, jaccard, substr_bonus)


def _survival_vs_risk_consistency(
    arm: ExtractedArm,
    risk_times: list[float],
    risk_counts: list[Optional[int]],
    curve_type: Literal["survival", "cuminc"],
    y_scale: Literal["proportion", "percent"],
    start_time: float = 0.0,
    study_retention_at_t: Optional[dict[float, float]] = None,
) -> float:
    """Score consistency in [0, 1] between a curve's S(t) trajectory and a risk-table row's n_risk(t)/n_0.

    Under non-negative censoring, n_risk(t) / n_0 <= S(t) (up to small discretization noise).
    When ``study_retention_at_t`` (estimated shared administrative retention 1 - C(t) across arms)
    is provided, compares ``n_risk(t)/n_0`` against ``S(t) * retention(t)`` so higher-survival arms
    naturally align with higher risk-fraction rows rather than lower-survival curves!
    """
    valid = [(float(rt), int(nr)) for rt, nr in zip(risk_times, risk_counts) if nr is not None]
    if len(valid) < 2 or valid[0][1] <= 0 or len(arm.times) < 2:
        return 0.5
    t_norm, s_norm = _prepare_curve(arm.times, arm.values, curve_type=curve_type, y_scale=y_scale, start_time=start_time)
    t0_ref, n0_int = valid[0]
    n0 = float(n0_int)
    s0_ref = max(_km_eval_at(t_norm, s_norm, t0_ref), 0.05)
    violations: list[float] = []
    gaps: list[float] = []
    for rt, nr in valid[1:]:
        r_frac = float(nr) / n0
        s_at = _km_eval_at(t_norm, s_norm, rt)
        cond_s = min(1.0, s_at / s0_ref)
        # Positive violation when risk fraction exceeds conditional survival S(t)/S(t0)
        violations.append(max(0.0, r_frac - cond_s - 0.015))
        ret = study_retention_at_t.get(rt, 1.0) if study_retention_at_t is not None else 1.0
        expected_r = cond_s * ret
        gaps.append(abs(expected_r - r_frac))
    mean_viol = float(np.mean(violations))
    mean_gap = float(np.mean(gaps))
    # Heavy penalty for physical violations + preference for shared-censoring alignment
    return float(np.clip(np.exp(-12.0 * mean_viol) * np.exp(-3.0 * mean_gap), 0.0, 1.0))


def match_arms_to_risk_table(
    arms: list[ExtractedArm],
    risk_table: Optional[ParsedRiskTable],
    curve_type: Literal["survival", "cuminc"] = "survival",
    y_scale: Literal["proportion", "percent"] = "proportion",
    start_time: float = 0.0,
    manual_mapping: Optional[dict[int, Optional[int]]] = None,
) -> list[ArmMatchInfo]:
    """Match extracted curve arms 1-to-1 with parsed risk-table rows using text + statistical consistency.

    Always produces a best-guess pairing so downstream reconstruction can proceed, while flagging
    ``needs_review=True`` whenever text cues are absent/weak and risk-drop consistency cannot
    cleanly distinguish two arms.
    """
    if not arms:
        return []

    if risk_table is None or not risk_table.n_risk_matrix:
        return [
            ArmMatchInfo(
                arm_id=a.arm_id,
                arm_label=a.label,
                risk_row_idx=None,
                risk_row_label=None,
                match_confidence=1.0,
                match_reason="no_risk_table",
                needs_review=False,
            )
            for a in arms
        ]

    n_arms = len(arms)
    n_rows = len(risk_table.n_risk_matrix)

    if manual_mapping is not None:
        out: list[ArmMatchInfo] = []
        for a in arms:
            r_i = manual_mapping.get(a.arm_id)
            if r_i is not None and 0 <= r_i < n_rows:
                rlbl = risk_table.row_labels[r_i]
                out.append(
                    ArmMatchInfo(
                        arm_id=a.arm_id,
                        arm_label=a.label if not re.fullmatch(r"Arm \d+", a.label) else rlbl,
                        risk_row_idx=r_i,
                        risk_row_label=rlbl,
                        match_confidence=1.0,
                        match_reason="user_override",
                        needs_review=False,
                    )
                )
            else:
                out.append(
                    ArmMatchInfo(
                        arm_id=a.arm_id,
                        arm_label=a.label,
                        risk_row_idx=None,
                        risk_row_label=None,
                        match_confidence=1.0,
                        match_reason="user_unmatched",
                        needs_review=False,
                    )
                )
        return out

    # Estimate study-wide administrative retention 1 - C(t) = mean(r_frac(t)) / mean(S(t)) across arms
    study_ret: Optional[dict[float, float]] = None
    if n_arms >= 2 and n_rows >= 2 and risk_table.timepoints:
        prep_curves = [
            _prepare_curve(a.times, a.values, curve_type=curve_type, y_scale=y_scale, start_time=start_time)
            for a in arms
            if len(a.times) >= 2
        ]
        if prep_curves:
            ret_map: dict[float, float] = {}
            for col_j, rt in enumerate(risk_table.timepoints):
                r_fracs = []
                for row in risk_table.n_risk_matrix:
                    if row and row[0] is not None and row[0] > 0 and col_j < len(row) and row[col_j] is not None:
                        r_fracs.append(float(row[col_j]) / float(row[0]))
                s_vals = [_km_eval_at(tn, sn, float(rt)) for tn, sn in prep_curves]
                if r_fracs and s_vals and float(np.mean(s_vals)) > 0.05:
                    ret_map[float(rt)] = float(np.clip(float(np.mean(r_fracs)) / float(np.mean(s_vals)), 0.05, 1.0))
            if ret_map:
                study_ret = ret_map

    text_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    stat_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    color_mat = np.zeros((n_arms, n_rows), dtype=np.float64)
    color_de_mat = np.full((n_arms, n_rows), 999.0, dtype=np.float64)
    rt_cols = risk_table.row_colors_rgb if (risk_table.row_colors_rgb and len(risk_table.row_colors_rgb) == n_rows) else None
    has_color_cue = False
    if rt_cols is not None and sum(c is not None for c in rt_cols) >= 2:
        # Also verify extracted arms themselves have distinct colors (skip monochrome curve plots)
        arm_cols = [a.color_rgb for a in arms]
        arm_spread = max(
            (_delta_e_lab(arm_cols[p], arm_cols[q]) for p in range(n_arms) for q in range(p + 1, n_arms)),
            default=0.0,
        )
        if arm_spread >= 16.0:
            has_color_cue = True

    for i, arm in enumerate(arms):
        for j in range(n_rows):
            text_mat[i, j] = _text_similarity(arm.label, risk_table.row_labels[j])
            stat_mat[i, j] = _survival_vs_risk_consistency(
                arm,
                risk_table.timepoints,
                risk_table.n_risk_matrix[j],
                curve_type,
                y_scale,
                start_time=start_time,
                study_retention_at_t=study_ret,
            )
            if has_color_cue and rt_cols is not None and rt_cols[j] is not None:
                de = _delta_e_lab(arm.color_rgb, rt_cols[j])  # type: ignore[arg-type]
                color_de_mat[i, j] = de
                color_mat[i, j] = float(np.exp(-de / 28.0))

    # Combined score: strong weight on text + perceptual CIE Lab RT-row color when available + drop consistency
    if has_color_cue:
        has_strong_text = float(np.max(text_mat)) >= 0.55
        if has_strong_text:
            score_mat = 0.45 * text_mat + 0.40 * color_mat + 0.15 * stat_mat
        else:
            score_mat = 0.70 * color_mat + 0.30 * stat_mat
    else:
        score_mat = 0.65 * text_mat + 0.35 * stat_mat
    row_ind, col_ind = linear_sum_assignment(-score_mat)
    assigned = {int(r): int(c) for r, c in zip(row_ind.tolist(), col_ind.tolist())}

    results: list[ArmMatchInfo] = []
    for i, arm in enumerate(arms):
        j = assigned.get(i)
        if j is None:
            results.append(
                ArmMatchInfo(
                    arm_id=arm.arm_id,
                    arm_label=arm.label,
                    risk_row_idx=None,
                    risk_row_label=None,
                    match_confidence=0.0,
                    match_reason="more_arms_than_risk_rows",
                    needs_review=True,
                )
            )
            continue

        t_sim = float(text_mat[i, j])
        s_sim = float(stat_mat[i, j])
        c_sim = float(color_mat[i, j])
        c_de = float(color_de_mat[i, j])
        # Margin against second-best alternative row for this arm
        alt_scores = [float(score_mat[i, k]) for k in range(n_rows) if k != j]
        margin = float(score_mat[i, j] - max(alt_scores)) if alt_scores else 1.0
        alt_des = [float(color_de_mat[i, k]) for k in range(n_rows) if k != j]
        de_margin = (min(alt_des) - c_de) if alt_des else 999.0

        if t_sim >= 0.65:
            conf = float(np.clip(0.75 + 0.25 * t_sim, 0.0, 1.0))
            reason = f"text_match ({t_sim:.2f})"
            review = False
        elif has_color_cue and c_de <= 26.0 and de_margin >= 8.0:
            conf = float(np.clip(0.72 + 0.25 * c_sim, 0.0, 0.97))
            reason = f"color_match (dE={c_de:.1f}, margin={de_margin:.1f})"
            review = False
        elif n_arms == 1 and n_rows == 1:
            conf = 0.95
            reason = "single_arm"
            review = False
        elif margin >= 0.15 and s_sim >= 0.55:
            conf = float(np.clip(0.60 + 0.35 * margin, 0.0, 0.92))
            reason = f"risk_drop_consistency (margin={margin:.2f})"
            review = margin < 0.22
        else:
            conf = float(np.clip(0.35 + 0.40 * score_mat[i, j], 0.10, 0.65))
            reason = f"low_confidence_best_guess (text={t_sim:.2f}, stat={s_sim:.2f}, margin={margin:.2f})"
            review = True

        rlbl = risk_table.row_labels[j]
        display_lbl = rlbl if (re.fullmatch(r"Arm \d+", arm.label) and not re.fullmatch(r"Arm \d+", rlbl)) else arm.label
        results.append(
            ArmMatchInfo(
                arm_id=arm.arm_id,
                arm_label=display_lbl,
                risk_row_idx=j,
                risk_row_label=rlbl,
                match_confidence=conf,
                match_reason=reason,
                needs_review=review,
            )
        )
    return results


def _choose_shared_default_landmarks(
    start_time: float,
    shared_tau: float,
    risk_timepoints: Optional[list[float]] = None,
) -> list[float]:
    """Choose 3 clean, identical landmark timepoints shared across all arms when the user leaves landmarks blank."""
    span = float(shared_tau) - float(start_time)
    if span <= 1e-6:
        return [round(float(start_time), 2)]

    # Prefer actual interior risk-table timepoints (clean, publication-relevant ticks like 12, 24, 36!)
    if risk_timepoints:
        interior = sorted({float(t) for t in risk_timepoints if start_time + 1e-6 < float(t) <= shared_tau + 1e-6})
        if len(interior) >= 3:
            idxs = [
                int(round(len(interior) * 0.25)),
                int(round(len(interior) * 0.50)),
                int(round(len(interior) * 0.75)),
            ]
            chosen = sorted({interior[min(max(i, 0), len(interior) - 1)] for i in idxs})
            if chosen:
                return chosen
        elif interior:
            return interior

    # Otherwise snap 25% / 50% / 75% of the shared horizon to a clean human-friendly step size
    raw_step = span / 4.0
    mag = 10.0 ** np.floor(np.log10(max(raw_step, 1e-6)))
    nice_step = min((1.0, 2.0, 2.5, 5.0, 6.0, 10.0), key=lambda m: abs(m * mag - raw_step)) * mag
    if nice_step <= 0:
        return [round(start_time + span * f, 2) for f in (0.25, 0.5, 0.75)]
    cands: list[float] = []
    for f in (0.25, 0.5, 0.75):
        raw_t = start_time + span * f
        snapped = round(round((raw_t - start_time) / nice_step) * nice_step + start_time, 4)
        if start_time + 1e-6 < snapped <= shared_tau + 1e-6 and snapped not in cands:
            cands.append(float(snapped))
    return cands if cands else [round(start_time + span * f, 2) for f in (0.25, 0.5, 0.75)]


def _effective_curve_type(state: "DigitizationState") -> str:
    """Return 'cumhaz' when a rising curve has an explicit Nelson-Aalen Cumulative Hazard Y-axis."""
    if state.curve_type == "cuminc" and state.calibration is not None and getattr(state.calibration, "is_cumhaz", False):
        return "cumhaz"
    return state.curve_type


def compute_direct_curve_summary(
    arm: ExtractedArm,
    curve_type: Literal["survival", "cuminc", "cumhaz"] = "survival",
    y_scale: Literal["proportion", "percent"] = "proportion",
    start_time: float = 0.0,
    landmark_times: Optional[list[float]] = None,
    rmst_tau: Optional[float] = None,
) -> DirectCurveSummary:
    """Compute exact median, landmarks, and RMST directly from digitized (t, S) step coordinates."""
    t_norm, s_norm = _prepare_curve(arm.times, arm.values, curve_type=curve_type, y_scale=y_scale, start_time=start_time)
    median = _first_crossing(t_norm, s_norm, 0.5)
    t_max = float(t_norm[-1]) if len(t_norm) > 0 else start_time
    tau = max(start_time, float(rmst_tau) if rmst_tau is not None else t_max)

    in_tau = (t_norm >= start_time - 1e-12) & (t_norm <= tau)
    kt = t_norm[in_tau]
    ks = s_norm[in_tau]
    if len(kt) == 0:
        rmst = 0.0
    else:
        t_grid = np.concatenate((kt, [tau]))
        rmst = float(np.sum(np.maximum(np.diff(t_grid), 0.0) * ks))

    if landmark_times is None:
        span = max(t_max - start_time, 1e-6)
        landmark_times = [round(start_time + span * f, 2) for f in (0.25, 0.5, 0.75)]
    lms = {float(lt): _km_eval_at(t_norm, s_norm, float(lt)) for lt in landmark_times}
    return DirectCurveSummary(
        arm_id=arm.arm_id,
        arm_label=arm.label,
        median=median,
        rmst=rmst,
        rmst_tau=tau,
        landmarks=lms,
    )


def _render_pdf_page(
    pdf_path: Path,
    page_index: int = 0,
    dpi: int = 300,
    crop_box_frac: Optional[tuple[float, float, float, float]] = None,
) -> Image.Image:
    """Render one page of a PDF to an RGB PIL image using PyMuPDF (fitz)."""
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("PyMuPDF (`pip install pymupdf`) is required to load PDF figures.") from exc

    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_index]
        zoom = float(dpi) / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()

    if crop_box_frac is not None:
        fx1, fy1, fx2, fy2 = crop_box_frac
        w, h = img.size
        img = img.crop(
            (
                max(0, int(round(fx1 * w))),
                max(0, int(round(fy1 * h))),
                min(w, int(round(fx2 * w))),
                min(h, int(round(fy2 * h))),
            )
        )
    return img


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


def _compact_stage3_raw(out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Store compact float32 copies of the Stage 3 probability heads needed for fast pin-guided re-decoding."""
    keep: dict[str, np.ndarray] = {}
    for k in ("col_y_prob", "exist_prob", "drop_prob", "censor_hm_prob", "censor_dens"):
        if k in out and out[k] is not None:
            keep[k] = np.asarray(out[k], dtype=np.float32).copy()
    return keep


class KMDigitizePipeline:
    """End-to-end 100% offline Kaplan-Meier digitization and IPD reconstruction pipeline."""

    def __init__(
        self,
        stage1_detector: Optional[LayoutDetectorBackend] = None,
        stage3_extractor: Optional[CurveExtractorBackend] = None,
        ocr: Optional[OfflineOCR] = None,
        weights_dir: Optional[Path] = None,
    ) -> None:
        wdir = Path(weights_dir) if weights_dir is not None else Path("weights")
        self.stage1: LayoutDetectorBackend = (
            stage1_detector if stage1_detector is not None else Stage1OnnxDetector(wdir / "stage1_layout.onnx")
        )
        self.stage3: CurveExtractorBackend = (
            stage3_extractor if stage3_extractor is not None else Stage3OnnxExtractor(wdir / "stage3_curves.onnx")
        )
        self.ocr = ocr if ocr is not None else OfflineOCR(backend="auto")

    def digitize(
        self,
        source: Path | str | Image.Image,
        page_index: int = 0,
        crop_box_frac: Optional[tuple[float, float, float, float]] = None,
        use_vector_fastpath: bool = True,
        trace_strategy: Literal["pass1_seed", "swatch_first"] = "pass1_seed",
        compare_guyot: bool = False,
        run_ensemble: bool = False,
        ensemble_samples: int = 25,
        landmark_times: Optional[list[float]] = None,
        n_init_overrides: Optional[dict[int, int]] = None,
        curve_type_override: Optional[Literal["survival", "cuminc"]] = None,
        start_time_override: Optional[float] = None,
        use_censoring_ticks: bool = True,
    ) -> DigitizationState:
        """Digitize a single image or PDF page end-to-end into an editable ``DigitizationState``."""
        source_path: Optional[Path] = None
        if isinstance(source, (str, Path)):
            source_path = Path(source)
            if not source_path.exists():
                raise FileNotFoundError(f"Input file not found: {source_path}")
            if source_path.suffix.lower() == ".pdf":
                # Try exact Vector PDF fast-path first (only when uncropped whole page or exact vector)
                if use_vector_fastpath and crop_box_frac is None:
                    try:
                        v_ext = extract_km_from_pdf(source_path, page_index=page_index)
                        if v_ext.is_vector_km and v_ext.confidence >= 0.65 and v_ext.calibration is not None:
                            img = _render_pdf_page(source_path, page_index=page_index, dpi=200)
                            state = self._state_from_vector_pdf(source_path, img, v_ext)
                            state.use_censoring_ticks = bool(use_censoring_ticks)
                            if n_init_overrides:
                                state.n_init_overrides.update(n_init_overrides)
                            if curve_type_override is not None:
                                state.curve_type = curve_type_override
                            if start_time_override is not None:
                                state.start_time = float(start_time_override)
                            self.run_stage4(
                                state,
                                compare_guyot=compare_guyot,
                                run_ensemble=run_ensemble,
                                ensemble_samples=ensemble_samples,
                                landmark_times=landmark_times,
                            )
                            return state
                    except Exception:
                        pass
                img = _render_pdf_page(source_path, page_index=page_index, dpi=300, crop_box_frac=crop_box_frac)
            else:
                img = Image.open(source_path).convert("RGB")
                if crop_box_frac is not None:
                    fx1, fy1, fx2, fy2 = crop_box_frac
                    w, h = img.size
                    img = img.crop((int(fx1 * w), int(fy1 * h), int(fx2 * w), int(fy2 * h)))
        else:
            img = source.convert("RGB")

        # Stage 1: Deskew -> Layout & major tick-spine detection
        upright, deskew_ang = deskew_image(img)
        layout = self.stage1.detect(upright)
        state = DigitizationState(
            source_path=source_path,
            source_kind="raster_ml",
            image=upright,
            deskew_angle_deg=deskew_ang,
            layout=layout,
            use_censoring_ticks=bool(use_censoring_ticks),
            warnings=list(layout.warnings),
        )
        if n_init_overrides:
            state.n_init_overrides.update(n_init_overrides)

        # Stage 2: Axis spines + tick refinement + offline OCR + calibration + risk table
        self._run_stage2(state)
        if start_time_override is not None:
            state.start_time = float(start_time_override)

        # Stage 3: Curve & censoring tracing (Pass-1 discovery -> Pass-2 seed default) + matching
        self._run_stage3(state, curve_type_override=curve_type_override, trace_strategy=trace_strategy)

        # Stage 4: Constrained IPD (+ optional Guyot & PAVA ensemble) + summaries
        self.run_stage4(
            state,
            compare_guyot=compare_guyot,
            run_ensemble=run_ensemble,
            ensemble_samples=ensemble_samples,
            landmark_times=landmark_times,
        )
        return state

    def _state_from_vector_pdf(
        self, source_path: Path, img: Image.Image, ext: VectorKMExtraction
    ) -> DigitizationState:
        """Build a ``DigitizationState`` cleanly from an exact Vector PDF extraction (scaled to rendered img DPI)."""
        assert ext.calibration is not None
        raw_calib = ext.calibration
        # Scale all 72-DPI PDF point coordinates into rendered image pixel coordinates (e.g. 200 DPI = 2.778x)
        sx = (
            float(img.width) / float(ext.page_width)
            if (ext.page_width is not None and ext.page_width > 0)
            else (200.0 / 72.0)
        )
        sy = (
            float(img.height) / float(ext.page_height)
            if (ext.page_height is not None and ext.page_height > 0)
            else (200.0 / 72.0)
        )
        calib = AxisCalibration(
            x_slope=raw_calib.x_slope / sx,
            x_intercept=raw_calib.x_intercept,
            y_slope=raw_calib.y_slope / sy,
            y_intercept=raw_calib.y_intercept,
            x_residual_px=raw_calib.x_residual_px * sx,
            y_residual_px=raw_calib.y_residual_px * sy,
            y_scale=raw_calib.y_scale,
            x_inliers=raw_calib.x_inliers,
            y_inliers=raw_calib.y_inliers,
            x_inlier_mask=list(raw_calib.x_inlier_mask),
            y_inlier_mask=list(raw_calib.y_inlier_mask),
            warnings=list(raw_calib.warnings),
        )
        scaled_panel: Optional[BBox] = None
        if ext.plot_panel is not None:
            p = ext.plot_panel
            scaled_panel = BBox(
                x1=float(np.clip(p.x1 * sx, 0.0, img.width)),
                y1=float(np.clip(p.y1 * sy, 0.0, img.height)),
                x2=float(np.clip(p.x2 * sx, 0.0, img.width)),
                y2=float(np.clip(p.y2 * sy, 0.0, img.height)),
            )
        scaled_x_ticks = [
            TickObservation(
                px=float(t.px * sx),
                raw_text=t.raw_text,
                parsed_value=t.parsed_value,
                has_percent=t.has_percent,
            )
            for t in ext.x_ticks_obs
        ]
        scaled_y_ticks = [
            TickObservation(
                px=float(t.px * sy),
                raw_text=t.raw_text,
                parsed_value=t.parsed_value,
                has_percent=t.has_percent,
            )
            for t in ext.y_ticks_obs
        ]

        ct: Literal["survival", "cuminc"] = "cuminc" if ext.curve_type in ("cuminc", "cumulative_incidence") else "survival"
        y_mult = y_scale_divisor(calib.y_scale)
        arms: list[ExtractedArm] = []
        for idx, va in enumerate(ext.arms):
            arm_vals = va.survivals.astype(np.float64) * y_mult
            px_x, px_y = calib.data_to_px(va.times, arm_vals)
            steps_px = [(float(x), float(y)) for x, y in zip(px_x.tolist(), px_y.tolist())]
            censor_px: list[tuple[float, float]] = []
            if len(va.censoring_times) > 0 and len(va.times) > 0:
                c_idx = np.clip(np.searchsorted(va.times, va.censoring_times, side="right") - 1, 0, len(arm_vals) - 1)
                cx_arr, cy_arr = calib.data_to_px(va.censoring_times, arm_vals[c_idx])
                censor_px = [(float(cx), float(cy)) for cx, cy in zip(cx_arr.tolist(), cy_arr.tolist())]
            h_col = (va.color_hex or "#000000").lstrip("#")
            rgb = (
                (int(h_col[0:2], 16), int(h_col[2:4], 16), int(h_col[4:6], 16))
                if len(h_col) == 6
                else (30, 90, 180)
            )
            arms.append(
                ExtractedArm(
                    arm_id=idx,
                    label=f"Arm {idx + 1}",
                    steps_px=steps_px,
                    times=va.times.copy(),
                    values=arm_vals,
                    censor_times=va.censoring_times.copy(),
                    censor_scores=np.ones(len(va.censoring_times), dtype=np.float64),
                    censor_counts=[1] * len(va.censoring_times),
                    censor_px=censor_px,
                    color_rgb=rgb,
                    prompt_source="vector_pdf",
                )
            )

        rt_parsed: Optional[ParsedRiskTable] = None
        if ext.risk_table_times and ext.risk_table_rows:
            rt_parsed = ParsedRiskTable(
                timepoints=list(ext.risk_table_times),
                row_labels=[f"Arm {i + 1}" for i in range(len(ext.risk_table_rows))],
                n_risk_matrix=[[int(v) for v in row] for row in ext.risk_table_rows],
            )

        start_t = 0.0
        if arms and len(arms[0].times) > 0:
            min_t = min(float(a.times[0]) for a in arms if len(a.times) > 0)
            if min_t > 1e-3 and (rt_parsed is None or (rt_parsed.timepoints and rt_parsed.timepoints[0] >= min_t - 1e-3)):
                start_t = min_t

        layout_res = (
            Stage1LayoutResult(
                plot_panel=scaled_panel,
                x_tick_spines=[(t.px, scaled_panel.y2) for t in scaled_x_ticks],
                y_tick_spines=[(scaled_panel.x1, t.px) for t in scaled_y_ticks],
            )
            if scaled_panel is not None
            else None
        )

        state = DigitizationState(
            source_path=source_path,
            source_kind="vector_pdf",
            image=img,
            layout=layout_res,
            x_ticks_obs=scaled_x_ticks,
            y_ticks_obs=scaled_y_ticks,
            calibration=calib,
            curve_type=ct,
            start_time=start_t,
            risk_table=rt_parsed,
            extracted_arms=arms,
            vector_extraction=ext,
            warnings=list(ext.warnings),
        )
        state.arm_matches = match_arms_to_risk_table(arms, rt_parsed, curve_type=ct, y_scale=calib.y_scale, start_time=start_t)
        match_warns: list[str] = []
        for m in state.arm_matches:
            if m.needs_review:
                state.needs_review = True
                match_warns.append(f"Arm {m.arm_id} <-> Risk row match uncertain ({m.match_reason}) — please confirm.")
        state._match_warnings = match_warns
        state.warnings.extend(match_warns)
        return state

    def _run_stage2(self, state: DigitizationState) -> None:
        assert state.layout is not None
        img_rgb = np.asarray(state.image.convert("RGB"), dtype=np.uint8)
        panel = state.layout.plot_panel
        spine = detect_axis_spines(img_rgb, panel)
        # Geometric consistency check: if Stage 1's y_axis_region sits strictly left of panel.x1
        # (or x_axis_region strictly below panel.y2), test expanding panel toward the tick region
        # so a shifted/clipped plot_panel never hides the true black axis spine!
        s1_yr = state.layout.y_axis_region
        s1_xr = state.layout.x_axis_region
        exp_x1 = min(panel.x1, float(s1_yr.x2) - 4.0) if (s1_yr is not None and panel.x1 - s1_yr.x2 > 20.0) else panel.x1
        exp_y2 = max(panel.y2, float(s1_xr.y1) + 4.0) if (s1_xr is not None and s1_xr.y1 - panel.y2 > 20.0) else panel.y2
        if exp_x1 < panel.x1 - 1.0 or exp_y2 > panel.y2 + 1.0:
            exp_panel = BBox(x1=max(0.0, exp_x1), y1=panel.y1, x2=panel.x2, y2=min(float(state.image.height), exp_y2))
            cand_spine = detect_axis_spines(img_rgb, exp_panel)
            adopt_x = (exp_x1 < panel.x1 - 1.0) and (cand_spine.y_spine_conf >= spine.y_spine_conf + 0.12)
            adopt_y = (exp_y2 > panel.y2 + 1.0) and (cand_spine.x_spine_conf >= spine.x_spine_conf + 0.12)
            if adopt_x or adopt_y:
                new_x1 = cand_spine.y_spine_x if adopt_x else spine.y_spine_x
                new_y2 = cand_spine.x_spine_y if adopt_y else spine.x_spine_y
                panel = BBox(
                    x1=min(panel.x1, new_x1) if adopt_x else panel.x1,
                    y1=panel.y1,
                    x2=panel.x2,
                    y2=max(panel.y2, new_y2) if adopt_y else panel.y2,
                )
                spine = detect_axis_spines(img_rgb, panel)
                state.layout.plot_panel = panel
        state.spine = spine

        # If detect_axis_spines rescued an interior L-junction inside an oversized plot_panel, adopt it cleanly
        if spine.panel_box is not None and (
            abs(spine.panel_box.x1 - panel.x1) > 10.0 or abs(spine.panel_box.y2 - panel.y2) > 10.0
        ):
            panel = spine.panel_box
            state.layout.plot_panel = panel

        # Refine Stage 1 tick-spine detections to sub-pixel precision along panel-bounded axis spines,
        # falling back to 1D spine-morphology tick-notch detection when Stage 1 yielded < 2 ticks.
        raw_x = [p[0] for p in state.layout.x_tick_spines]
        raw_y = [p[1] for p in state.layout.y_tick_spines]
        ref_x = [r.refined_px for r in refine_tick_positions(img_rgb, spine, raw_x, axis="x", panel_box=panel)] if raw_x else []
        ref_y = [r.refined_px for r in refine_tick_positions(img_rgb, spine, raw_y, axis="y", panel_box=panel)] if raw_y else []
        if len(ref_x) < 2 and spine.x_spine_conf >= 0.18:
            morph_x = detect_spine_ticks(img_rgb, spine, axis="x", panel_box=panel)
            if len(morph_x) >= 2:
                ref_x = morph_x
        if len(ref_y) < 2 and spine.y_spine_conf >= 0.18:
            morph_y = detect_spine_ticks(img_rgb, spine, axis="y", panel_box=panel)
            if len(morph_y) >= 2:
                ref_y = morph_y

        # Read axis ticks: validate Stage 1 x_axis_region / y_axis_region against the true spine
        # (prevents stale/shifted regions on tightened panels from cropping empty margins!)
        w, h = state.image.size
        s1_x_reg = state.layout.x_axis_region
        if (
            s1_x_reg is not None
            and s1_x_reg.y1 <= spine.x_spine_y + 25.0
            and s1_x_reg.y2 >= spine.x_spine_y + 12.0
            and (s1_x_reg.y2 - spine.x_spine_y) <= max(140.0, 0.25 * h)
        ):
            x_box = s1_x_reg
        else:
            x_box = BBox(
                x1=max(0.0, panel.x1 - 30.0),
                y1=max(0.0, spine.x_spine_y - 5.0),
                x2=min(float(w), panel.x2 + 30.0),
                y2=min(float(h), spine.x_spine_y + max(55.0, 0.14 * h)),
            )

        s1_y_reg = state.layout.y_axis_region
        if (
            s1_y_reg is not None
            and s1_y_reg.x2 >= spine.y_spine_x - 25.0
            and s1_y_reg.x1 <= spine.y_spine_x - 14.0
            and (spine.y_spine_x - s1_y_reg.x1) <= max(160.0, 0.28 * w)
        ):
            y_box = s1_y_reg
        else:
            y_box = BBox(
                x1=max(0.0, spine.y_spine_x - max(85.0, 0.14 * w)),
                y1=max(0.0, panel.y1 - 25.0),
                x2=min(float(w), spine.y_spine_x + 8.0),
                y2=min(float(h), panel.y2 + 25.0),
            )

        has_read_cell = hasattr(self.ocr, "read_cell") and callable(getattr(self.ocr, "read_cell"))
        has_read_cells_batch = hasattr(self.ocr, "read_cells_batch") and callable(getattr(self.ocr, "read_cells_batch"))

        def _call_read_cells(
            cboxes: list[BBox],
            rotate_deg: float = 0.0,
            strip_edge_band: Optional[str] = None,
            max_width: int = 480,
        ) -> list[tuple[str, float]]:
            if not cboxes:
                return []
            if has_read_cells_batch:
                try:
                    return self.ocr.read_cells_batch(  # type: ignore[attr-defined]
                        state.image,
                        cboxes,
                        rotate_deg=rotate_deg,
                        strip_edge_band=strip_edge_band,
                        max_width=max_width,
                    )
                except TypeError:
                    return self.ocr.read_cells_batch(  # type: ignore[attr-defined]
                        state.image, cboxes, rotate_deg=rotate_deg, strip_edge_band=strip_edge_band
                    )
            out: list[tuple[str, float]] = []
            for cbox in cboxes:
                try:
                    out.append(
                        self.ocr.read_cell(  # type: ignore[attr-defined]
                            state.image,
                            cbox,
                            rotate_deg=rotate_deg,
                            strip_edge_band=strip_edge_band,
                            max_width=max_width,
                        )
                    )
                except TypeError:
                    try:
                        out.append(self.ocr.read_cell(state.image, cbox, rotate_deg=rotate_deg))  # type: ignore[attr-defined]
                    except TypeError:
                        out.append(self.ocr.read_cell(state.image, cbox))  # type: ignore[attr-defined]
            return out

        def _find_1d_runs(mask_1d: np.ndarray, bridge_gap: int = 0) -> list[tuple[int, int]]:
            runs: list[tuple[int, int]] = []
            in_r = False
            s_i = 0
            for idx_r, v in enumerate(mask_1d):
                if v and not in_r:
                    s_i = idx_r
                    in_r = True
                elif not v and in_r:
                    runs.append((s_i, idx_r - 1))
                    in_r = False
            if in_r:
                runs.append((s_i, len(mask_1d) - 1))
            if bridge_gap > 0 and len(runs) >= 2:
                merged: list[tuple[int, int]] = [runs[0]]
                for a, b in runs[1:]:
                    if a - merged[-1][1] - 1 <= bridge_gap:
                        merged[-1] = (merged[-1][0], b)
                    else:
                        merged.append((a, b))
                return merged
            return runs

        # Isolate the rightmost non-tick-mark Y-tick text column left of y_spine_x so vertical Y-axis
        # titles ('Cumulative Incidence (%)') sitting close to single-digit Y-ticks ('3,2,1,0') never
        # leak into Y-tick crops or merge all Y rows into one vertical band!
        y_tick_col_x1: Optional[float] = None
        _ysx2 = min(w, int(np.floor(spine.y_spine_x - 2.0)))
        _ysx1 = max(0, int(np.floor(spine.y_spine_x - max(90.0, 0.14 * w))))
        _ysy1 = max(0, int(np.floor(panel.y1 - 6.0)))
        _ysy2 = min(h, int(np.ceil(panel.y2 + 6.0)))
        if _ysx2 - _ysx1 >= 14 and _ysy2 - _ysy1 >= 24:
            _ysub = img_rgb[_ysy1:_ysy2, _ysx1:_ysx2].astype(np.float32)
            _ybg = np.median(_ysub.reshape(-1, 3), axis=0)
            _yink = np.linalg.norm(_ysub - _ybg[None, None, :], axis=2) > 28.0
            # Mask any tall anti-aliased vertical Y-axis spine column (>65% tall + 1px halo) so it never becomes _xruns[-1]!
            for _vc in np.where(_yink.mean(axis=0) > 0.65)[0].tolist():
                _yink[:, max(0, _vc - 1) : min(_yink.shape[1], _vc + 2)] = False
            _sub_w = _yink.shape[1]
            # Mask out pure outward horizontal tick-mark columns near right edge (any column within
            # rightmost 28 px whose ink consists solely of thin horizontal strokes <= 7 px tall)
            _col_text = _yink.any(axis=0).copy()
            for _ci in range(max(0, _sub_w - 28), _sub_w):
                if _col_text[_ci]:
                    _vruns = _find_1d_runs(_yink[:, _ci], bridge_gap=0)
                    if _vruns and max(b - a + 1 for a, b in _vruns) <= 7:
                        _col_text[_ci] = False
            _bgap = max(3, min(6, int(round(0.005 * w))))
            _xruns = _find_1d_runs(_col_text, bridge_gap=_bgap)
            # Also drop any trailing right-edge run whose vertical ink blobs are all thin tick dashes (<= 7 px)
            while _xruns:
                _ra, _rb = _xruns[-1]
                _rv = _find_1d_runs(_yink[:, _ra : _rb + 1].any(axis=1), bridge_gap=0)
                _rmax_h = max((b - a + 1 for a, b in _rv), default=0)
                if _rmax_h <= 7 and _rb >= _sub_w - 30:
                    _xruns.pop()
                else:
                    break
            if len(_xruns) >= 2:
                _a_last, _b_last = _xruns[-1]
                _prev_b = _xruns[-2][1]
                # Merge immediately adjacent digit fragment only if gap <= max(6, 0.007*w)
                _merge_gap = max(6, int(round(0.007 * w)))
                if (_a_last - _prev_b) <= _merge_gap and len(_xruns) >= 3:
                    _a_last = _xruns[-2][0]
                    _prev_b = _xruns[-3][1]
                if (_a_last - _prev_b) > _merge_gap:
                    _pad = max(8, int(round(0.012 * w)))
                    y_tick_col_x1 = float(_ysx1 + max(_prev_b + 2, _a_last - _pad))

        def _read_isolated_ticks(
            coords: list[float],
            axis: Literal["x", "y"],
            rotate_deg: float = 0.0,
        ) -> list[TickObservation]:
            if not has_read_cell or len(coords) < 2:
                return []
            ordered = sorted(coords)
            spacing = float(np.median(np.diff(ordered))) if len(ordered) >= 2 else 80.0
            half_w = max(14.0, min(0.42 * spacing, 90.0))
            cboxes: list[BBox] = []
            for pos in ordered:
                if axis == "x":
                    # Stay cleanly below x-spine; strip_edge_band="top" removes long outward tick marks automatically!
                    y_top = max(x_box.y1, spine.x_spine_y + 3.0)
                    y_bot = max(y_top + 16.0, min(float(h), x_box.y2 + 6.0))
                    if abs(rotate_deg) > 1e-3:
                        # 45-degree rotated matplotlib labels (ha='right') hang diagonally down-left from the tick
                        y_bot = min(y_bot, y_top + max(48.0, 0.72 * (x_box.y2 - x_box.y1 + 6.0)))
                        cboxes.append(
                            BBox(
                                x1=max(0.0, pos - min(0.55 * spacing, 95.0)),
                                y1=y_top,
                                x2=min(float(w), pos + min(0.28 * spacing, 38.0)),
                                y2=y_bot,
                            )
                        )
                    else:
                        # Limit height so x-axis title ('Time (Months)') below horizontal tick row isn't included
                        y_bot = min(y_bot, y_top + max(36.0, 0.60 * (x_box.y2 - x_box.y1 + 6.0)))
                        cboxes.append(BBox(x1=max(0.0, pos - half_w), y1=y_top, x2=min(float(w), pos + half_w), y2=y_bot))
                else:
                    x_right = min(y_box.x2, spine.y_spine_x - 3.0)
                    pad_left = 6.0 if y_box.width < 25.0 else 2.0
                    x_left = min(x_right - 16.0, max(0.0, y_box.x1 - pad_left))
                    x_left = max(x_left, spine.y_spine_x - max(78.0, 0.11 * w))
                    if y_tick_col_x1 is not None and x_right - y_tick_col_x1 >= 8.0:
                        x_left = max(x_left, y_tick_col_x1)
                    cboxes.append(BBox(x1=x_left, y1=max(0.0, pos - half_w), x2=x_right, y2=min(float(h), pos + half_w)))
            strip_mode = "top" if axis == "x" else "right"
            results = _call_read_cells(cboxes, rotate_deg=rotate_deg, strip_edge_band=strip_mode)
            out_obs: list[TickObservation] = []
            for pos, (txt, conf) in zip(ordered, results):
                val, has_pct = parse_tick_number(txt)
                if val is not None:
                    out_obs.append(
                        TickObservation(
                            px=float(pos),
                            raw_text=txt,
                            parsed_value=val,
                            has_percent=has_pct,
                            confidence=float(conf),
                        )
                    )
            return out_obs

        def _read_strip_by_ink_valleys(axis: Literal["x", "y"], rotate_deg: float = 0.0) -> list[OCRToken]:
            """Segment axis tick numbers by 1D ink-projection valleys and batch-recognize via read_cells_batch()."""
            if not has_read_cell:
                return []
            toks: list[OCRToken] = []
            if axis == "x":
                sx1 = max(0, int(np.floor(panel.x1 - 26.0)))
                sy1 = max(0, int(np.floor(spine.x_spine_y + 2.0)))
                sx2 = min(w, int(np.ceil(panel.x2 + 26.0)))
                sy2 = min(h, int(np.ceil(max(spine.x_spine_y + 28.0, min(x_box.y2 + 6.0, spine.x_spine_y + max(52.0, 0.095 * h))))))
                if sx2 - sx1 < 20 or sy2 - sy1 < 8:
                    return []
                sub = img_rgb[sy1:sy2, sx1:sx2].astype(np.float32)
                bg = np.median(sub.reshape(-1, 3), axis=0)
                ink = np.linalg.norm(sub - bg[None, None, :], axis=2) > 28.0
                # Mask any anti-aliased vertical Y-axis spine column (>65% tall) so it never fuses all Y-ticks into 1 band!
                ink[:, ink.mean(axis=0) > 0.65] = False
                if int(ink.sum()) < 8:
                    return []
                y_runs = _find_1d_runs(ink.sum(axis=1) > 0, bridge_gap=1)
                # Discard any band touching top edge (b0 <= 2 -> outward ticks/spine); pick first real text band
                text_band: Optional[tuple[int, int]] = None
                for b0, b1 in y_runs:
                    bh = b1 - b0 + 1
                    if b0 <= 2:
                        continue
                    if bh >= 5:
                        text_band = (b0, b1)
                        break
                if text_band is None:
                    for b0, b1 in y_runs:
                        if b1 - b0 + 1 >= 5:
                            text_band = (b0, b1)
                            break
                if text_band is None:
                    return []
                b0, b1 = text_band
                bh = b1 - b0 + 1
                gap = max(3, int(round(0.45 * bh)))
                x_blobs = _find_1d_runs(ink[b0 : b1 + 1, :].any(axis=0), bridge_gap=gap)
                blob_boxes = [
                    BBox(
                        x1=float(max(0, sx1 + c0 - 3)),
                        y1=float(max(0, sy1 + b0 - 2)),
                        x2=float(min(w, sx1 + c1 + 4)),
                        y2=float(min(h, sy1 + b1 + 3)),
                    )
                    for c0, c1 in x_blobs[:24]
                    if c1 - c0 >= 1
                ]
                for cbox, (txt, conf) in zip(blob_boxes, _call_read_cells(blob_boxes, rotate_deg=0.0)):
                    if txt:
                        toks.append(OCRToken(text=txt, box=cbox, confidence=float(conf)))
                return toks
            else:
                sx2 = min(w, int(np.floor(spine.y_spine_x - 2.0)))
                sx1 = max(0, int(np.floor(max(y_box.x1 - 4.0, spine.y_spine_x - max(72.0, 0.105 * w)))))
                if y_tick_col_x1 is not None and sx2 - int(np.floor(y_tick_col_x1)) >= 8:
                    sx1 = max(sx1, int(np.floor(y_tick_col_x1)))
                sy1 = max(0, int(np.floor(panel.y1 - 20.0)))
                sy2 = min(h, int(np.ceil(panel.y2 + 20.0)))
                if sx2 - sx1 < 8 or sy2 - sy1 < 20:
                    return []
                sub = img_rgb[sy1:sy2, sx1:sx2].astype(np.float32)
                bg = np.median(sub.reshape(-1, 3), axis=0)
                ink = np.linalg.norm(sub - bg[None, None, :], axis=2) > 28.0
                # Mask any anti-aliased vertical Y-axis spine column (>65% tall, plus 1-px halo) so it never fuses Y-ticks!
                vline_cols = np.where(ink.mean(axis=0) > 0.65)[0]
                for vc in vline_cols.tolist():
                    ink[:, max(0, vc - 1) : min(ink.shape[1], vc + 2)] = False
                if int(ink.sum()) < 8:
                    return []
                is_vert = abs(rotate_deg) > 1e-3
                # Vertical Stata ticks ('0.25', '.75') have intra-character vertical gaps of 3-8px!
                v_bridge_y = max(4, int(round(0.012 * h))) if is_vert else 1
                y_bands = _find_1d_runs(ink.sum(axis=1) >= 2, bridge_gap=v_bridge_y)
                max_lbl_h = max(72, int(round(0.18 * h))) if is_vert else max(38, int(round(0.09 * h)))
                blob_boxes = []
                for r0, r1 in y_bands[:24]:
                    bh = r1 - r0 + 1
                    if bh < 5 or bh > max_lbl_h:
                        continue
                    x_clusters = _find_1d_runs(ink[r0 : r1 + 1, :].any(axis=0), bridge_gap=max(4, int(round(0.35 * min(bh, 20)))) if is_vert else max(6, int(round(0.6 * min(bh, 30)))))
                    if not x_clusters:
                        continue
                    # Drop any tiny outward tick-mark cluster at the right edge (height <= 7 px) so we don't OCR '-' instead of the digit!
                    if len(x_clusters) >= 2:
                        non_tick_clusters = []
                        for _c0, _c1 in x_clusters:
                            _ys_cl = np.where(ink[r0 : r1 + 1, _c0 : _c1 + 1].any(axis=1))[0]
                            _cl_h = int(_ys_cl.max() - _ys_cl.min() + 1) if len(_ys_cl) else 0
                            if not (_c1 >= sub.shape[1] - 12 and _cl_h <= min(7, max(2, int(0.45 * bh)))):
                                non_tick_clusters.append((_c0, _c1))
                        if non_tick_clusters:
                            x_clusters = non_tick_clusters
                    c0, c1 = x_clusters[-1]
                    blob_boxes.append(
                        BBox(
                            x1=float(max(0, sx1 + c0 - 3)),
                            y1=float(max(0, sy1 + r0 - 2)),
                            x2=float(min(w, sx1 + c1 + 4)),
                            y2=float(min(h, sy1 + r1 + 3)),
                        )
                    )
                for cbox, (txt, conf) in zip(
                    blob_boxes,
                    _call_read_cells(blob_boxes, rotate_deg=rotate_deg, strip_edge_band=None if is_vert else "right"),
                ):
                    if txt:
                        toks.append(OCRToken(text=txt, box=cbox, confidence=float(conf)))
                return toks

        def _score_tick_obs(obs: list[TickObservation], axis: Literal["x", "y"]) -> tuple[int, int, float, float, float]:
            """Rank candidate tick-observation sets by monotonic RANSAC inliers, ASCII cleanliness, residual, confidence, and span."""
            if len(obs) < 2:
                return (len(obs), 0, -999.0, 0.0, 0.0)
            dummy_x = [
                TickObservation(px=10.0, raw_text="0", parsed_value=0.0),
                TickObservation(px=110.0, raw_text="100", parsed_value=100.0),
            ]
            dummy_y = [
                TickObservation(px=10.0, raw_text="100", parsed_value=100.0),
                TickObservation(px=110.0, raw_text="0", parsed_value=0.0),
            ]
            cal_test = calibrate_axes(obs, dummy_y) if axis == "x" else calibrate_axes(dummy_x, obs)
            inliers = cal_test.x_inliers if axis == "x" else cal_test.y_inliers
            resid = cal_test.x_residual_px if axis == "x" else cal_test.y_residual_px
            mask = cal_test.x_inlier_mask if axis == "x" else cal_test.y_inlier_mask
            warn_key = "X-axis RANSAC fallback" if axis == "x" else "Y-axis RANSAC fallback"
            bad_slope = any(warn_key in w for w in cal_test.warnings)
            eff_inliers = 0 if bad_slope else inliers
            in_obs = [o for o, ok in zip(obs, mask) if ok] if len(mask) == len(obs) else list(obs)
            ascii_in = sum(1 for o in in_obs if o.raw_text.strip().isascii()) if eff_inliers > 0 else 0
            mean_conf = float(np.mean([o.confidence for o in in_obs])) if in_obs else 0.0
            in_px = [o.px for o in in_obs]
            span = (max(in_px) - min(in_px)) if len(in_px) >= 2 else 0.0
            return (eff_inliers, ascii_in, -round(float(resid), 2), round(mean_conf, 2), float(span))

        x_iso = _read_isolated_ticks(ref_x, "x", rotate_deg=0.0)
        y_iso = _read_isolated_ticks(ref_y, "y", rotate_deg=0.0)

        # Short-circuit cleanly once we already have >= 4 clean RANSAC inliers (< 1.5 px);
        # otherwise try fast upright fallbacks (read_crop, ink valleys) BEFORE slow +-45 deg CRNN!
        x_target = min(4, max(3, len(ref_x)))
        best_x = x_iso
        best_x_score = _score_tick_obs(x_iso, "x")
        if best_x_score[0] < x_target or best_x_score[2] < -1.5:
            x_valley_toks = _read_strip_by_ink_valleys("x")
            if x_valley_toks:
                for cand in (
                    [_pair_ticks_with_ocr(ref_x, x_valley_toks, axis="x")]
                    + ([_pair_ticks_with_ocr([], x_valley_toks, axis="x")] if ref_x else [])
                ):
                    sc = _score_tick_obs(cand, "x")
                    if sc > best_x_score:
                        best_x, best_x_score = cand, sc
        if best_x_score[0] < x_target or best_x_score[2] < -1.5:
            x_tokens = self.ocr.read_crop(state.image, x_box)
            for cand in (
                [_pair_ticks_with_ocr(ref_x, x_tokens, axis="x")]
                + ([_pair_ticks_with_ocr([], x_tokens, axis="x")] if ref_x else [])
            ):
                sc = _score_tick_obs(cand, "x")
                if sc > best_x_score:
                    best_x, best_x_score = cand, sc
        if (best_x_score[0] < 3 or best_x_score[2] < -2.0) and has_read_cell and len(ref_x) >= 2:
            for deg in (-45.0, 45.0):
                cand = _read_isolated_ticks(ref_x, "x", rotate_deg=deg)
                sc = _score_tick_obs(cand, "x")
                if sc > best_x_score:
                    best_x, best_x_score = cand, sc
        state.x_ticks_obs = best_x

        y_target = min(4, max(3, len(ref_y)))
        best_y = y_iso
        best_y_score = _score_tick_obs(y_iso, "y")
        # Fast R-default vertical Y-tick check (-90 deg, ~0.14s batched CRNN!) BEFORE slow DBNet read_crop!
        if (
            has_read_cell
            and len(ref_y) >= 2
            and (
                best_y_score[0] < y_target
                or best_y_score[1] < best_y_score[0]
                or best_y_score[2] < -1.5
                or best_y_score[3] < 0.78
            )
        ):
            y_rot90 = _read_isolated_ticks(ref_y, "y", rotate_deg=-90.0)
            sc90 = _score_tick_obs(y_rot90, "y")
            if sc90 > best_y_score:
                best_y, best_y_score = y_rot90, sc90
        if best_y_score[0] < y_target or best_y_score[2] < -1.5:
            for rot_v in (0.0, -90.0):
                if rot_v != 0.0 and best_y_score[0] >= y_target and best_y_score[2] >= -1.5:
                    break
                y_valley_toks = _read_strip_by_ink_valleys("y", rotate_deg=rot_v)
                if y_valley_toks:
                    for cand in (
                        [_pair_ticks_with_ocr(ref_y, y_valley_toks, axis="y")]
                        + ([_pair_ticks_with_ocr([], y_valley_toks, axis="y")] if ref_y else [])
                    ):
                        sc = _score_tick_obs(cand, "y")
                        if sc > best_y_score:
                            best_y, best_y_score = cand, sc
        if best_y_score[0] < y_target or best_y_score[2] < -1.5:
            y_tokens = self.ocr.read_crop(state.image, y_box)
            for cand in (
                [_pair_ticks_with_ocr(ref_y, y_tokens, axis="y")]
                + ([_pair_ticks_with_ocr([], y_tokens, axis="y")] if ref_y else [])
            ):
                sc = _score_tick_obs(cand, "y")
                if sc > best_y_score:
                    best_y, best_y_score = cand, sc
        state.y_ticks_obs = best_y

        def _apply_y_title_scale_checks(cal_obj: AxisCalibration) -> None:
            """Check Y-axis title text for 'per 1,000', ultra-low '(%)', and 'Cumulative Hazard'."""
            if any(o.has_percent for o in state.y_ticks_obs):
                return
            y_in_vals = [
                float(o.parsed_value)
                for o, ok in zip(state.y_ticks_obs, cal_obj.y_inlier_mask)
                if ok and o.parsed_value is not None
            ]
            max_y_in = max(y_in_vals) if y_in_vals else 1.0
            # Fast check needed when percent (possible per_1000 or CumHaz > 1.0) OR proportion (possible ultra-low % or CumHaz)
            try:
                title_texts: list[str] = []
                if has_read_cell:
                    vert_boxes: list[BBox] = []
                    horiz_boxes: list[BBox] = []
                    lx2 = max(16, min(w, int(np.floor(spine.y_spine_x - 4.0))))
                    ly1 = max(0, int(np.floor(panel.y1 - 24.0)))
                    ly2 = min(h, int(np.ceil(panel.y2 + 24.0)))
                    if lx2 >= 16 and ly2 - ly1 >= 30:
                        lsub = img_rgb[ly1:ly2, 0:lx2].astype(np.float32)
                        lbg = np.median(lsub.reshape(-1, 3), axis=0)
                        link = np.linalg.norm(lsub - lbg[None, None, :], axis=2) > 28.0
                        # Mask tall vertical frame/spine borders (>75% tall) so outer poster frames don't swallow Y-titles
                        for _lvc in np.where(link.mean(axis=0) > 0.75)[0].tolist():
                            link[:, max(0, _lvc - 1) : min(link.shape[1], _lvc + 2)] = False
                        x_cols = _find_1d_runs(link.sum(axis=0) > 0, bridge_gap=5)
                        cand_cols = [
                            (a, b)
                            for a, b in x_cols
                            if (b - a + 1) >= 7 and (len(x_cols) == 1 or b < lx2 - 12)
                        ]
                        for a, b in cand_cols[:3]:
                            ys_c = np.where(link[:, a : b + 1].any(axis=1))[0]
                            if len(ys_c) < 8:
                                continue
                            r0, r1 = int(ys_c.min()), int(ys_c.max())
                            bh, bw = r1 - r0 + 1, b - a + 1
                            if bh > 2.2 * bw and bh >= 55:
                                vert_boxes.append(
                                    BBox(
                                        x1=float(max(0, a - 3)),
                                        y1=float(max(0, ly1 + r0 - 4)),
                                        x2=float(min(w, b + 4)),
                                        y2=float(min(h, ly1 + r1 + 5)),
                                    )
                                )
                            elif bw >= 35:
                                for hr0, hr1 in _find_1d_runs(link[r0 : r1 + 1, a : b + 1].any(axis=1), bridge_gap=2)[:4]:
                                    if hr1 - hr0 + 1 >= 7:
                                        horiz_boxes.append(
                                            BBox(
                                                x1=float(max(0, a - 3)),
                                                y1=float(max(0, ly1 + r0 + hr0 - 3)),
                                                x2=float(min(w, b + 4)),
                                                y2=float(min(h, ly1 + r0 + hr1 + 4)),
                                            )
                                        )
                    if panel.y1 >= 18.0:
                        tx2 = min(w, int(np.ceil(panel.x1 + 0.60 * panel.width)))
                        ty2 = min(h, int(np.ceil(panel.y1 + 10.0)))
                        if tx2 >= 30 and ty2 >= 14:
                            tsub = img_rgb[0:ty2, 0:tx2].astype(np.float32)
                            tbg = np.median(tsub.reshape(-1, 3), axis=0)
                            tink = np.linalg.norm(tsub - tbg[None, None, :], axis=2) > 28.0
                            for hr0, hr1 in _find_1d_runs(tink.sum(axis=1) > 0, bridge_gap=2)[:3]:
                                if hr1 - hr0 + 1 >= 7:
                                    xs_h = np.where(tink[hr0 : hr1 + 1, :].any(axis=0))[0]
                                    if len(xs_h) >= 12:
                                        horiz_boxes.append(
                                            BBox(
                                                x1=float(max(0, int(xs_h.min()) - 4)),
                                                y1=float(max(0, hr0 - 3)),
                                                x2=float(min(w, int(xs_h.max()) + 5)),
                                                y2=float(min(h, hr1 + 4)),
                                            )
                                        )
                    if vert_boxes:
                        for txt, _c in _call_read_cells(vert_boxes, rotate_deg=-90.0, max_width=960):
                            if txt:
                                title_texts.append(txt)
                    joined_v0 = " ".join(title_texts)
                    if (
                        lx2 >= 24
                        and ly2 - ly1 >= 55
                        and detect_y_scale_from_title(joined_v0) is None
                        and not detect_cumhaz_from_title(joined_v0)
                        and not (max_y_in <= 0.25 and detect_percent_from_title(joined_v0))
                    ):
                        # Fallback left-half vertical strip when noisy/low-res ticks merged with the Y-axis title
                        fb_vbox = BBox(x1=0.0, y1=float(ly1), x2=float(max(18, int(round(0.55 * lx2)))), y2=float(ly2))
                        for txt, _c in _call_read_cells([fb_vbox], rotate_deg=-90.0, max_width=960):
                            if txt:
                                title_texts.append(txt)
                    joined_v = " ".join(title_texts)
                    if (
                        horiz_boxes
                        and detect_y_scale_from_title(joined_v) is None
                        and not detect_cumhaz_from_title(joined_v)
                        and not (max_y_in <= 0.25 and detect_percent_from_title(joined_v))
                    ):
                        for txt, _c in _call_read_cells(horiz_boxes, rotate_deg=0.0, max_width=960):
                            if txt:
                                title_texts.append(txt)
                else:
                    t_left_box = BBox(
                        x1=0.0,
                        y1=max(0.0, panel.y1 - 35.0),
                        x2=max(24.0, min(float(w), spine.y_spine_x - 2.0)),
                        y2=min(float(h), panel.y2 + 25.0),
                    )
                    for tok in self.ocr.read_crop(state.image, t_left_box):
                        title_texts.append(tok.text)
                    if panel.y1 >= 18.0:
                        t_top_box = BBox(
                            x1=0.0,
                            y1=0.0,
                            x2=min(float(w), panel.x1 + 0.55 * panel.width),
                            y2=min(float(h), panel.y1 + 14.0),
                        )
                        for tok in self.ocr.read_crop(state.image, t_top_box):
                            title_texts.append(tok.text)
                joined = " ".join(title_texts)
                if detect_cumhaz_from_title(joined):
                    cal_obj.is_cumhaz = True
                    if cal_obj.y_scale == "percent" and max_y_in <= 5.0:
                        cal_obj.y_scale = "proportion"
                elif cal_obj.y_scale == "percent":
                    per_n_scale = detect_y_scale_from_title(joined)
                    if per_n_scale is not None:
                        cal_obj.y_scale = per_n_scale
                elif cal_obj.y_scale == "proportion" and 0.0 < max_y_in <= 0.25 and detect_percent_from_title(joined):
                    cal_obj.y_scale = "percent"
                    state.warnings.append(
                        f"Ultra-low percentage Y-axis detected from Y-title ('{joined[:48].strip()}') — using y_scale='percent'."
                    )
            except Exception:
                pass

        if len(state.x_ticks_obs) >= 2 and len(state.y_ticks_obs) >= 2:
            state.calibration = calibrate_axes(state.x_ticks_obs, state.y_ticks_obs)
            state.warnings.extend(state.calibration.warnings)
            _apply_y_title_scale_checks(state.calibration)
            # Filter rejected non-monotonic / outlier OCR misreads (e.g. '3, 2, 15, 18, 2' -> '3, 15, 18')
            # so displayed calibration dots & editable tick tables stay strictly monotonic!
            x_fb = any("X-axis RANSAC fallback" in w for w in state.calibration.warnings)
            if (
                not x_fb
                and len(state.calibration.x_inlier_mask) == len(state.x_ticks_obs)
                and sum(state.calibration.x_inlier_mask) >= 2
            ):
                dropped_x = [o for o, ok in zip(state.x_ticks_obs, state.calibration.x_inlier_mask) if not ok]
                if dropped_x:
                    state.x_ticks_obs = [o for o, ok in zip(state.x_ticks_obs, state.calibration.x_inlier_mask) if ok]
                    state.warnings.append(
                        f"Filtered {len(dropped_x)} non-monotonic / outlier x-tick OCR reading(s): "
                        + ", ".join(repr(o.raw_text) for o in dropped_x)
                    )
            y_fb = any("Y-axis RANSAC fallback" in w for w in state.calibration.warnings)
            if (
                not y_fb
                and len(state.calibration.y_inlier_mask) == len(state.y_ticks_obs)
                and sum(state.calibration.y_inlier_mask) >= 2
            ):
                dropped_y = [o for o, ok in zip(state.y_ticks_obs, state.calibration.y_inlier_mask) if not ok]
                if dropped_y:
                    state.y_ticks_obs = [o for o, ok in zip(state.y_ticks_obs, state.calibration.y_inlier_mask) if ok]
                    state.warnings.append(
                        f"Filtered {len(dropped_y)} non-monotonic / outlier y-tick OCR reading(s): "
                        + ", ".join(repr(o.raw_text) for o in dropped_y)
                    )
            if (
                state.calibration.x_residual_px > 1.5
                or state.calibration.y_residual_px > 1.5
                or any("Low x-axis RANSAC inlier" in w or "Low y-axis RANSAC inlier" in w for w in state.calibration.warnings)
            ):
                state.needs_review = True
        else:
            # Partial fallback: preserve whichever axis DID pair >= 2 ticks instead of discarding both!
            state.needs_review = True
            state.warnings.append(
                f"Insufficient axis ticks paired (x={len(state.x_ticks_obs)}, y={len(state.y_ticks_obs)}) — "
                "using fallback pixel calibration; manual axis review required."
            )
            x_sl = 1.0 / max(panel.width, 1.0)
            x_ic = -x_sl * panel.x1
            x_res = 99.0
            x_in = 0
            x_mask_fb: list[bool] = []
            y_sl = -1.0 / max(panel.height, 1.0)
            y_ic = 1.0 - y_sl * panel.y1
            y_res = 99.0
            y_in = 0
            y_mask_fb: list[bool] = []
            y_scale_fb = "proportion"
            fb_warns = ["Fallback uncalibrated axes"]
            if len(state.x_ticks_obs) >= 2:
                dummy_y = [
                    TickObservation(px=float(panel.y1), raw_text="1", parsed_value=1.0),
                    TickObservation(px=float(panel.y2), raw_text="0", parsed_value=0.0),
                ]
                cal_x = calibrate_axes(state.x_ticks_obs, dummy_y)
                if not any("X-axis RANSAC fallback" in w for w in cal_x.warnings) and cal_x.x_slope > 0:
                    x_sl, x_ic, x_res, x_in, x_mask_fb = (
                        cal_x.x_slope,
                        cal_x.x_intercept,
                        cal_x.x_residual_px,
                        cal_x.x_inliers,
                        cal_x.x_inlier_mask,
                    )
            if len(state.y_ticks_obs) >= 2:
                dummy_x = [
                    TickObservation(px=float(panel.x1), raw_text="0", parsed_value=0.0),
                    TickObservation(px=float(panel.x2), raw_text="1", parsed_value=1.0),
                ]
                cal_y = calibrate_axes(dummy_x, state.y_ticks_obs)
                if not any("Y-axis RANSAC fallback" in w for w in cal_y.warnings) and cal_y.y_slope < 0:
                    y_sl, y_ic, y_res, y_in, y_mask_fb, y_scale_fb = (
                        cal_y.y_slope,
                        cal_y.y_intercept,
                        cal_y.y_residual_px,
                        cal_y.y_inliers,
                        cal_y.y_inlier_mask,
                        cal_y.y_scale,
                    )
            state.calibration = AxisCalibration(
                x_slope=x_sl,
                x_intercept=x_ic,
                y_slope=y_sl,
                y_intercept=y_ic,
                x_residual_px=x_res,
                y_residual_px=y_res,
                y_scale=y_scale_fb,
                x_inliers=x_in,
                y_inliers=y_in,
                warnings=fb_warns,
                x_inlier_mask=x_mask_fb,
                y_inlier_mask=y_mask_fb,
            )
            if y_in >= 2:
                _apply_y_title_scale_checks(state.calibration)

        # Auto-detect non-zero start time (landmark or age axis) using BOTH axis origin (spine.y_spine_x)
        # and leftmost tick spine, so missing OCR/detection on the corner '0' tick never shifts start_time to tick #2!
        if state.calibration is not None and state.calibration.x_residual_px < 10.0 and ref_x:
            sorted_rx = sorted(ref_x)
            left_px = min(float(spine.y_spine_x), float(sorted_rx[0]))
            t_arr, _ = state.calibration.px_to_data(
                np.asarray([left_px] + sorted_rx, dtype=np.float64), np.zeros(len(sorted_rx) + 1)
            )
            origin_t = float(t_arr[0])
            step_t = float(np.median(np.diff(t_arr[1:]))) if len(t_arr) >= 3 else 1.0
            if origin_t > max(0.5, 0.25 * max(step_t, 1e-6)):
                state.start_time = (
                    float(round(origin_t)) if abs(origin_t - round(origin_t)) < 0.08 * abs(origin_t) else round(origin_t, 3)
                )
        elif state.x_ticks_obs and not ref_x:
            min_xt = min(float(o.parsed_value) for o in state.x_ticks_obs if o.parsed_value is not None)
            if min_xt > 1e-3:
                state.start_time = min_xt

        # Build clean, deduplicated, gap-filled X-tick grid for risk-table column alignment
        rt_tick_xs: list[float] = []
        rt_tick_vs: list[float] = []
        if state.x_ticks_obs:
            # Prefer OCR-paired x_ticks_obs whenever Stage 1 ref_x missed ticks (e.g., nested inset panels)
            use_ref_x = (
                bool(ref_x)
                and state.calibration is not None
                and state.calibration.x_residual_px < 10.0
                and len(ref_x) >= len(state.x_ticks_obs)
            )
            if use_ref_x:
                raw_xs = sorted(float(v) for v in ref_x)
                # Deduplicate double-detected X-tick spines before computing median spacing!
                diffs_pos = [b - a for a, b in zip(raw_xs, raw_xs[1:]) if (b - a) > 6.0]
                rough_dx = float(np.median(diffs_pos)) if diffs_pos else 40.0
                dedup_tol = max(6.0, 0.28 * rough_dx)
                tick_xs: list[float] = []
                for xv in raw_xs:
                    if not tick_xs or (xv - tick_xs[-1]) > dedup_tol:
                        tick_xs.append(xv)
                    else:
                        tick_xs[-1] = 0.5 * (tick_xs[-1] + xv)
                if len(tick_xs) >= 2:
                    med_dx = float(np.median(np.diff(tick_xs)))
                    if tick_xs[0] - spine.y_spine_x > 0.65 * med_dx:
                        tick_xs = [float(spine.y_spine_x)] + tick_xs
                t_vals_arr, _ = state.calibration.px_to_data(np.asarray(tick_xs, dtype=np.float64), np.zeros(len(tick_xs)))
                raw_vs = [
                    float(round(tv)) if abs(tv - round(tv)) < 0.08 * max(1.0, abs(tv)) else round(float(tv), 3)
                    for tv in t_vals_arr.tolist()
                ]
                raw_pairs = list(zip(tick_xs, raw_vs))
            else:
                raw_pairs = [
                    (float(o.px), float(o.parsed_value))
                    for o in state.x_ticks_obs
                    if o.parsed_value is not None
                ]

            # Unified X-tick grid regularization (applies identically to spine ticks AND OCR ticks):
            # 1. Sort left-to-right, drop pre-origin outliers, and deduplicate identical snapped times
            #    (keeping the tick closest to the calibrated coordinate when duplicates exist).
            raw_pairs.sort(key=lambda p: p[0])
            dt_cands = [b[1] - a[1] for a, b in zip(raw_pairs, raw_pairs[1:]) if (b[1] - a[1]) > 1e-6]
            min_step_t = float(np.min(dt_cands)) if dt_cands else 1.0
            clean_pairs: list[tuple[float, float]] = []
            for px_v, tv in raw_pairs:
                if tv < state.start_time - 0.35 * max(min_step_t, 1.0):
                    continue
                if clean_pairs and abs(tv - clean_pairs[-1][1]) <= 1e-4:
                    if state.calibration is not None and state.calibration.x_residual_px < 5.0:
                        exp_px = float(state.calibration.data_to_px(np.array([tv]), np.array([0.0]))[0][0])
                        if abs(px_v - exp_px) < abs(clean_pairs[-1][0] - exp_px):
                            clean_pairs[-1] = (px_v, tv)
                    continue
                clean_pairs.append((px_v, tv))
            # 2. Prepend missing t=start_time when grid starts cleanly at start_time + dt (e.g. [2, 4, 6, ...])
            if (
                len(clean_pairs) >= 3
                and state.calibration is not None
                and state.calibration.x_residual_px < 5.0
                and clean_pairs[0][1] > state.start_time + 1e-3
            ):
                pos_diffs0 = [
                    clean_pairs[i + 1][1] - clean_pairs[i][1]
                    for i in range(len(clean_pairs) - 1)
                    if (clean_pairs[i + 1][1] - clean_pairs[i][1]) > 1e-6
                ]
                if pos_diffs0:
                    med_dt0 = float(np.median(pos_diffs0))
                    if med_dt0 > 1e-6 and abs((clean_pairs[0][1] - state.start_time) - med_dt0) <= 0.08 * med_dt0:
                        px0_arr, _ = state.calibration.data_to_px(np.array([float(state.start_time)]), np.array([0.0]))
                        px0_val = float(px0_arr[0])
                        if 0.0 <= px0_val < clean_pairs[0][0] - 5.0:
                            clean_pairs = [(px0_val, float(state.start_time))] + clean_pairs
            # 3. Fill missing interior ticks on a uniform step grid (e.g. [0, 3, 6, 9, 15] -> insert 12; [0, 4, 12, 16] -> insert 8!)
            if len(clean_pairs) >= 3 and state.calibration is not None and state.calibration.x_residual_px < 5.0:
                step_diffs = [clean_pairs[i + 1][1] - clean_pairs[i][1] for i in range(len(clean_pairs) - 1)]
                pos_steps = [d for d in step_diffs if d > 1e-6]
                base_dt = float(np.min(pos_steps)) if pos_steps else 0.0
                if base_dt > 1e-6:
                    filled_pairs: list[tuple[float, float]] = [clean_pairs[0]]
                    for px_next, tv_next in clean_pairs[1:]:
                        gap_t = tv_next - filled_pairs[-1][1]
                        mult = int(round(gap_t / base_dt))
                        if mult in (2, 3) and abs(gap_t - mult * base_dt) <= 0.06 * base_dt:
                            for k_m in range(1, mult):
                                t_mid = filled_pairs[-1][1] + k_m * base_dt
                                t_mid = float(round(t_mid)) if abs(t_mid - round(t_mid)) < 1e-4 else round(t_mid, 3)
                                px_mid_arr, _ = state.calibration.data_to_px(np.array([t_mid]), np.array([0.0]))
                                filled_pairs.append((float(px_mid_arr[0]), t_mid))
                        filled_pairs.append((px_next, tv_next))
                    clean_pairs = filled_pairs
            rt_tick_xs = [p[0] for p in clean_pairs]
            rt_tick_vs = [p[1] for p in clean_pairs]

        # Parse structured risk table if detected by Stage 1, OR run conservative bottom-band discovery
        # when Stage 1 missed risk_table_box on an otherwise cleanly calibrated figure.
        rt_box = state.layout.risk_table_box
        is_fallback_rt_box = False
        if (
            rt_box is None
            and len(rt_tick_xs) >= 3
            and state.calibration is not None
            and state.calibration.x_residual_px < 5.0
            and (float(h) - x_box.y2) >= max(36.0, 0.05 * float(h))
        ):
            # Restrict bottom-band probe strictly below the X-axis title/ticks up to any lower panel
            next_p_y1 = min(
                (
                    d.box.y1 - 4.0
                    for d in state.layout.all_detections
                    if d.cls_name == "plot_panel" and d.box.y1 > x_box.y2 + 12.0
                ),
                default=float(h),
            )
            if next_p_y1 - x_box.y2 >= 32.0:
                rt_box = BBox(
                    x1=0.0,
                    y1=float(min(float(h) - 24.0, x_box.y2 + 2.0)),
                    x2=float(w),
                    y2=float(next_p_y1),
                )
                is_fallback_rt_box = True

        if rt_box is not None and len(rt_tick_xs) == len(rt_tick_vs) and rt_tick_vs:
            # Guard against Stage 1 clipping the bottom of tall wrapped multi-line risk tables (e.g. 06_wrapped_rt):
            # extend search downward up to the next plot_panel (if any) or image bottom.
            next_panel_y1 = min(
                (
                    d.box.y1 - 4.0
                    for d in state.layout.all_detections
                    if d.cls_name == "plot_panel" and d.box.y1 > rt_box.y1 + 20.0
                ),
                default=float(state.image.height),
            )
            eff_rt_box = BBox(
                x1=float(max(0.0, rt_box.x1 - (14.0 if rt_box.x1 < 35.0 else 4.0))),
                y1=float(max(0.0, rt_box.y1 - 4.0)),
                x2=float(min(float(state.image.width), rt_box.x2 + 6.0)),
                y2=float(max(rt_box.y2, min(float(state.image.height), next_panel_y1))),
            )
            parsed_rt: Optional[ParsedRiskTable] = None
            eff_txs = list(rt_tick_xs)
            eff_tvs = list(rt_tick_vs)
            rt_panel_left_x = panel.x1
            rt_cal_for_cells = state.calibration if (state.calibration and state.calibration.x_residual_px < 5.0) else None
            # Nested zoomed inset check: if Stage 1 digitized an inset plot strictly inside a larger outer
            # plot_panel, align the risk table below the inset to the OUTER panel's X-axis span!
            outer_panels = [
                d.box
                for d in state.layout.all_detections
                if d.cls_name == "plot_panel"
                and d.box.width > 1.35 * panel.width
                and d.box.x1 < panel.x1 - 25.0
                and rt_box.y1 >= panel.y2 + 20.0
            ]
            if outer_panels and len(eff_txs) >= 2 and panel.width > 20.0:
                outer_p = max(outer_panels, key=lambda b: b.width * b.height)
                outer_plot_crop = BBox(
                    x1=outer_p.x1,
                    y1=outer_p.y1,
                    x2=outer_p.x2,
                    y2=min(outer_p.y2, max(panel.y2 + 10.0, rt_box.y1 - 8.0)),
                )
                outer_sp = detect_axis_spines(img_rgb, outer_plot_crop)
                ox1 = float(outer_sp.y_spine_x) if outer_sp.y_spine_conf >= 0.18 else float(outer_p.x1)
                ox2 = float(outer_p.x2)
                if ox2 - ox1 > 1.25 * panel.width:
                    # Include start_time (e.g. t=0) if missing from inset ticks, then map linearly onto outer X-axis
                    if len(eff_tvs) >= 2 and eff_tvs[0] > state.start_time + 1e-3:
                        step_v = float(np.median(np.diff(eff_tvs)))
                        if step_v > 1e-6 and abs((eff_tvs[0] - state.start_time) - step_v) <= 0.20 * step_v:
                            eff_tvs = [float(state.start_time)] + eff_tvs
                    v_lo = float(eff_tvs[0])
                    v_hi = float(eff_tvs[-1])
                    v_span = max(v_hi - v_lo, 1e-6)
                    eff_txs = [ox1 + ((tv - v_lo) / v_span) * (ox2 - ox1) for tv in eff_tvs]
                    rt_panel_left_x = ox1
                    rt_cal_for_cells = None
            if has_read_cell and len(eff_txs) >= 2:
                rt_tokens, eff_txs, eff_tvs = self._read_risk_table_cells(
                    state.image,
                    eff_rt_box,
                    eff_txs,
                    rt_panel_left_x,
                    orig_y2=rt_box.y2 if not is_fallback_rt_box else None,
                    calibration=rt_cal_for_cells,
                    tick_vs=eff_tvs,
                )
                if rt_tokens:
                    parsed_rt = parse_risk_table_tokens(
                        rt_tokens,
                        tick_x_positions=eff_txs,
                        tick_values=eff_tvs,
                        panel_left_x=rt_panel_left_x,
                    )
            # Fall back to standard DBNet read_crop whenever cell segmentation yielded 0 numeric rows
            if not is_fallback_rt_box and (parsed_rt is None or not parsed_rt.n_risk_matrix):
                rt_tokens_fb = self.ocr.read_crop(state.image, eff_rt_box)
                parsed_rt = parse_risk_table_tokens(
                    rt_tokens_fb,
                    tick_x_positions=eff_txs,
                    tick_values=eff_tvs,
                    panel_left_x=rt_panel_left_x,
                )
            if is_fallback_rt_box:
                # Accept missed-RT fallback ONLY when >= 2 rows each have >= 3 valid non-increasing counts with N0 >= 5
                valid_fb = (
                    parsed_rt is not None
                    and len(parsed_rt.n_risk_matrix) >= 2
                    and all(sum(v is not None for v in row) >= 3 for row in parsed_rt.n_risk_matrix)
                    and any(
                        (row[0] is not None and row[0] >= 5)
                        or (len(row) > 1 and row[1] is not None and row[1] >= 5)
                        for row in parsed_rt.n_risk_matrix
                    )
                )
                if valid_fb:
                    parsed_rt.row_colors_rgb = _sample_risk_table_row_colors(
                        state.image, eff_rt_box, parsed_rt, rt_panel_left_x
                    )
                    state.layout.risk_table_box = eff_rt_box
                    state.risk_table = parsed_rt
                    state.warnings.extend(state.risk_table.warnings)
                    if any("review manually" in w or "check OCR" in w for w in state.risk_table.warnings):
                        state.needs_review = True
            elif parsed_rt is not None:
                parsed_rt.row_colors_rgb = _sample_risk_table_row_colors(
                    state.image, eff_rt_box, parsed_rt, rt_panel_left_x
                )
                state.risk_table = parsed_rt
                state.warnings.extend(state.risk_table.warnings)
                if any("review manually" in w or "check OCR" in w for w in state.risk_table.warnings):
                    state.needs_review = True

    def _read_risk_table_cells(
        self,
        img: Image.Image,
        rt_box: BBox,
        tick_xs: list[float],
        panel_left_x: float,
        orig_y2: Optional[float] = None,
        calibration: Optional[AxisCalibration] = None,
        tick_vs: Optional[list[float]] = None,
    ) -> tuple[list[OCRToken], list[float], list[float]]:
        """Segment risk table into horizontal text rows via 1D ink projection and batch-OCR each (row, col) cell.

        Also discovers denser printed risk-table column grids via horizontal ink valleys (e.g., 1-month
        risk tables printed beneath 3-month X-axis ticks) so adjacent integers are never concatenated.
        """
        eff_tick_xs = list(tick_xs)
        eff_tick_vs = list(tick_vs) if tick_vs is not None else [float(i) for i in range(len(tick_xs))]
        dx = float(np.median(np.diff(sorted(eff_tick_xs)))) if len(eff_tick_xs) >= 2 else 80.0
        # DPI-relative half-column width (no fixed 48 px cap that clips wide high-res parenthetical cells like '171 (0)'!)
        half_col = max(10.0, 0.45 * dx)

        # Expand horizontal crop slightly to cover leftmost/rightmost x-tick columns if Stage 1 rt_box clipped an edge
        x1 = max(0, int(np.floor(min(rt_box.x1, min(eff_tick_xs) - half_col))))
        y1 = max(0, int(np.floor(rt_box.y1 - 3.0)))
        x2 = min(img.width, int(np.ceil(max(rt_box.x2, max(eff_tick_xs) + half_col))))
        y2 = min(img.height, int(np.ceil(rt_box.y2 + 3.0)))
        if x2 - x1 < 20 or y2 - y1 < 12:
            return [], eff_tick_xs, eff_tick_vs

        sub = np.asarray(img.crop((x1, y1, x2, y2)).convert("RGB"), dtype=np.float32)
        # Estimate row background per-row (handles alternating shaded Excel/JCO risk-table rows!)
        row_bg = np.median(sub, axis=1, keepdims=True)
        ink = np.linalg.norm(sub - row_bg, axis=2) > 45.0
        # Mask out ONLY thin continuous vertical table spines (width <= 5px, NOT stacked digit columns!)
        col_frac = ink.mean(axis=0)
        ink_no_vlines = ink.copy()
        ink_no_vlines[:, col_frac > 0.55] = False
        # Restrict row projection to the numeric columns region (avoids wrapped left-margin labels merging rows!)
        num_c0 = max(0, int(np.floor(min(eff_tick_xs) - 0.35 * dx)) - x1)
        num_c1 = min(sub.shape[1], int(np.ceil(max(eff_tick_xs) + half_col)) - x1)
        proj_ink = ink_no_vlines[:, num_c0:num_c1] if num_c1 - num_c0 >= 20 else ink_no_vlines
        # Ignore full-width horizontal border lines (>60% of row width dark)
        row_frac = proj_ink.mean(axis=1)
        text_row_mask = (row_frac > 0.012) & (row_frac < 0.60)

        # Find contiguous vertical text bands (rows), merging only 1px intra-glyph breaks so tight 4-row tables stay split!
        raw_bands: list[tuple[int, int]] = []
        in_band = False
        b_start = 0
        for r_i, flag in enumerate(text_row_mask.tolist()):
            if flag and not in_band:
                in_band = True
                b_start = r_i
            elif not flag and in_band:
                in_band = False
                if r_i - b_start >= 5:
                    if raw_bands and b_start - raw_bands[-1][1] <= 1:
                        raw_bands[-1] = (raw_bands[-1][0], r_i)
                    else:
                        raw_bands.append((b_start, r_i))
        if in_band and len(text_row_mask) - b_start >= 5:
            raw_bands.append((b_start, len(text_row_mask)))

        if not raw_bands:
            return [], eff_tick_xs, eff_tick_vs

        # Prune distant footer bands OR legend boxes separated by a solid horizontal border rule below >= 2 rows
        med_bh = float(np.median([r1 - r0 for r0, r1 in raw_bands]))
        max_row_gap = max(120.0, 8.0 * med_bh)
        bands: list[tuple[int, int]] = [raw_bands[0]]
        for r0, r1 in raw_bands[1:]:
            prev_r1 = bands[-1][1]
            if orig_y2 is not None and (y1 + r0) > orig_y2 + 6.0 and (r0 - prev_r1) > max_row_gap:
                break
            # Stop before a framed legend box or duplicated X-axis below a horizontal border rule once >= 2 rows exist
            if len(bands) >= 2 and r0 > prev_r1 + 2:
                gap_hrule = bool(np.any(row_frac[prev_r1:r0] >= 0.55))
                if gap_hrule and (r0 - prev_r1) >= max(8, int(round(0.45 * med_bh))):
                    break
            bands.append((r0, r1))

        # Build a clean RGB copy with ONLY true thin vertical border spines (dark INSIDE any inter-row gap!)
        # and full-width horizontal border rules erased -> fixes '|801869 -> 1801869' even on stacked tables
        # without ever touching stacked digits!
        clean_sub = sub.copy()
        for b_i in range(len(bands) - 1):
            g0, g1 = bands[b_i][1] + 1, bands[b_i + 1][0] - 1
            if g1 - g0 >= 3 and (g1 - g0) <= max(40, int(round(3.0 * med_bh))):
                gap_cols = np.where(ink[g0:g1, :].mean(axis=0) > 0.75)[0]
                if len(gap_cols) > 0:
                    v_runs_b: list[tuple[int, int]] = []
                    rs = int(gap_cols[0])
                    rp = rs
                    for gc in gap_cols[1:].tolist():
                        if gc <= rp + 1:
                            rp = gc
                        else:
                            v_runs_b.append((rs, rp))
                            rs = rp = gc
                    v_runs_b.append((rs, rp))
                    y_span_lo = max(0, bands[b_i][0] - 2)
                    y_span_hi = min(sub.shape[0], bands[b_i + 1][1] + 2)
                    for va, vb in v_runs_b:
                        if (vb - va + 1) <= 5:
                            c_lo = max(0, va - 1)
                            c_hi = min(sub.shape[1], vb + 2)
                            ink_no_vlines[y_span_lo:y_span_hi, c_lo:c_hi] = False
                            clean_sub[y_span_lo:y_span_hi, c_lo:c_hi, :] = row_bg[y_span_lo:y_span_hi, :, :]
        for hr in np.where(row_frac >= 0.60)[0].tolist():
            r_lo = max(0, hr - 1)
            r_hi = min(sub.shape[0], hr + 2)
            clean_sub[r_lo:r_hi, :, :] = row_bg[r_lo:r_hi, :, :]
        clean_sub_pil = Image.fromarray(np.clip(np.round(clean_sub), 0, 255).astype(np.uint8), mode="RGB")

        # Check whether the printed risk table has a denser uniform column grid than the X-axis ticks
        # (e.g., 1-month risk table printed under 3-month X-ticks — standard in Lancet/NEJM/JCO!).
        # Guard strictly against false triggers from space-grouped thousands ('215 814', '1 030 088'),
        # inline 'N (ev)' spacing, duplicated X-axis titles, or legend boxes beneath the risk table!
        col_bounds: Optional[list[tuple[float, float]]] = None
        if calibration is not None and len(eff_tick_xs) >= 3 and len(bands) >= 2:
            # Require ink in >= 2 separate horizontal bands so a single legend box or X-axis title row never pollutes!
            band_hits = np.zeros(num_c1 - num_c0, dtype=np.int32)
            for r0, r1 in bands:
                band_hits += ink_no_vlines[r0:r1, num_c0:num_c1].any(axis=0).astype(np.int32)
            min_band_support = 2 if len(bands) >= 2 else 1
            if band_hits.size > 0:
                c_has = band_hits >= min_band_support
                v_bridge = max(2, int(round(0.25 * med_bh)))
                v_runs: list[tuple[int, int]] = []
                in_r = False
                s_c = 0
                for ci_v, fv in enumerate(c_has.tolist()):
                    if fv and not in_r:
                        in_r = True
                        s_c = ci_v
                    elif not fv and in_r:
                        in_r = False
                        if ci_v - s_c >= 2:
                            if v_runs and s_c - v_runs[-1][1] <= v_bridge:
                                v_runs[-1] = (v_runs[-1][0], ci_v)
                            else:
                                v_runs.append((s_c, ci_v))
                if in_r and len(c_has) - s_c >= 2:
                    if v_runs and s_c - v_runs[-1][1] <= v_bridge:
                        v_runs[-1] = (v_runs[-1][0], len(c_has))
                    else:
                        v_runs.append((s_c, len(c_has)))
                v_centers = [float(x1 + num_c0 + 0.5 * (a + b)) for a, b in v_runs]
                if len(v_centers) >= int(round(1.5 * len(eff_tick_xs))):
                    v_diffs = np.diff(v_centers)
                    v_dx = float(np.median(v_diffs))
                    # Robust uniformity: tolerate 1-2 blank interior columns (gap ~ 2*v_dx) when >= 80% of
                    # consecutive column spacings match v_dx tightly (CV <= 0.15 on inlier steps)!
                    inlier_diffs = v_diffs[np.abs(v_diffs - v_dx) <= 0.25 * max(v_dx, 1.0)]
                    inlier_frac = float(len(inlier_diffs)) / float(max(1, len(v_diffs)))
                    v_cv = (
                        float(np.std(inlier_diffs) / max(v_dx, 1.0))
                        if len(inlier_diffs) >= 2
                        else 1.0
                    )
                    ratio_dx = dx / max(v_dx, 1e-6)
                    k_mult = int(round(ratio_dx))
                    # Verify: uniform spacing (inlier_frac >= 0.80, inlier CV <= 0.15), exact integer sub-multiple
                    # k in {2,3,4}, AND >=80% of original X-ticks align directly onto a dense column center!
                    in_span_ticks = [tx for tx in eff_tick_xs if v_centers[0] - 0.5 * v_dx <= tx <= v_centers[-1] + 0.5 * v_dx]
                    aligned_frac = (
                        sum(1 for tx in in_span_ticks if min(abs(tx - vc) for vc in v_centers) <= 0.30 * v_dx)
                        / max(1, len(in_span_ticks))
                    )
                    if (
                        v_dx > 4.0
                        and inlier_frac >= 0.80
                        and v_cv <= 0.15
                        and 2 <= k_mult <= 4
                        and abs(ratio_dx - k_mult) <= 0.18
                        and aligned_frac >= 0.80
                    ):
                        # Build exact uniform sub-grid from calibrated dt_sub = dt_major / k_mult so missing
                        # single-arm blank cells never drop a column or create duplicate rounded timepoints!
                        raw_dt_maj = float(np.median(np.diff(eff_tick_vs))) if len(eff_tick_vs) >= 2 else 0.0
                        dt_sub = raw_dt_maj / float(k_mult) if raw_dt_maj > 1e-6 else 0.0
                        vt_arr, _ = calibration.px_to_data(np.asarray(v_centers, dtype=np.float64), np.zeros(len(v_centers)))
                        if dt_sub > 1e-6 and len(vt_arr) >= 2:
                            t0_ref = float(eff_tick_vs[0])
                            k_lo = max(0, int(round((float(vt_arr[0]) - t0_ref) / dt_sub)))
                            k_hi = int(round((float(vt_arr[-1]) - t0_ref) / dt_sub))
                            if k_hi > k_lo and (k_hi - k_lo + 1) <= 60:
                                full_ts = [
                                    float(round(t0_ref + k_i * dt_sub))
                                    if abs((t0_ref + k_i * dt_sub) - round(t0_ref + k_i * dt_sub)) < 1e-4
                                    else round(t0_ref + k_i * dt_sub, 3)
                                    for k_i in range(k_lo, k_hi + 1)
                                ]
                                full_pxs, _ = calibration.data_to_px(np.asarray(full_ts, dtype=np.float64), np.zeros(len(full_ts)))
                                eff_tick_xs = [float(px_v) for px_v in full_pxs.tolist()]
                                eff_tick_vs = full_ts
                                dx = v_dx
                                half_col = max(5.0, 0.48 * v_dx)
                                col_bounds = [
                                    (float(max(x1, px_v - half_col)), float(min(x2, px_v + half_col)))
                                    for px_v in eff_tick_xs
                                ]

        tokens: list[OCRToken] = []
        lbl_x2 = min(panel_left_x - 4.0, eff_tick_xs[0] - 0.35 * dx)
        # If there is a clean whitespace valley between left arm label and column 0, place lbl_x2 cleanly inside it
        if col_bounds is not None:
            lbl_x2 = min(lbl_x2, col_bounds[0][0] - 2.0)
        lbl_c1 = max(0, int(np.floor(lbl_x2)) - x1)

        # Preserve any table header sitting above the first numeric band (needed for '(Censored)' vs '(Events)' aux_kind!)
        if bands[0][0] >= 8:
            hdr_box = BBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y1 + bands[0][0]))
            hdr_toks = self.ocr.read_crop(img, hdr_box)
            if hdr_toks:
                tokens.extend(hdr_toks)

        has_batch = hasattr(self.ocr, "read_cells_batch") and callable(getattr(self.ocr, "read_cells_batch"))

        def _batch_cells(boxes: list[BBox], use_clean: bool = True) -> list[tuple[str, float]]:
            if not boxes:
                return []
            if use_clean:
                shifted = [
                    BBox(
                        x1=max(0.0, b.x1 - float(x1)),
                        y1=max(0.0, b.y1 - float(y1)),
                        x2=min(float(clean_sub_pil.width), b.x2 - float(x1)),
                        y2=min(float(clean_sub_pil.height), b.y2 - float(y1)),
                    )
                    for b in boxes
                ]
                if has_batch:
                    return self.ocr.read_cells_batch(clean_sub_pil, shifted)  # type: ignore[attr-defined]
                return [self.ocr.read_cell(clean_sub_pil, b) for b in shifted]  # type: ignore[attr-defined]
            if has_batch:
                return self.ocr.read_cells_batch(img, boxes)  # type: ignore[attr-defined]
            return [self.ocr.read_cell(img, b) for b in boxes]  # type: ignore[attr-defined]

        pending_lbl_boxes: list[BBox] = []
        pending_num_boxes: list[BBox] = []
        pending_mid_boxes: list[BBox] = []

        for b_idx, (r0, r1) in enumerate(bands):
            ry1 = float(y1 + max(0, r0 - 2))
            ry2 = float(y1 + min(y2 - y1, r1 + 2))
            if ry2 - ry1 < 4.0:
                continue

            # 1. Left-margin arm label cell (handles both single-line AND multi-line wrapped labels below the row!)
            if lbl_x2 - x1 >= 14.0:
                next_r0 = bands[b_idx + 1][0] if (b_idx + 1 < len(bands)) else (y2 - y1)
                wrap_end_rel = min(next_r0 - 2, r1 + int(max(115.0, 7.5 * (r1 - r0))), y2 - y1)
                has_wrapped_below = False
                if lbl_c1 >= 10 and wrap_end_rel > r1 + 5:
                    below_ink = ink_no_vlines[r1 + 4 : wrap_end_rel, :lbl_c1]
                    if below_ink.size > 0 and int(np.sum(below_ink.mean(axis=1) > 0.02)) >= 4:
                        has_wrapped_below = True

                if has_wrapped_below:
                    wbox = BBox(x1=float(x1), y1=ry1, x2=float(lbl_x2), y2=float(y1 + wrap_end_rel))
                    wtoks = self.ocr.read_crop(img, wbox)
                    if wtoks:
                        tokens.extend(wtoks)
                    else:
                        pending_lbl_boxes.append(BBox(x1=float(x1), y1=ry1, x2=float(lbl_x2), y2=ry2))
                else:
                    pending_lbl_boxes.append(BBox(x1=float(x1), y1=ry1, x2=float(lbl_x2), y2=ry2))

            # 2. Each column cell: on col 0 isolate the whitespace-separated ink cluster closest to eff_tick_xs[0]
            # so long left-margin arm labels ('Pembrolizumab', 'Pembrolizumab + chemo') never bleed into N0!
            row_col0_left: Optional[float] = None
            for c_i, tx in enumerate(eff_tick_xs):
                if col_bounds is not None:
                    cx1, cx2 = col_bounds[c_i]
                else:
                    cx1 = max(float(x1), tx - half_col)
                    cx2 = min(float(x2), tx + half_col)
                    if c_i == 0 and cx2 - cx1 >= 10.0:
                        rel_c1 = max(0, int(np.floor(cx1)) - x1)
                        rel_c2 = min(sub.shape[1], int(np.ceil(cx2)) - x1)
                        row_strip = ink_no_vlines[r0 : min(sub.shape[0], r1), rel_c1:rel_c2]
                        if row_strip.size > 0 and row_strip.any():
                            bh_row = max(5, r1 - r0)
                            # Bridge tight intra-number digit/comma/space-grouped thousands (<= 0.42*bh),
                            # while still splitting across real label-to-N0 whitespace gaps!
                            c_bridge = max(4, int(round(0.42 * bh_row)))
                            c_has = row_strip.any(axis=0).tolist()
                            c_runs: list[tuple[int, int]] = []
                            in_cr = False
                            sc_i = 0
                            for idx_c, flag_c in enumerate(c_has):
                                if flag_c and not in_cr:
                                    in_cr = True
                                    sc_i = idx_c
                                elif not flag_c and in_cr:
                                    in_cr = False
                                    if c_runs and sc_i - c_runs[-1][1] <= c_bridge:
                                        c_runs[-1] = (c_runs[-1][0], idx_c)
                                    else:
                                        c_runs.append((sc_i, idx_c))
                            if in_cr:
                                if c_runs and sc_i - c_runs[-1][1] <= c_bridge:
                                    c_runs[-1] = (c_runs[-1][0], len(c_has))
                                else:
                                    c_runs.append((sc_i, len(c_has)))
                            if len(c_runs) >= 2:
                                # Pick the ink cluster centered closest to tick 0 (drops trailing label letters on left!)
                                tx_rel = tx - float(x1 + rel_c1)
                                best_idx = min(range(len(c_runs)), key=lambda idx_r: abs(0.5 * (c_runs[idx_r][0] + c_runs[idx_r][1]) - tx_rel))
                                best_a, best_b = c_runs[best_idx]
                                # Preserve a detached short leading thousands-prefix (e.g. '1' in '1 030 088')
                                # immediately left of best_a when it is isolated on the left (not part of a long arm label)!
                                if best_idx > 0:
                                    pa, pb = c_runs[best_idx - 1]
                                    prefix_w = pb - pa
                                    gap_p = best_a - pb
                                    isolated_left = (best_idx - 1 == 0 and pa > 2) or (
                                        best_idx >= 2 and (pa - c_runs[best_idx - 2][1]) > max(10, int(round(1.0 * bh_row)))
                                    )
                                    if isolated_left and prefix_w <= max(24, int(round(1.6 * bh_row))) and gap_p <= max(12, int(round(0.9 * bh_row))):
                                        best_a = pa
                                # Only tighten left edge if there really was text to the left of the N0 cluster
                                if best_a > 0:
                                    cx1 = float(max(x1, x1 + rel_c1 + best_a - 2))
                                    row_col0_left = cx1 - 2.0
                                    # Keep parenthetical '(0)' immediately to the right of N0 intact
                                    cx2 = max(cx2, float(min(x2, x1 + rel_c1 + best_b + 3)))
                    if c_i == 0 and row_col0_left is None and lbl_x2 > x1 + 10.0 and tx - lbl_x2 >= 8.0:
                        # Never slice through dark ink of a wide centered 5-7 digit N0 straddling panel_left_x!
                        lbl_rel = int(np.clip(round(lbl_x2) - x1, 0, sub.shape[1] - 1))
                        band_has = ink_no_vlines[r0 : min(sub.shape[0], r1), :].any(axis=0)
                        if not band_has[lbl_rel]:
                            cx1 = max(cx1, lbl_x2 + 1.0)
                        else:
                            # Walk left from lbl_rel to find the whitespace valley separating label from N0
                            scan_lo = max(0, int(np.floor(cx1)) - x1)
                            valley_x = None
                            for sc_x in range(lbl_rel, scan_lo - 1, -1):
                                if not band_has[sc_x]:
                                    valley_x = float(x1 + sc_x)
                                    break
                            if valley_x is not None:
                                cx1 = max(cx1, valley_x)
                                row_col0_left = valley_x - 1.0
                if cx2 - cx1 < 4.0:
                    continue
                pending_num_boxes.append(BBox(x1=cx1, y1=ry1, x2=cx2, y2=ry2))

            # If col 0 found a clean label/N0 gap to the right of lbl_x2, expand this row's label box up to it!
            if row_col0_left is not None and pending_lbl_boxes and abs(pending_lbl_boxes[-1].y1 - ry1) < 1.0:
                lb = pending_lbl_boxes[-1]
                if row_col0_left > lb.x2 + 2.0:
                    pending_lbl_boxes[-1] = BBox(x1=lb.x1, y1=lb.y1, x2=float(row_col0_left), y2=lb.y2)

            # 3. Optional interleaved midpoint cells between ticks (NEJM/Stata '(events)') when not already dense
            if col_bounds is None:
                for j in range(len(eff_tick_xs) - 1):
                    mx1 = max(float(x1), eff_tick_xs[j] + 0.30 * dx)
                    mx2 = min(float(x2), eff_tick_xs[j + 1] - 0.30 * dx)
                    if mx2 - mx1 >= 14.0:
                        pending_mid_boxes.append(BBox(x1=mx1, y1=ry1, x2=mx2, y2=ry2))

        for lbox, (ltxt, lconf) in zip(pending_lbl_boxes, _batch_cells(pending_lbl_boxes)):
            if ltxt:
                tokens.append(OCRToken(text=ltxt, box=lbox, confidence=float(lconf)))
        retry_boxes: list[BBox] = []
        retry_orig_boxes: list[BBox] = []
        for cbox, (txt, conf) in zip(pending_num_boxes, _batch_cells(pending_num_boxes)):
            if txt and parse_risk_cell(txt)[0] is not None:
                tokens.append(OCRToken(text=txt, box=cbox, confidence=float(conf)))
            else:
                # Ink-tight retry for dropped single-digit tail cells ('0', '1', '2', '3', '7', '8') surrounded by whitespace
                rc1 = max(0, int(np.floor(cbox.x1)) - x1)
                rc2 = min(sub.shape[1], int(np.ceil(cbox.x2)) - x1)
                rr1 = max(0, int(np.floor(cbox.y1)) - y1)
                rr2 = min(sub.shape[0], int(np.ceil(cbox.y2)) - y1)
                if rc2 - rc1 >= 4 and rr2 - rr1 >= 4:
                    cell_ink = ink_no_vlines[rr1:rr2, rc1:rc2]
                    if cell_ink.any():
                        ys_i, xs_i = np.where(cell_ink)
                        bh_i = int(ys_i.max() - ys_i.min() + 1)
                        bw_i = int(xs_i.max() - xs_i.min() + 1)
                        if bh_i >= 4 and 2 <= bw_i <= int(0.85 * (rc2 - rc1)):
                            tx1 = max(float(cbox.x1), float(x1 + rc1 + int(xs_i.min()) - 3))
                            tx2 = min(float(cbox.x2), float(x1 + rc1 + int(xs_i.max()) + 4))
                            ty1 = max(float(cbox.y1), float(y1 + rr1 + int(ys_i.min()) - 2))
                            ty2 = min(float(cbox.y2), float(y1 + rr1 + int(ys_i.max()) + 3))
                            if tx2 - tx1 >= 4.0 and ty2 - ty1 >= 4.0:
                                retry_boxes.append(BBox(x1=tx1, y1=ty1, x2=tx2, y2=ty2))
                                retry_orig_boxes.append(cbox)
                                continue
                if txt:
                    tokens.append(OCRToken(text=txt, box=cbox, confidence=float(conf)))
        if retry_boxes:
            for orig_b, _tbox, (rtxt, rconf) in zip(retry_orig_boxes, retry_boxes, _batch_cells(retry_boxes)):
                if rtxt:
                    tokens.append(OCRToken(text=rtxt, box=orig_b, confidence=float(rconf)))
        for mbox, (mtxt, mconf) in zip(pending_mid_boxes, _batch_cells(pending_mid_boxes)):
            if mtxt and "(" in mtxt and ")" in mtxt:
                tokens.append(OCRToken(text=mtxt, box=mbox, confidence=float(mconf)))

        return tokens, eff_tick_xs, eff_tick_vs

    def _decode_stage3_output(
        self,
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
                    if axis_ride_frac >= 0.08 or above_mass >= 0.08:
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
                # truncate cleanly right before the spurious axis plunge!
                y_axis_band2 = min(float(dec_h_g - 1), y_zero_dec) - 10.0
                for k_st in range(len(dec.steps_px) - 1):
                    _xp, yp_st = dec.steps_px[k_st]
                    xc_st, yc_st = dec.steps_px[k_st + 1]
                    if (yc_st - yp_st) / axis_span_h >= 0.35 and yc_st >= y_axis_band2:
                        p_col2 = int(round(xc_st))
                        active_xs2 = np.where(dec.active_cols)[0]
                        x_end2 = int(active_xs2[-1]) if active_xs2.size else p_col2
                        if p_col2 > int(active_xs2[0]) + 5 and (x_end2 - p_col2) >= max(4, int(round(0.03 * dec_w_g))):
                            post_ys2 = dec.y_per_col[p_col2 : x_end2 + 1]
                            cut_row2 = max(1, int(round(y_axis_band2)))
                            post_p2 = out["col_y_prob"][: max(1, cut_row2 - 4), min(dec_w_g - 1, p_col2 + 4) : x_end2 + 1]
                            above_m2 = float(np.mean(np.max(post_p2, axis=0))) if post_p2.size > 0 else 0.0
                            if float(np.ptp(post_ys2)) <= 4.0 and above_m2 < 0.08:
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

    def _run_stage3(
        self,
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
                legend_tokens = self.ocr.read_crop(state.image, state.layout.legend_box)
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
            p1_out = self.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=None)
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
            if len(seeds) > 1 and hasattr(self.stage3, "run_batch"):
                seed_outs = self.stage3.run_batch(panel_rgb, [(None, s_xy) for s_xy in seeds])  # type: ignore[attr-defined]
            else:
                seed_outs = [self.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=s_xy) for s_xy in seeds]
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
            if len(sw_crops) > 1 and hasattr(self.stage3, "run_batch"):
                sw_outs = self.stage3.run_batch(panel_rgb, [(item[2], None) for item in sw_crops])  # type: ignore[attr-defined]
            else:
                sw_outs = [self.stage3.run(panel_rgb, swatch_rgb=item[2], seed_xy=None) for item in sw_crops]
            for (sb, lbl, _sw_arr, dom_col), out in zip(sw_crops, sw_outs):
                raw_outputs.append((out, lbl, dom_col, "swatch", sb, None))

        if not raw_outputs:
            state.needs_review = True
            state.warnings.append("Stage 3 Pass-1 discovery found no curve seeds — add a manual click seed.")

        # Auto-detect survival vs cumulative incidence from raw predicted endpoints unless overridden
        if curve_type_override is not None:
            ct: Literal["survival", "cuminc"] = curve_type_override
        else:
            start_vals: list[float] = []
            end_vals: list[float] = []
            orig_h, orig_w = panel_rgb.shape[:2]
            for out, *_ in raw_outputs:
                ex = out["exist_prob"] >= 0.5
                idx = np.where(ex)[0]
                if len(idx) >= 2:
                    y_hat = out["y_hat_col"]
                    sy = float(orig_h) / float(max(1, out["col_y_prob"].shape[0]))
                    _, y0_d = state.calibration.px_to_data(np.array([crop_x0]), np.array([crop_y0 + y_hat[idx[0]] * sy]))
                    _, y1_d = state.calibration.px_to_data(np.array([crop_x0]), np.array([crop_y0 + y_hat[idx[-1]] * sy]))
                    scale_div = y_scale_divisor(state.calibration.y_scale)
                    start_vals.append(float(y0_d[0]) / scale_div)
                    end_vals.append(float(y1_d[0]) / scale_div)
            if start_vals and float(np.mean(start_vals)) < 0.25 and float(np.mean(end_vals)) >= float(np.mean(start_vals)):
                ct = "cuminc"
            else:
                ct = "survival"
        state.curve_type = ct

        arms: list[ExtractedArm] = []
        rejected_arms: list[tuple[ExtractedArm, str]] = []
        for arm_i, (out, lbl, dom_col, p_src, sb, s_xy) in enumerate(raw_outputs):
            arm = self._decode_stage3_output(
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
                cand_out = self.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=new_seed)
                cand_arm = self._decode_stage3_output(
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
            state.needs_review = True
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
                ocr=self.ocr,
                legend_box=state.layout.legend_box,
            )

        # Fallback for swatch-free direct floating labels (NEJM / Lancet / NICE CheckMate-816, AZD1222)
        if any(re.fullmatch(r"Arm \d+", a.label or "") for a in arms):
            _match_traced_arms_to_floating_labels(
                arms,
                state.image,
                panel=state.layout.plot_panel,
                ocr=self.ocr,
                legend_box=state.layout.legend_box,
                inset_boxes=state.layout.inset_boxes,
                risk_table=state.risk_table,
            )

        for arm in arms:
            if arm.uncertainty_fraction > 0.15:
                state.needs_review = True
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
                state.needs_review = True
                match_warns.append(
                    f"Low-confidence arm-to-risk-row match for '{m.arm_label}' -> '{m.risk_row_label}' ({m.match_reason}) — please confirm."
                )
        state._match_warnings = match_warns
        state.warnings.extend(match_warns)

    def _refresh_needs_review(self, state: DigitizationState, skipped_ipd_arms: Sequence[str] = ()) -> None:
        """Re-evaluate ``state.needs_review`` cleanly from current calibration, matches, curves, and IPD fit."""
        cal_bad = state.calibration is None or (
            state.calibration.x_residual_px > 3.0
            or state.calibration.y_residual_px > 3.0
            or any(
                "Low x-axis RANSAC inlier" in w or "Low y-axis RANSAC inlier" in w
                for w in state.calibration.warnings
            )
        )
        uncertain_arms = any(
            a.uncertainty_fraction > 0.15 and a.prompt_source not in ("user_patch", "user_click")
            for a in state.extracted_arms
        )
        uncertain_matches = any(m.needs_review for m in state.arm_matches)
        high_ipd_mae = any(r.km_mae > 0.03 for r in state.arm_results_constrained)
        state.needs_review = bool(
            cal_bad
            or len(state.extracted_arms) == 0
            or uncertain_arms
            or uncertain_matches
            or bool(skipped_ipd_arms)
            or high_ipd_mae
        )

    def recompute_summaries_only(
        self,
        state: DigitizationState,
        landmark_times: Optional[list[float]] = None,
        ref_arm_id: Optional[int] = None,
    ) -> None:
        """Recompute direct curve summaries, IPD arm summaries, and pairwise HRs in milliseconds without re-running Stage 4 IPD."""
        state.direct_curve_summaries = []
        state.arm_summaries = []
        state.pairwise_comparisons = []
        state.ensemble_pairwise_hrs = []

        if not state.extracted_arms or state.calibration is None:
            return

        y_scale = state.calibration.y_scale
        match_by_arm = {m.arm_id: m for m in state.arm_matches}
        valid_max_ts = [float(np.max(a.times)) for a in state.extracted_arms if len(a.times) > 0]
        shared_curve_tau = min(valid_max_ts) if valid_max_ts else state.start_time
        eff_landmarks = (
            list(landmark_times)
            if landmark_times
            else _choose_shared_default_landmarks(
                state.start_time,
                shared_curve_tau,
                risk_timepoints=state.risk_table.timepoints if state.risk_table else None,
            )
        )
        for arm in state.extracted_arms:
            if len(arm.times) < 2:
                continue
            m = match_by_arm.get(arm.arm_id)
            lbl = m.arm_label if m is not None else arm.label
            arm_copy = ExtractedArm(
                arm_id=arm.arm_id,
                label=lbl,
                steps_px=arm.steps_px,
                times=arm.times,
                values=arm.values,
            )
            state.direct_curve_summaries.append(
                compute_direct_curve_summary(
                    arm_copy,
                    curve_type=_effective_curve_type(state),
                    y_scale=y_scale,
                    start_time=state.start_time,
                    landmark_times=eff_landmarks,
                    rmst_tau=shared_curve_tau,
                )
            )

        if state.ipd_constrained is not None and not state.ipd_constrained.empty:
            avail_ids = sorted(int(v) for v in state.ipd_constrained["arm_id"].unique())
            if ref_arm_id is not None and int(ref_arm_id) in avail_ids:
                ref_id = int(ref_arm_id)
            else:
                ev_counts = state.ipd_constrained.groupby("arm_id")["status"].sum().to_dict()
                non_zero = [aid for aid in avail_ids if int(ev_counts.get(aid, 0)) > 0]
                ref_id = non_zero[0] if non_zero else avail_ids[0]
            state.arm_summaries, state.pairwise_comparisons = compute_study_summary(
                state.ipd_constrained,
                landmark_times=eff_landmarks,
                ref_arm_id=ref_id,
                start_time=state.start_time,
            )
            if state.ensemble_results:
                for ens in state.ensemble_results.values():
                    if ens.members and eff_landmarks:
                        lm_c: dict[float, list[float]] = {float(lt): [] for lt in eff_landmarks}
                        for mem in ens.members:
                            st_m = compute_arm_summary(
                                mem.ipd,
                                landmark_times=eff_landmarks,
                                rmst_tau=shared_curve_tau,
                                start_time=state.start_time,
                            )
                            for lt, (sv, _, _) in st_m.landmarks.items():
                                lm_c[lt].append(sv)
                        ens.landmark_intervals = {
                            lt: (
                                float(np.percentile(vs, 5)),
                                float(np.percentile(vs, 50)),
                                float(np.percentile(vs, 95)),
                            )
                            for lt, vs in lm_c.items()
                            if vs
                        }
                if ref_id in state.ensemble_results:
                    state.ensemble_pairwise_hrs = [
                        compute_ensemble_pairwise_hr(state.ensemble_results[ref_id], state.ensemble_results[cid])
                        for cid in avail_ids
                        if cid != ref_id and cid in state.ensemble_results
                    ]

    def run_stage4(
        self,
        state: DigitizationState,
        compare_guyot: bool = False,
        run_ensemble: bool = False,
        ensemble_samples: int = 25,
        landmark_times: Optional[list[float]] = None,
        ref_arm_id: Optional[int] = None,
    ) -> None:
        """Run Stage 4 IPD reconstruction & summary stats on current state (re-runnable in <1s after edits!)."""
        # Strip prior Stage 4 warnings cleanly so repeated edits never accumulate duplicates
        if state._stage4_warnings:
            prior_s4 = set(state._stage4_warnings)
            state.warnings = [w for w in state.warnings if w not in prior_s4]
            state._stage4_warnings = []

        state.direct_curve_summaries = []
        state.arm_results_constrained = []
        state.arm_results_guyot = []
        state.ensemble_results = {}
        state.ensemble_pairwise_hrs = []
        state.arm_summaries = []
        state.pairwise_comparisons = []
        state.ipd_constrained = None
        state.ipd_guyot = None

        if not state.extracted_arms or state.calibration is None:
            self._refresh_needs_review(state)
            return

        y_scale = state.calibration.y_scale
        match_by_arm = {m.arm_id: m for m in state.arm_matches}

        # Always compute direct curve summaries (median, landmarks, RMST) on a SINGLE shared landmark grid!
        valid_max_ts = [float(np.max(a.times)) for a in state.extracted_arms if len(a.times) > 0]
        shared_curve_tau = min(valid_max_ts) if valid_max_ts else state.start_time
        eff_landmarks = (
            list(landmark_times)
            if landmark_times
            else _choose_shared_default_landmarks(
                state.start_time,
                shared_curve_tau,
                risk_timepoints=state.risk_table.timepoints if state.risk_table else None,
            )
        )
        for arm in state.extracted_arms:
            if len(arm.times) < 2:
                continue
            m = match_by_arm.get(arm.arm_id)
            lbl = m.arm_label if m is not None else arm.label
            arm_copy = ExtractedArm(
                arm_id=arm.arm_id,
                label=lbl,
                steps_px=arm.steps_px,
                times=arm.times,
                values=arm.values,
            )
            state.direct_curve_summaries.append(
                compute_direct_curve_summary(
                    arm_copy,
                    curve_type=_effective_curve_type(state),
                    y_scale=y_scale,
                    start_time=state.start_time,
                    landmark_times=eff_landmarks,
                    rmst_tau=shared_curve_tau,
                )
            )

        # Reconstruct IPD for each arm ONLY when we have either a matched risk-table row, legend n=, or user override!
        c_dfs: list[pd.DataFrame] = []
        g_dfs: list[pd.DataFrame] = []
        skipped_ipd_arms: list[str] = []
        new_s4_warnings: list[str] = []

        for arm in state.extracted_arms:
            if len(arm.times) < 2:
                continue
            m = match_by_arm.get(arm.arm_id)
            lbl = m.arm_label if m is not None else arm.label

            r_times: Optional[list[float]] = None
            n_risk_row: Optional[list[Optional[int]]] = None
            aux_row: Optional[list[Optional[int]]] = None
            aux_kind_use: Optional[Literal["cumevents", "cumcensor"]] = None
            iv_row: Optional[list[Optional[int]]] = None
            if m is not None and m.risk_row_idx is not None and state.risk_table is not None:
                ri = m.risk_row_idx
                r_times = state.risk_table.timepoints
                n_risk_row = state.risk_table.n_risk_matrix[ri]
                if (
                    state.risk_table.aux_matrix is not None
                    and state.risk_table.aux_kind is not None
                    and ri < len(state.risk_table.aux_matrix)
                ):
                    aux_row = state.risk_table.aux_matrix[ri]
                    aux_kind_use = state.risk_table.aux_kind
                if state.risk_table.interval_events_matrix is not None and ri < len(state.risk_table.interval_events_matrix):
                    iv_row = state.risk_table.interval_events_matrix[ri]

            # Guard Stage 4 against missing starting N(0) (late first risk timepoint treated as N0!)
            # and obvious OCR-concatenated upward jumps (e.g. '121010' after '89').
            n_override = state.n_init_overrides.get(arm.arm_id)
            n_hint = n_override if n_override is not None else arm.n_init_hint
            eff_r_times: Optional[list[float]] = list(r_times) if r_times is not None else None
            eff_n_risk: Optional[list[Optional[int]]] = list(n_risk_row) if n_risk_row is not None else None
            has_valid_rt = False
            if eff_r_times is not None and eff_n_risk is not None and len(eff_r_times) == len(eff_n_risk):
                # First run exact curve-guided KM monotonicity & envelope check on the full un-mutated row
                # (handles multi-cell valleys like '4564 -> 433 -> 2096 -> 3572' cleanly before fallback checks!)
                eff_ct_pre = _effective_curve_type(state)
                if len(arm.times) >= 2:
                    t_pre, s_pre = _prepare_curve(
                        arm.times, arm.values, curve_type=eff_ct_pre, y_scale=y_scale, start_time=state.start_time
                    )
                    san_pre, san_pre_warns = sanitize_risk_row_with_curve(
                        eff_r_times, eff_n_risk, t_pre, s_pre, arm_label=lbl
                    )
                    if san_pre_warns:
                        eff_n_risk = san_pre
                        new_s4_warnings.extend(san_pre_warns)
                        state.needs_review = True
                # Fallback 2-sided monotonicity sanitizer for any remaining extreme spikes (e.g. '89 -> 121010')
                prev_ok: Optional[int] = None
                for j_c, val_c in enumerate(eff_n_risk):
                    if val_c is None:
                        continue
                    if prev_ok is not None and prev_ok >= 2 and val_c > max(prev_ok * 2.2, prev_ok + 10):
                        eff_n_risk[j_c] = None
                        new_s4_warnings.append(
                            f"Arm '{lbl}': ignored non-monotonic risk-table spike ({prev_ok} -> {val_c} at t={eff_r_times[j_c]:g})."
                        )
                    else:
                        prev_ok = val_c
                # If col 0 itself is strictly smaller than col 1 (e.g. clipped leading digits on N0), drop col 0
                valid_idxs = [j_c for j_c, v_c in enumerate(eff_n_risk) if v_c is not None]
                if len(valid_idxs) >= 2 and eff_n_risk[valid_idxs[0]] is not None and eff_n_risk[valid_idxs[1]] is not None:
                    if int(eff_n_risk[valid_idxs[0]]) < int(eff_n_risk[valid_idxs[1]]):
                        eff_n_risk[valid_idxs[0]] = None
                        valid_idxs = valid_idxs[1:]
                if valid_idxs:
                    first_t = float(eff_r_times[valid_idxs[0]])
                    arm_t_span = max(float(np.max(arm.times)) - float(state.start_time), 1e-6)
                    rt_steps = [b - a for a, b in zip(eff_r_times, eff_r_times[1:]) if (b - a) > 1e-6]
                    min_rt_step = float(np.min(rt_steps)) if rt_steps else arm_t_span
                    # Starting N(0) MUST sit right at start_time (never mistake the 2nd risk-table timepoint for N0!)
                    start_tol = min(0.05 * arm_t_span, 0.30 * min_rt_step)
                    if first_t <= float(state.start_time) + max(start_tol, 1e-6):
                        has_valid_rt = True
                    elif n_hint is not None:
                        # Risk table missed t=0, but legend/user supplied N0 -> anchor t=start_time with n_hint!
                        eff_r_times = [float(state.start_time)] + [eff_r_times[j_c] for j_c in valid_idxs]
                        eff_n_risk = [int(n_hint)] + [eff_n_risk[j_c] for j_c in valid_idxs]
                        has_valid_rt = True
                        new_s4_warnings.append(
                            f"Arm '{lbl}': anchored missing t={state.start_time:g} risk-table count with N={n_hint}."
                        )
                    else:
                        new_s4_warnings.append(
                            f"Arm '{lbl}': risk table missing starting N near t={state.start_time:g} "
                            f"(first count at t={first_t:g}) — skipped IPD until N is confirmed."
                        )
            r_times = eff_r_times
            n_risk_row = eff_n_risk

            if not has_valid_rt and n_hint is None:
                # Per design spec: NEVER fabricate a fake N=100 or treat a late t>0 count as N(0)!
                skipped_ipd_arms.append(lbl)
                continue

            eff_n_init = int(n_risk_row[0]) if (has_valid_rt and n_risk_row and n_risk_row[0] is not None) else (n_hint or 0)
            if eff_n_init > 50_000_000:
                new_s4_warnings.append(
                    f"Arm '{lbl}': implausible starting N={eff_n_init:,} (>50M, likely merged OCR counts) — skipped IPD until N is confirmed."
                )
                skipped_ipd_arms.append(lbl)
                continue

            if not has_valid_rt and n_hint is not None:
                new_s4_warnings.append(
                    f"Arm '{lbl}': reconstructed IPD from starting N={n_hint} only (no risk table — censoring inferred from ticks/uniform)."
                )

            use_ct = arm.censor_times if (state.use_censoring_ticks and len(arm.censor_times) > 0) else None
            use_cs = arm.censor_scores if (state.use_censoring_ticks and len(arm.censor_scores) > 0) else None

            eff_ct_s4 = _effective_curve_type(state)
            c_res = reconstruct_ipd_constrained(
                times=arm.times,
                survival=arm.values,
                risk_times=r_times if has_valid_rt else None,
                n_risk=n_risk_row if has_valid_rt else None,
                censor_times=use_ct,
                censor_scores=use_cs,
                interval_events=iv_row,
                aux_counts=aux_row,
                aux_kind=aux_kind_use,
                n_init_fallback=n_hint,
                arm_id=arm.arm_id,
                arm_label=lbl,
                curve_type=eff_ct_s4,
                y_scale=y_scale,
                start_time=state.start_time,
            )
            state.arm_results_constrained.append(c_res)
            c_dfs.append(c_res.ipd)

            if run_ensemble and eff_n_init > 250_000:
                new_s4_warnings.append(
                    f"Arm '{lbl}': skipped 25-draw IPD ensemble for large cohort (N={eff_n_init:,} > 250,000) to avoid excessive runtime/RAM."
                )
            elif run_ensemble:
                ens = reconstruct_ipd_ensemble(
                    times=arm.times,
                    survival=arm.values,
                    risk_times=r_times if has_valid_rt else None,
                    n_risk=n_risk_row if has_valid_rt else None,
                    censor_times=use_ct,
                    censor_scores=use_cs,
                    interval_events=iv_row,
                    aux_counts=aux_row,
                    aux_kind=aux_kind_use,
                    n_init_fallback=n_hint,
                    arm_id=arm.arm_id,
                    arm_label=lbl,
                    curve_type=eff_ct_s4,
                    y_scale=y_scale,
                    start_time=state.start_time,
                    n_samples=ensemble_samples,
                    landmark_times=eff_landmarks,
                    rmst_tau=shared_curve_tau,
                )
                state.ensemble_results[arm.arm_id] = ens

            if compare_guyot:
                # Guyot expects concrete integer counts; drop None redacted columns
                g_rt = None
                g_nr = None
                if has_valid_rt and r_times is not None and n_risk_row is not None:
                    pairs = [(rt, int(nr)) for rt, nr in zip(r_times, n_risk_row) if nr is not None]
                    if pairs:
                        g_rt = [p[0] for p in pairs]
                        g_nr = [p[1] for p in pairs]
                g_res = reconstruct_ipd_guyot(
                    times=arm.times,
                    survival=arm.values,
                    risk_times=g_rt,
                    n_risk=g_nr,
                    censor_times=use_ct,
                    n_init_fallback=n_hint,
                    arm_id=arm.arm_id,
                    arm_label=lbl,
                    curve_type=eff_ct_s4,
                    y_scale=y_scale,
                    start_time=state.start_time,
                )
                state.arm_results_guyot.append(g_res)
                g_dfs.append(g_res.ipd)

        if skipped_ipd_arms:
            new_s4_warnings.append(
                f"Skipped IPD reconstruction for arm(s) {skipped_ipd_arms}: neither risk table nor starting N found. "
                "Digitized curves & direct summaries are available; enter N per arm to run Stage 4 IPD."
            )

        state._stage4_warnings = new_s4_warnings
        for w in new_s4_warnings:
            if w not in state.warnings:
                state.warnings.append(w)

        if c_dfs:
            state.ipd_constrained = pd.concat(c_dfs, ignore_index=True)
            avail_ids = sorted(int(v) for v in state.ipd_constrained["arm_id"].unique())
            if ref_arm_id is not None and int(ref_arm_id) in avail_ids:
                ref_id = int(ref_arm_id)
            else:
                # Default to lowest arm_id that has >= 1 event so a flat 0-event arm doesn't separate all pairwise HRs
                ev_counts = state.ipd_constrained.groupby("arm_id")["status"].sum().to_dict()
                non_zero = [aid for aid in avail_ids if int(ev_counts.get(aid, 0)) > 0]
                ref_id = non_zero[0] if non_zero else avail_ids[0]
            state.arm_summaries, state.pairwise_comparisons = compute_study_summary(
                state.ipd_constrained,
                landmark_times=eff_landmarks,
                ref_arm_id=ref_id,
                start_time=state.start_time,
            )
            if state.ensemble_results and ref_id in state.ensemble_results:
                state.ensemble_pairwise_hrs = [
                    compute_ensemble_pairwise_hr(state.ensemble_results[ref_id], state.ensemble_results[cid])
                    for cid in avail_ids
                    if cid != ref_id and cid in state.ensemble_results
                ]
        if g_dfs:
            state.ipd_guyot = pd.concat(g_dfs, ignore_index=True)

        self._refresh_needs_review(state, skipped_ipd_arms=skipped_ipd_arms)

    def recompute_from_edits(
        self,
        state: DigitizationState,
        x_ticks_obs: Optional[list[TickObservation]] = None,
        y_ticks_obs: Optional[list[TickObservation]] = None,
        risk_table: Optional[ParsedRiskTable] = None,
        arm_to_risk_row: Optional[dict[int, Optional[int]]] = None,
        arm_labels: Optional[dict[int, str]] = None,
        n_init_overrides: Optional[dict[int, int]] = None,
        curve_type: Optional[Literal["survival", "cuminc"]] = None,
        start_time: Optional[float] = None,
        use_censoring_ticks: Optional[bool] = None,
        add_seed_click_px: Optional[tuple[float, float]] = None,
        fix_arm_id: Optional[int] = None,
        guide_pins_px: Optional[Sequence[tuple[float, float]]] = None,
        pin_mode: Literal["viterbi_snap", "manual_patch"] = "viterbi_snap",
        drop_arm_ids: Optional[Sequence[int]] = None,
        ref_arm_id: Optional[int] = None,
        compare_guyot: bool = False,
        run_ensemble: bool = False,
        ensemble_samples: int = 25,
        landmark_times: Optional[list[float]] = None,
    ) -> DigitizationState:
        """Incrementally apply user edits and re-run ONLY affected downstream steps (<1s for math edits!)."""
        dropped_any = False
        if drop_arm_ids:
            drop_set = {int(aid) for aid in drop_arm_ids}
            prev_n = len(state.extracted_arms)
            state.extracted_arms = [a for a in state.extracted_arms if a.arm_id not in drop_set]
            for aid in drop_set:
                state.n_init_overrides.pop(aid, None)
            dropped_any = len(state.extracted_arms) != prev_n
        recalibrated = False
        if x_ticks_obs is not None:
            state.x_ticks_obs = x_ticks_obs
            recalibrated = True
        if y_ticks_obs is not None:
            state.y_ticks_obs = y_ticks_obs
            recalibrated = True
        if recalibrated:
            prev_is_cumhaz = bool(getattr(state.calibration, "is_cumhaz", False)) if state.calibration is not None else False
            state.calibration = calibrate_axes(state.x_ticks_obs, state.y_ticks_obs)
            state.calibration.is_cumhaz = prev_is_cumhaz
            if state.calibration.x_residual_px <= 2.5 and state.calibration.y_residual_px <= 2.5:
                state.warnings = [w for w in state.warnings if "calibrat" not in w.lower()]
            # Re-project all existing pixel curves through the updated calibration cleanly
            for arm in state.extracted_arms:
                if arm.steps_px:
                    xs = np.array([p[0] for p in arm.steps_px], dtype=np.float64)
                    ys = np.array([p[1] for p in arm.steps_px], dtype=np.float64)
                    arm.times, arm.values = state.calibration.px_to_data(xs, ys)
                if arm.censor_px:
                    cxs = np.array([p[0] for p in arm.censor_px], dtype=np.float64)
                    cys = np.array([p[1] for p in arm.censor_px], dtype=np.float64)
                    ct, _ = state.calibration.px_to_data(cxs, cys)
                    exp_t = []
                    counts = arm.censor_counts if len(arm.censor_counts) == len(ct) else [1] * len(ct)
                    for tv, cnt in zip(ct.tolist(), counts):
                        exp_t.extend([tv] * max(1, int(cnt)))
                    arm.censor_times = np.asarray(exp_t, dtype=np.float64)

        curve_type_changed = curve_type is not None and curve_type != state.curve_type
        if curve_type is not None:
            state.curve_type = curve_type
        if use_censoring_ticks is not None:
            state.use_censoring_ticks = bool(use_censoring_ticks)
        if curve_type_changed and state.calibration is not None:
            # Re-decode any cached Stage 3 curves under the new monotonicity direction (survival vs cuminc)!
            panel_box_ct = state.layout.plot_panel if state.layout is not None else None
            if panel_box_ct is not None:
                panel_rgb_ct, crop_x0_ct, crop_y0_ct = crop_panel_for_stage3(state.image, panel_box_ct)
            else:
                panel_rgb_ct = np.asarray(state.image.convert("RGB"), dtype=np.uint8)
                crop_x0_ct, crop_y0_ct = 0, 0
            for idx_a, arm in enumerate(state.extracted_arms):
                if arm.stage3_raw is not None:
                    raw_use = dict(arm.stage3_raw)
                    if "censor_hm_prob" not in raw_use:
                        raw_use["censor_hm_prob"] = np.zeros_like(raw_use["col_y_prob"], dtype=np.float32)
                    redec = self._decode_stage3_output(
                        out=raw_use,
                        panel_rgb=panel_rgb_ct,
                        crop_x0=crop_x0_ct,
                        crop_y0=crop_y0_ct,
                        calib=state.calibration,
                        curve_type=state.curve_type,
                        arm_id=arm.arm_id,
                        label=arm.label,
                        color_rgb=arm.color_rgb,
                        prompt_source=arm.prompt_source,
                        swatch_box=arm.swatch_box,
                        seed_xy=arm.seed_xy_panel,
                    )
                    redec.n_init_hint = arm.n_init_hint
                    state.extracted_arms[idx_a] = redec
        if start_time is not None:
            state.start_time = float(start_time)
        if risk_table is not None:
            state.risk_table = risk_table
        if n_init_overrides is not None:
            state.n_init_overrides.update(n_init_overrides)

        # Preserve existing arm -> risk-row assignments before modifying a curve in place
        existing_row_map: dict[int, Optional[int]] = {m.arm_id: m.risk_row_idx for m in state.arm_matches}

        # Unified curve fixing / pin-guided snapping / direct segment patching / new-arm seeding
        eff_pins: list[tuple[float, float]] = (
            [(float(p[0]), float(p[1])) for p in guide_pins_px]
            if guide_pins_px
            else ([(float(add_seed_click_px[0]), float(add_seed_click_px[1]))] if add_seed_click_px is not None else [])
        )
        added_new_arm = False
        fixed_existing_arm = False
        if eff_pins and state.calibration is not None:
            target_idx = (
                next((i for i, a in enumerate(state.extracted_arms) if a.arm_id == int(fix_arm_id)), None)
                if fix_arm_id is not None
                else None
            )

            if pin_mode == "manual_patch" and target_idx is not None:
                # Instant (<0.1s) monotonic segment splice leaving outside segments 100% untouched
                orig_arm = state.extracted_arms[target_idx]
                patched_steps = patch_curve_segment_px(
                    orig_arm.steps_px,
                    eff_pins,
                    curve_type=state.curve_type,
                )
                orig_arm.steps_px = patched_steps
                if patched_steps:
                    xs_p = np.array([p[0] for p in patched_steps], dtype=np.float64)
                    ys_p = np.array([p[1] for p in patched_steps], dtype=np.float64)
                    orig_arm.times, orig_arm.values = state.calibration.px_to_data(xs_p, ys_p)
                # Keep censoring x-times intact and re-snap any censoring y inside the patched window
                if orig_arm.censor_px and patched_steps:
                    px_min = min(p[0] for p in eff_pins)
                    px_max = max(p[0] for p in eff_pins)
                    new_cpx: list[tuple[float, float]] = []
                    for cx, cy in orig_arm.censor_px:
                        if px_min <= cx <= px_max:
                            y_snap = eval_step_curve_y_at_x(patched_steps, cx)
                            new_cpx.append((cx, float(y_snap) if y_snap is not None else cy))
                        else:
                            new_cpx.append((cx, cy))
                    orig_arm.censor_px = new_cpx
                orig_arm.prompt_source = "user_patch"
                fixed_existing_arm = True
            else:
                # Pin-constrained Stage 3 Pass-2 + monotonic Viterbi re-decode (works for both fix-in-place & add-new!)
                panel_box = (
                    state.layout.plot_panel
                    if state.layout is not None
                    else (state.vector_extraction.plot_panel if state.vector_extraction is not None else None)
                )
                if panel_box is not None:
                    panel_rgb, crop_x0, crop_y0 = crop_panel_for_stage3(state.image, panel_box)
                    orig_h, orig_w = panel_rgb.shape[:2]
                    dec_w = float(self.stage3.img_width)
                    dec_h = float(self.stage3.img_height)
                    pins_dec = [
                        (
                            (px - crop_x0) * (dec_w / float(max(1, orig_w))),
                            (py - crop_y0) * (dec_h / float(max(1, orig_h))),
                        )
                        for px, py in eff_pins
                    ]

                    if target_idx is not None:
                        orig_arm = state.extracted_arms[target_idx]
                        # Choose the pin where the current curve deviated most (or extended past end) as Stage 3 seed!
                        def _pin_deviation(pin_img: tuple[float, float]) -> float:
                            px, py = pin_img
                            if not orig_arm.steps_px:
                                return 1e6
                            max_x = max(pt[0] for pt in orig_arm.steps_px)
                            min_x = min(pt[0] for pt in orig_arm.steps_px)
                            if px > max_x + 4.0 or px < min_x - 4.0:
                                return 1e5 + abs(px - max_x)
                            y_cur = eval_step_curve_y_at_x(orig_arm.steps_px, px)
                            return abs(py - y_cur) if y_cur is not None else 1e5

                        best_pin_i = int(np.argmax([_pin_deviation(p) for p in eff_pins]))
                        seed_dec = pins_dec[best_pin_i]
                        out_new = self.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=seed_dec)
                        out_use = (
                            _blend_stage3_outputs_near_pins(orig_arm.stage3_raw, out_new, pins_dec)
                            if orig_arm.stage3_raw is not None
                            else out_new
                        )
                        updated = self._decode_stage3_output(
                            out=out_use,
                            panel_rgb=panel_rgb,
                            crop_x0=crop_x0,
                            crop_y0=crop_y0,
                            calib=state.calibration,
                            curve_type=state.curve_type,
                            arm_id=orig_arm.arm_id,
                            label=orig_arm.label,
                            color_rgb=orig_arm.color_rgb,
                            prompt_source="user_click",
                            swatch_box=orig_arm.swatch_box,
                            seed_xy=seed_dec,
                            guide_pins=pins_dec,
                        )
                        updated.n_init_hint = orig_arm.n_init_hint
                        state.extracted_arms[target_idx] = updated
                        fixed_existing_arm = True
                    else:
                        # Brand-new arm: seed at median-x pin & guide Viterbi through all pins
                        sorted_by_x = sorted(pins_dec, key=lambda p: p[0])
                        seed_dec = sorted_by_x[len(sorted_by_x) // 2]
                        out_new = self.stage3.run(panel_rgb, swatch_rgb=None, seed_xy=seed_dec)
                        new_id = max((a.arm_id for a in state.extracted_arms), default=-1) + 1
                        new_arm = self._decode_stage3_output(
                            out=out_new,
                            panel_rgb=panel_rgb,
                            crop_x0=crop_x0,
                            crop_y0=crop_y0,
                            calib=state.calibration,
                            curve_type=state.curve_type,
                            arm_id=new_id,
                            label=f"Arm {new_id + 1}",
                            color_rgb=(40, 120, 180),
                            prompt_source="user_click",
                            seed_xy=seed_dec,
                            guide_pins=pins_dec,
                        )
                        state.extracted_arms.append(new_arm)
                        added_new_arm = True

        if arm_labels is not None:
            for arm in state.extracted_arms:
                if arm.arm_id in arm_labels:
                    arm.label = arm_labels[arm.arm_id]
                    arm.n_init_hint = extract_n_from_label(arm.label)

        if (
            arm_to_risk_row is not None
            or risk_table is not None
            or added_new_arm
            or fixed_existing_arm
            or arm_labels is not None
            or dropped_any
            or curve_type_changed
        ):
            y_scale = state.calibration.y_scale if state.calibration is not None else "proportion"
            # When fixing an existing arm in place, preserve its prior risk-table row assignment unless explicitly remapped!
            eff_manual_map = arm_to_risk_row
            if eff_manual_map is None and fixed_existing_arm and risk_table is None and existing_row_map:
                eff_manual_map = existing_row_map
            state.arm_matches = match_arms_to_risk_table(
                state.extracted_arms,
                state.risk_table,
                curve_type=state.curve_type,
                y_scale=y_scale,
                start_time=state.start_time,
                manual_mapping=eff_manual_map,
            )
            if state._match_warnings:
                prior_mw = set(state._match_warnings)
                state.warnings = [w for w in state.warnings if w not in prior_mw]
            new_mw = [
                f"Low-confidence arm-to-risk-row match for '{m.arm_label}' -> '{m.risk_row_label}' ({m.match_reason}) — please confirm."
                for m in state.arm_matches
                if m.needs_review
            ]
            state._match_warnings = new_mw
            for w in new_mw:
                if w not in state.warnings:
                    state.warnings.append(w)

        self.run_stage4(
            state,
            compare_guyot=compare_guyot,
            run_ensemble=run_ensemble,
            ensemble_samples=ensemble_samples,
            landmark_times=landmark_times,
            ref_arm_id=ref_arm_id,
        )
        return state


def render_qc_overlay(
    state: DigitizationState,
    show_digitized: bool = True,
    show_reconstructed: bool = True,
    show_panel_box: bool = True,
    show_censor_marks: bool = True,
) -> Image.Image:
    """Render closed-loop QC overlay re-plotting digitized & reconstructed IPD curves over the original figure.

    Canvas geometry (figsize, dpi, limits, title, margins) stays strictly identical across all layer
    toggles so toggling layers on/off in the UI performs an exact pixel-locked A/B comparison.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_arr = np.asarray(state.image.convert("RGB"))
    h, w = img_arr.shape[:2]
    fig, ax = plt.subplots(figsize=(max(7.0, w / 120.0), max(5.0, h / 120.0)), dpi=140)
    ax.imshow(img_arr)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    palette = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#7B2CBF", "#264653"]
    refit_styles = ["--", "-.", ":", (0, (5, 2, 1, 2)), (0, (3, 1, 1, 1)), "--"]
    if show_panel_box and state.layout is not None:
        p = state.layout.plot_panel
        ax.add_patch(
            plt.Rectangle((p.x1, p.y1), p.width, p.height, fill=False, edgecolor="#00B4D8", linewidth=1.2, linestyle=":")
        )

    match_by_arm = {m.arm_id: m for m in state.arm_matches}
    color_by_arm_id: dict[int, str] = {}
    style_by_arm_id: dict[int, object] = {}

    # Plot digitized step curves + censoring ticks using matched display labels
    for idx, arm in enumerate(state.extracted_arms):
        col = palette[idx % len(palette)]
        color_by_arm_id[arm.arm_id] = col
        style_by_arm_id[arm.arm_id] = refit_styles[idx % len(refit_styles)]
        m = match_by_arm.get(arm.arm_id)
        disp_lbl = m.arm_label if m is not None else arm.label
        if show_digitized and arm.steps_px:
            xs = [pt[0] for pt in arm.steps_px]
            ys = [pt[1] for pt in arm.steps_px]
            ax.step(xs, ys, where="post", color=col, linewidth=2.6, alpha=0.65, label=f"Digitized: {disp_lbl}")
        if show_digitized and show_censor_marks and arm.censor_px:
            cxs = [pt[0] for pt in arm.censor_px]
            cys = [pt[1] for pt in arm.censor_px]
            ax.scatter(cxs, cys, marker="+", s=34, color=col, linewidths=1.2, zorder=5)

    # Overlay Reconstructed IPD Kaplan-Meier curves in matching arm colours with distinct dashed/dash-dot styles!
    if show_reconstructed and state.calibration is not None and state.arm_results_constrained:
        y_scale = state.calibration.y_scale
        for idx, res in enumerate(state.arm_results_constrained):
            km = fit_kaplan_meier(res.ipd["time"].to_numpy(), res.ipd["status"].to_numpy(), start_time=state.start_time)
            kt = km["times"]
            ks = km["survival"]
            eff_ct = _effective_curve_type(state)
            if eff_ct == "cumhaz":
                ky = -np.log(np.clip(ks, 1e-12, 1.0))
            elif eff_ct == "cuminc":
                ky = 1.0 - ks
            else:
                ky = ks
            ky = ky * y_scale_divisor(y_scale)
            px_x, px_y = state.calibration.data_to_px(kt, ky)
            arm_col = color_by_arm_id.get(res.arm_id, palette[idx % len(palette)])
            arm_ls = style_by_arm_id.get(res.arm_id, refit_styles[idx % len(refit_styles)])
            ax.step(px_x, px_y, where="post", color="white", linewidth=2.4, linestyle="-", alpha=0.55, zorder=6)
            ax.step(
                px_x,
                px_y,
                where="post",
                color=arm_col,
                linewidth=1.5,
                linestyle=arm_ls,
                alpha=0.98,
                zorder=7,
                label=f"Reconstructed IPD: {res.arm_label} (MAE={res.km_mae:.4f})",
            )

    status_tag = "NEEDS REVIEW" if state.needs_review else "OK"
    title = f"KMDigitize QC [{state.source_kind} | {state.curve_type} | {status_tag}]"
    ax.set_title(title, fontsize=10, pad=6)
    handles, _labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.8)

    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf, mode="RGB")


def export_outputs(state: DigitizationState, out_dir: Path | str) -> dict[str, Path]:
    """Export digitized curves, R/Stata-ready IPD CSV, summary stats JSON/CSVs, and QC overlay PNG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # 1. Digitized step curves CSV
    curve_rows: list[dict[str, object]] = []
    match_by_arm = {m.arm_id: m for m in state.arm_matches}
    for arm in state.extracted_arms:
        m = match_by_arm.get(arm.arm_id)
        lbl = m.arm_label if m is not None else arm.label
        for idx in range(len(arm.times)):
            px_x, px_y = arm.steps_px[idx] if idx < len(arm.steps_px) else (float("nan"), float("nan"))
            curve_rows.append(
                {
                    "arm_id": arm.arm_id,
                    "arm_label": lbl,
                    "time": float(arm.times[idx]),
                    "value": float(arm.values[idx]),
                    "pixel_x": px_x,
                    "pixel_y": px_y,
                }
            )
    curves_path = out / "curves.csv"
    pd.DataFrame(curve_rows).to_csv(curves_path, index=False)
    written["curves_csv"] = curves_path

    # 2. Reconstructed IPD CSV (directly ready for R survival::survfit, Stata stset, or Python lifelines)
    # For mega-cohorts (> 200,000 rows, e.g. national EHR studies), export an exact grouped-weight CSV
    # (`ipd_weighted.csv`, ~20 KB) plus gzip-compressed row-level `ipd.csv.gz` (~4 MB vs >200 MB uncompressed).
    _LARGE_IPD_ROWS = 200_000
    if state.ipd_constrained is not None:
        if len(state.ipd_constrained) > _LARGE_IPD_ROWS:
            ipd_gz_path = out / "ipd.csv.gz"
            state.ipd_constrained.to_csv(ipd_gz_path, index=False, compression="gzip")
            written["ipd_csv_gz"] = ipd_gz_path
            grp_cols = [c for c in ("arm_id", "arm_label", "time", "status") if c in state.ipd_constrained.columns]
            weighted_df = (
                state.ipd_constrained.groupby(grp_cols, sort=True, dropna=False)
                .size()
                .reset_index(name="weight")
            )
            ipd_w_path = out / "ipd_weighted.csv"
            weighted_df.to_csv(ipd_w_path, index=False)
            written["ipd_weighted_csv"] = ipd_w_path
        else:
            ipd_path = out / "ipd.csv"
            state.ipd_constrained.to_csv(ipd_path, index=False)
            written["ipd_csv"] = ipd_path
    if state.ipd_guyot is not None:
        if len(state.ipd_guyot) > _LARGE_IPD_ROWS:
            ipd_g_path = out / "ipd_guyot.csv.gz"
            state.ipd_guyot.to_csv(ipd_g_path, index=False, compression="gzip")
            written["ipd_guyot_csv_gz"] = ipd_g_path
        else:
            ipd_g_path = out / "ipd_guyot.csv"
            state.ipd_guyot.to_csv(ipd_g_path, index=False)
            written["ipd_guyot_csv"] = ipd_g_path

    # 3. Summary stats (arms CSV, pairwise CSV, full structured JSON)
    is_cuminc = state.curve_type == "cuminc"
    lm_prefix = "F" if is_cuminc else "S"
    arm_rows: list[dict[str, object]] = []
    arm_json_rows: list[dict[str, object]] = []
    for st in state.arm_summaries:
        row: dict[str, object] = {
            "arm_id": st.arm_id,
            "arm_label": st.arm_label,
            "n": st.n,
            "events": st.events,
            "censored": st.censored,
            "median": st.median,
            "median_ci_lower": st.median_ci_lower,
            "median_ci_upper": st.median_ci_upper,
            "rmst": st.rmst,
            "rmst_tau": st.rmst_tau,
        }
        lm_json: dict[str, dict[str, float]] = {}
        for lt, (sv, ci_lo, ci_hi) in sorted(st.landmarks.items()):
            val_out = (1.0 - sv) if is_cuminc else sv
            lo_out = (1.0 - ci_hi) if is_cuminc else ci_lo
            hi_out = (1.0 - ci_lo) if is_cuminc else ci_hi
            row[f"landmark_{lm_prefix}_{lt:g}"] = val_out
            row[f"landmark_{lm_prefix}_{lt:g}_ci_lower"] = lo_out
            row[f"landmark_{lm_prefix}_{lt:g}_ci_upper"] = hi_out
            lm_json[f"{lt:g}"] = {"estimate": val_out, "ci_lower": lo_out, "ci_upper": hi_out}

        ens = state.ensemble_results.get(st.arm_id)
        if ens is not None:
            row["ens_median_p05"] = ens.median_p05
            row["ens_median_p50"] = ens.median_p50
            row["ens_median_p95"] = ens.median_p95
            row["ens_rmst_p05"] = ens.rmst_p05
            row["ens_rmst_p50"] = ens.rmst_p50
            row["ens_rmst_p95"] = ens.rmst_p95
        arm_rows.append(row)
        jrow = dict(row)
        jrow["landmarks"] = lm_json
        if ens is not None and ens.landmark_intervals:
            jrow["ens_landmark_intervals"] = {
                f"{lt:g}": {
                    "p05": (1.0 - p95) if is_cuminc else p05,
                    "p50": (1.0 - p50) if is_cuminc else p50,
                    "p95": (1.0 - p05) if is_cuminc else p95,
                }
                for lt, (p05, p50, p95) in sorted(ens.landmark_intervals.items())
            }
        arm_json_rows.append(jrow)
    if arm_rows:
        arms_csv = out / "summary_arms.csv"
        pd.DataFrame(arm_rows).to_csv(arms_csv, index=False)
        written["summary_arms_csv"] = arms_csv

    ens_hr_by_pair = {
        (e.ref_arm_label, e.comp_arm_label): e for e in state.ensemble_pairwise_hrs
    }
    pw_rows: list[dict[str, object]] = []
    for c in state.pairwise_comparisons:
        prow: dict[str, object] = {
            "ref_arm_id": c.ref_arm_id,
            "ref_arm_label": c.ref_arm_label,
            "comp_arm_id": c.comp_arm_id,
            "comp_arm_label": c.comp_arm_label,
            "hazard_ratio": c.hazard_ratio,
            "hr_ci_lower": c.hr_ci_lower,
            "hr_ci_upper": c.hr_ci_upper,
            "cox_p_value": c.cox_p_value,
            "cox_converged": c.cox_converged,
            "logrank_chi2": c.logrank_chi2,
            "logrank_p_value": c.logrank_p_value,
        }
        ehr = ens_hr_by_pair.get((c.ref_arm_label, c.comp_arm_label))
        if ehr is not None:
            prow["ens_hr_p05"] = ehr.hr_p05
            prow["ens_hr_p50"] = ehr.hr_p50
            prow["ens_hr_p95"] = ehr.hr_p95
            prow["ens_log_hr_std"] = ehr.log_hr_std
        pw_rows.append(prow)
    if pw_rows:
        pw_csv = out / "summary_pairwise.csv"
        pd.DataFrame(pw_rows).to_csv(pw_csv, index=False)
        written["summary_pairwise_csv"] = pw_csv

    summary_payload = {
        "source_path": str(state.source_path) if state.source_path is not None else None,
        "source_kind": state.source_kind,
        "curve_type": state.curve_type,
        "effective_curve_type": _effective_curve_type(state),
        "start_time": state.start_time,
        "deskew_angle_deg": state.deskew_angle_deg,
        "needs_review": state.needs_review,
        "warnings": state.warnings,
        "calibration": (
            {
                "y_scale": state.calibration.y_scale,
                "x_residual_px": state.calibration.x_residual_px,
                "y_residual_px": state.calibration.y_residual_px,
                "x_inliers": state.calibration.x_inliers,
                "y_inliers": state.calibration.y_inliers,
                "is_cumhaz": bool(getattr(state.calibration, "is_cumhaz", False)),
                "is_fallback": bool(state.calibration.is_fallback),
            }
            if state.calibration is not None
            else None
        ),
        "risk_table": (
            {
                "timepoints": [float(t) for t in state.risk_table.timepoints],
                "rows": [
                    {
                        "label": str(lbl),
                        "counts": [int(c) if c is not None else None for c in row],
                    }
                    for lbl, row in zip(state.risk_table.row_labels, state.risk_table.n_risk_matrix)
                ],
            }
            if state.risk_table is not None and state.risk_table.n_risk_matrix
            else None
        ),
        "arm_matches": [
            {
                "arm_id": m.arm_id,
                "arm_label": m.arm_label,
                "risk_row_idx": m.risk_row_idx,
                "risk_row_label": m.risk_row_label,
                "match_confidence": m.match_confidence,
                "match_reason": m.match_reason,
                "needs_review": m.needs_review,
            }
            for m in state.arm_matches
        ],
        "direct_curve_summaries": [
            {
                "arm_id": ds.arm_id,
                "arm_label": ds.arm_label,
                "median": ds.median,
                "rmst": ds.rmst,
                "rmst_tau": ds.rmst_tau,
                "landmarks": {
                    f"{k:g}": ((1.0 - v) if is_cuminc else v) for k, v in ds.landmarks.items()
                },
            }
            for ds in state.direct_curve_summaries
        ],
        "arm_summaries": arm_json_rows,
        "pairwise_comparisons": pw_rows,
        "ensemble_pairwise_hrs": [
            {
                "ref_arm_label": e.ref_arm_label,
                "comp_arm_label": e.comp_arm_label,
                "hr_p05": e.hr_p05,
                "hr_p50": e.hr_p50,
                "hr_p95": e.hr_p95,
                "log_hr_std": e.log_hr_std,
            }
            for e in state.ensemble_pairwise_hrs
        ],
    }
    summary_json = out / "summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    written["summary_json"] = summary_json

    # 4. Closed-loop visual QC overlay PNG
    qc_path = out / "qc_overlay.png"
    render_qc_overlay(state).save(qc_path)
    written["qc_overlay_png"] = qc_path
    return written
