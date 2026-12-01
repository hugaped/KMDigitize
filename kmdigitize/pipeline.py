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
    calibrate_axes,
    detect_y_scale_from_title,
    parse_tick_number,
    y_scale_divisor,
)
from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, ParsedRiskTable, parse_risk_table_tokens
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
    r"event[\s-]?free|cumulative\s+incidence|probability|proportion|percent)",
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


def _match_traced_arms_to_legend(
    arms: list[ExtractedArm],
    image: Image.Image,
    swatches: list[BBox],
    legend_tokens: list[OCRToken],
    max_color_dist: float = 80.0,
    min_color_margin: float = 18.0,
) -> None:
    """Attach legend labels, (n=...) hints, and swatch boxes to Pass-1 traced arms by stroke colour.

    Only assigns a label when the colour match is confident and distinguishable from other
    legend swatches (so monochrome/greyscale plots never receive bogus colour-matched labels).
    """
    if not arms or not swatches:
        return
    sw_labels = _extract_legend_labels_for_swatches(swatches, legend_tokens)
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
        ac = np.asarray(arm.color_rgb, dtype=np.float64)
        for j, sc in enumerate(sw_colors):
            dist[i, j] = float(np.linalg.norm(ac - np.asarray(sc, dtype=np.float64)))

    r_ind, c_ind = linear_sum_assignment(dist)
    for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
        d_best = float(dist[ri, ci])
        alts = [float(dist[ri, k]) for k in range(n_s) if k != ci]
        margin = (min(alts) - d_best) if alts else 999.0
        if d_best <= max_color_dist and (margin >= min_color_margin or (n_a == 1 and n_s == 1)):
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

    # Combined score: strong weight on text similarity when available + statistical drop consistency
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
        # Margin against second-best alternative row for this arm
        alt_scores = [float(score_mat[i, k]) for k in range(n_rows) if k != j]
        margin = float(score_mat[i, j] - max(alt_scores)) if alt_scores else 1.0

        if t_sim >= 0.65:
            conf = float(np.clip(0.75 + 0.25 * t_sim, 0.0, 1.0))
            reason = f"text_match ({t_sim:.2f})"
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


def compute_direct_curve_summary(
    arm: ExtractedArm,
    curve_type: Literal["survival", "cuminc"] = "survival",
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
            _sub_w = _yink.shape[1]
            # Mask out pure outward horizontal tick-mark columns near right edge (any column within
            # rightmost 28 px whose ink consists solely of thin horizontal strokes <= 5 px tall)
            _col_text = _yink.any(axis=0).copy()
            for _ci in range(max(0, _sub_w - 28), _sub_w):
                if _col_text[_ci]:
                    _vruns = _find_1d_runs(_yink[:, _ci], bridge_gap=0)
                    if _vruns and max(b - a + 1 for a, b in _vruns) <= 5:
                        _col_text[_ci] = False
            _bgap = max(3, min(6, int(round(0.005 * w))))
            _xruns = _find_1d_runs(_col_text, bridge_gap=_bgap)
            # Also drop any trailing right-edge run whose vertical ink blobs are all thin tick dashes (<= 5 px)
            while _xruns:
                _ra, _rb = _xruns[-1]
                _rv = _find_1d_runs(_yink[:, _ra : _rb + 1].any(axis=1), bridge_gap=0)
                _rmax_h = max((b - a + 1 for a, b in _rv), default=0)
                if _rmax_h <= 5 and _rb >= _sub_w - 30:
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

        def _read_strip_by_ink_valleys(axis: Literal["x", "y"]) -> list[OCRToken]:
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
                if int(ink.sum()) < 8:
                    return []
                y_bands = _find_1d_runs(ink.sum(axis=1) > 0, bridge_gap=1)
                max_lbl_h = max(38, int(round(0.09 * h)))
                blob_boxes = []
                for r0, r1 in y_bands[:24]:
                    bh = r1 - r0 + 1
                    if bh < 5 or bh > max_lbl_h:
                        continue
                    x_clusters = _find_1d_runs(ink[r0 : r1 + 1, :].any(axis=0), bridge_gap=max(6, int(round(0.6 * bh))))
                    if not x_clusters:
                        continue
                    # Drop any tiny outward tick-mark cluster at the right edge (height <= 4 px) so we don't OCR '-' instead of the digit!
                    if len(x_clusters) >= 2:
                        non_tick_clusters = []
                        for _c0, _c1 in x_clusters:
                            _ys_cl = np.where(ink[r0 : r1 + 1, _c0 : _c1 + 1].any(axis=1))[0]
                            _cl_h = int(_ys_cl.max() - _ys_cl.min() + 1) if len(_ys_cl) else 0
                            if not (_c1 >= sub.shape[1] - 10 and _cl_h <= min(5, max(2, int(0.45 * bh)))):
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
                for cbox, (txt, conf) in zip(blob_boxes, _call_read_cells(blob_boxes, rotate_deg=0.0, strip_edge_band="right")):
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
                    + ([_pair_ticks_with_ocr([], x_valley_toks, axis="x")] if len(ref_x) >= 2 else [])
                ):
                    sc = _score_tick_obs(cand, "x")
                    if sc > best_x_score:
                        best_x, best_x_score = cand, sc
        if best_x_score[0] < x_target or best_x_score[2] < -1.5:
            x_tokens = self.ocr.read_crop(state.image, x_box)
            for cand in (
                [_pair_ticks_with_ocr(ref_x, x_tokens, axis="x")]
                + ([_pair_ticks_with_ocr([], x_tokens, axis="x")] if len(ref_x) >= 2 else [])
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
            y_valley_toks = _read_strip_by_ink_valleys("y")
            if y_valley_toks:
                for cand in (
                    [_pair_ticks_with_ocr(ref_y, y_valley_toks, axis="y")]
                    + ([_pair_ticks_with_ocr([], y_valley_toks, axis="y")] if len(ref_y) >= 2 else [])
                ):
                    sc = _score_tick_obs(cand, "y")
                    if sc > best_y_score:
                        best_y, best_y_score = cand, sc
        if best_y_score[0] < y_target or best_y_score[2] < -1.5:
            y_tokens = self.ocr.read_crop(state.image, y_box)
            for cand in (
                [_pair_ticks_with_ocr(ref_y, y_tokens, axis="y")]
                + ([_pair_ticks_with_ocr([], y_tokens, axis="y")] if len(ref_y) >= 2 else [])
            ):
                sc = _score_tick_obs(cand, "y")
                if sc > best_y_score:
                    best_y, best_y_score = cand, sc
        state.y_ticks_obs = best_y

        if len(state.x_ticks_obs) >= 2 and len(state.y_ticks_obs) >= 2:
            state.calibration = calibrate_axes(state.x_ticks_obs, state.y_ticks_obs)
            state.warnings.extend(state.calibration.warnings)
            # Detect 'per 1,000' / 'per 10,000' / 'per 100,000' Y-axis rate scales from Y-axis title text
            # when tick values exceeded 1.5 without explicit '%' signs.
            # Use fast ink-band + batched CRNN (~0.3s) instead of 3x DBNet read_crop (~13s)!
            if state.calibration.y_scale == "percent" and not any(o.has_percent for o in state.y_ticks_obs):
                try:
                    title_texts: list[str] = []
                    if has_read_cell:
                        vert_boxes: list[BBox] = []
                        horiz_boxes: list[BBox] = []
                        # 1. Left margin vertical/horizontal title bands left of Y-spine
                        lx2 = max(16, min(w, int(np.floor(spine.y_spine_x - 4.0))))
                        ly1 = max(0, int(np.floor(panel.y1 - 24.0)))
                        ly2 = min(h, int(np.ceil(panel.y2 + 24.0)))
                        if lx2 >= 16 and ly2 - ly1 >= 30:
                            lsub = img_rgb[ly1:ly2, 0:lx2].astype(np.float32)
                            lbg = np.median(lsub.reshape(-1, 3), axis=0)
                            link = np.linalg.norm(lsub - lbg[None, None, :], axis=2) > 28.0
                            x_cols = _find_1d_runs(link.sum(axis=0) > 0, bridge_gap=5)
                            # Keep leftmost column bands (exclude rightmost tick column if >= 2 bands exist)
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
                        # 2. Top-left header above panel (JAMA/Lancet horizontal Y-axis titles like 'per 1,000 Women')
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
                        if horiz_boxes and detect_y_scale_from_title(" ".join(title_texts)) is None:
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
                    per_n_scale = detect_y_scale_from_title(" ".join(title_texts))
                    if per_n_scale is not None:
                        state.calibration.y_scale = per_n_scale
                except Exception:
                    pass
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
            # Conservative fallback calibration so UI/user can still inspect & edit ticks instead of crashing
            state.needs_review = True
            state.warnings.append(
                f"Insufficient axis ticks paired (x={len(state.x_ticks_obs)}, y={len(state.y_ticks_obs)}) — "
                "using fallback pixel calibration; manual axis review required."
            )
            x_sl = 1.0 / max(panel.width, 1.0)
            y_sl = -1.0 / max(panel.height, 1.0)
            state.calibration = AxisCalibration(
                x_slope=x_sl,
                x_intercept=-x_sl * panel.x1,
                y_slope=y_sl,
                y_intercept=1.0 - y_sl * panel.y1,
                x_residual_px=99.0,
                y_residual_px=99.0,
                y_scale="proportion",
                x_inliers=0,
                y_inliers=0,
                warnings=["Fallback uncalibrated axes"],
            )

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
            if ref_x and state.calibration is not None and state.calibration.x_residual_px < 10.0:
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
                # Drop spurious negative/pre-origin ticks far left of start_time and deduplicate identical snapped times
                dt_cands = [b - a for a, b in zip(raw_vs, raw_vs[1:]) if (b - a) > 1e-6]
                min_step_t = float(np.min(dt_cands)) if dt_cands else 1.0
                clean_pairs: list[tuple[float, float]] = []
                for px_v, tv in zip(tick_xs, raw_vs):
                    if tv < state.start_time - 0.35 * max(min_step_t, 1.0):
                        continue
                    if clean_pairs and abs(tv - clean_pairs[-1][1]) <= 1e-4:
                        continue
                    clean_pairs.append((px_v, tv))
                # Fill missing interior ticks on a uniform step grid (e.g. [0, 24, 36, 48] -> insert 12!)
                if len(clean_pairs) >= 3:
                    step_diffs = [clean_pairs[i + 1][1] - clean_pairs[i][1] for i in range(len(clean_pairs) - 1)]
                    base_dt = float(np.min([d for d in step_diffs if d > 1e-6])) if any(d > 1e-6 for d in step_diffs) else 0.0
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
            else:
                rt_tick_xs = [o.px for o in state.x_ticks_obs]
                rt_tick_vs = [float(o.parsed_value) for o in state.x_ticks_obs if o.parsed_value is not None]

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
            if has_read_cell and len(eff_txs) >= 2:
                rt_tokens, eff_txs, eff_tvs = self._read_risk_table_cells(
                    state.image,
                    eff_rt_box,
                    eff_txs,
                    panel.x1,
                    orig_y2=rt_box.y2 if not is_fallback_rt_box else None,
                    calibration=state.calibration if (state.calibration and state.calibration.x_residual_px < 5.0) else None,
                    tick_vs=eff_tvs,
                )
                if rt_tokens:
                    parsed_rt = parse_risk_table_tokens(
                        rt_tokens,
                        tick_x_positions=eff_txs,
                        tick_values=eff_tvs,
                        panel_left_x=panel.x1,
                    )
            # Fall back to standard DBNet read_crop whenever cell segmentation yielded 0 numeric rows
            if not is_fallback_rt_box and (parsed_rt is None or not parsed_rt.n_risk_matrix):
                rt_tokens_fb = self.ocr.read_crop(state.image, eff_rt_box)
                parsed_rt = parse_risk_table_tokens(
                    rt_tokens_fb,
                    tick_x_positions=rt_tick_xs,
                    tick_values=rt_tick_vs,
                    panel_left_x=panel.x1,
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
                    state.layout.risk_table_box = eff_rt_box
                    state.risk_table = parsed_rt
                    state.warnings.extend(state.risk_table.warnings)
                    if any("review manually" in w or "check OCR" in w for w in state.risk_table.warnings):
                        state.needs_review = True
            elif parsed_rt is not None:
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
        # Mask out tall vertical table gridlines (>55% of table height dark) so boxed tables split cleanly into rows!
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

        # Prune any distant page-caption/footer bands far below the original Stage 1 rt_box.y2
        med_bh = float(np.median([r1 - r0 for r0, r1 in raw_bands]))
        max_row_gap = max(120.0, 8.0 * med_bh)
        bands: list[tuple[int, int]] = [raw_bands[0]]
        for r0, r1 in raw_bands[1:]:
            prev_r1 = bands[-1][1]
            if orig_y2 is not None and (y1 + r0) > orig_y2 + 6.0 and (r0 - prev_r1) > max_row_gap:
                break
            bands.append((r0, r1))

        # Check whether the printed risk table has a denser uniform column grid than the X-axis ticks
        # (e.g., 1-month risk table printed under 3-month X-ticks — standard in Lancet/NEJM/JCO!).
        col_bounds: Optional[list[tuple[float, float]]] = None
        if calibration is not None and len(eff_tick_xs) >= 3 and len(bands) >= 2:
            # Restrict vertical projection strictly to the numeric data bands (skipping top header if present)
            data_mask = np.zeros(sub.shape[0], dtype=bool)
            for r0, r1 in bands:
                data_mask[r0:r1] = True
            num_sub_ink = ink_no_vlines[data_mask, num_c0:num_c1]
            if num_sub_ink.size > 0:
                c_has = num_sub_ink.any(axis=0)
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
                    v_dx = float(np.median(np.diff(v_centers)))
                    if v_dx > 4.0 and (dx / v_dx) >= 1.6:
                        # Map each dense column center through clean X calibration and snap near-integers cleanly
                        vt_arr, _ = calibration.px_to_data(np.asarray(v_centers, dtype=np.float64), np.zeros(len(v_centers)))
                        v_tick_vs = [
                            float(round(tv)) if abs(tv - round(tv)) < 0.15 * max(1.0, abs(tv)) else round(float(tv), 3)
                            for tv in vt_arr.tolist()
                        ]
                        # Ensure dense columns are strictly increasing in time (not split digits of wide '171 (0)' cells!)
                        if all(b > a - 1e-6 for a, b in zip(v_tick_vs, v_tick_vs[1:])) and len(set(v_tick_vs)) >= int(0.8 * len(v_tick_vs)):
                            eff_tick_xs = v_centers
                            eff_tick_vs = v_tick_vs
                            dx = v_dx
                            half_col = max(5.0, 0.48 * v_dx)
                            col_bounds = [
                                (float(max(x1, x1 + num_c0 + a - 2)), float(min(x2, x1 + num_c0 + b + 2)))
                                for a, b in v_runs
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

        def _batch_cells(boxes: list[BBox]) -> list[tuple[str, float]]:
            if not boxes:
                return []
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
                            # Bridge tight intra-number digit/comma spacing (<= 0.30*bh), split across label-to-N0 gap!
                            c_bridge = max(3, int(round(0.30 * bh_row)))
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
                                best_a, best_b = min(c_runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - tx_rel))
                                # Only tighten left edge if there really was text to the left of the N0 cluster
                                if best_a > 0:
                                    cx1 = float(max(x1, x1 + rel_c1 + best_a - 2))
                                    row_col0_left = cx1 - 2.0
                                    # Keep parenthetical '(0)' immediately to the right of N0 intact
                                    cx2 = max(cx2, float(min(x2, x1 + rel_c1 + best_b + 3)))
                    if c_i == 0 and row_col0_left is None and lbl_x2 > x1 + 10.0 and tx - lbl_x2 >= 8.0:
                        cx1 = max(cx1, lbl_x2 + 1.0)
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
        for cbox, (txt, conf) in zip(pending_num_boxes, _batch_cells(pending_num_boxes)):
            if txt:
                tokens.append(OCRToken(text=txt, box=cbox, confidence=float(conf)))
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
        panel_rgb, crop_x0, crop_y0 = crop_panel_for_stage3(state.image, state.layout.plot_panel)
        state.panel_crop_offset = (crop_x0, crop_y0)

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
            y50_panel = _detect_horizontal_50pct_ref_line(panel_rgb, crop_y0, state.calibration)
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
            _match_traced_arms_to_legend(arms, state.image, swatches, legend_tokens)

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
            curve_type=state.curve_type,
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
                    curve_type=state.curve_type,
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
                    curve_type=state.curve_type,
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
                # 2-sided monotonicity sanitizer:
                # - Single truncated-digit dip (prev >= next > cur, e.g. 4564 -> 433 -> 3572): drop cur!
                # - Concatenated-digit spike (cur > prev * 2.2 and (last or cur > next)): drop cur!
                v_idx = [j_c for j_c, v_c in enumerate(eff_n_risk) if v_c is not None]
                for pos_k in range(1, len(v_idx) - 1):
                    jp, jc, jn = v_idx[pos_k - 1], v_idx[pos_k], v_idx[pos_k + 1]
                    vp, vc, vn = eff_n_risk[jp], eff_n_risk[jc], eff_n_risk[jn]
                    if vp is not None and vc is not None and vn is not None:
                        if vp >= vn and vc < vn and (vn - vc) > max(5, int(0.15 * vn)):
                            eff_n_risk[jc] = None
                            new_s4_warnings.append(
                                f"Arm '{lbl}': ignored single-cell risk-table dip ({vp} -> {vc} -> {vn} at t={eff_r_times[jc]:g})."
                            )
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

            if not has_valid_rt and n_hint is not None:
                new_s4_warnings.append(
                    f"Arm '{lbl}': reconstructed IPD from starting N={n_hint} only (no risk table — censoring inferred from ticks/uniform)."
                )

            use_ct = arm.censor_times if (state.use_censoring_ticks and len(arm.censor_times) > 0) else None
            use_cs = arm.censor_scores if (state.use_censoring_ticks and len(arm.censor_scores) > 0) else None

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
                curve_type=state.curve_type,
                y_scale=y_scale,
                start_time=state.start_time,
            )
            state.arm_results_constrained.append(c_res)
            c_dfs.append(c_res.ipd)

            if run_ensemble:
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
                    curve_type=state.curve_type,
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
                    curve_type=state.curve_type,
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
            state.calibration = calibrate_axes(state.x_ticks_obs, state.y_ticks_obs)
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
            ky = (1.0 - ks) if state.curve_type == "cuminc" else ks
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
    if state.ipd_constrained is not None:
        ipd_path = out / "ipd.csv"
        state.ipd_constrained.to_csv(ipd_path, index=False)
        written["ipd_csv"] = ipd_path
    if state.ipd_guyot is not None:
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
