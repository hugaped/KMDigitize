"""Core digitization state dataclasses and shared pure helper functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Literal, Optional

import numpy as np
import pandas as pd
from PIL import Image

from kmdigitize.ml.decoding.step_decoder import DecodedArmCurve
from kmdigitize.ml.onnx_runners import Stage1LayoutResult
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, TickObservation, y_scale_divisor
from kmdigitize.ml.stage2_ocr.risk_table import ParsedRiskTable
from kmdigitize.ml.stage2_ocr.spine_refiner import SpineGeometry
from kmdigitize.reconstruction.constrained_ipd import EnsembleIPDResult, PairwiseEnsembleHR
from kmdigitize.reconstruction.guyot import GuyotResult, _prepare_curve
from kmdigitize.reconstruction.stats import (
    ArmSummaryStats,
    PairwiseComparisonStats,
    _first_crossing,
    _km_eval_at,
)
from kmdigitize.schema import BBox
from kmdigitize.vector_pdf.extractor import VectorKMExtraction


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
    review_reasons: list[str] = field(default_factory=list)
    latched_review_reasons: set[str] = field(default_factory=set)
    edit_provenance: list[str] = field(default_factory=list)

    def flag_review(self, reason: str, latch: bool = True) -> None:
        """Record a named review reason and set ``needs_review=True``.

        Latched reasons survive ``refresh_needs_review()`` until explicitly cleared via
        ``clear_review_reason()`` or a targeted user edit that resolves that reason.
        """
        r = str(reason).strip()
        if not r:
            return
        if latch:
            self.latched_review_reasons.add(r)
        if r not in self.review_reasons:
            self.review_reasons.append(r)
        self.needs_review = True

    def clear_review_reason(self, reason: str) -> None:
        """Clear a specific latched review reason after explicit user confirmation/edit."""
        r = str(reason).strip()
        self.latched_review_reasons.discard(r)
        self.review_reasons = [x for x in self.review_reasons if x != r]

    def record_edit(self, action: str) -> None:
        """Append a deduplicated provenance tag describing a user edit applied to this state."""
        a = str(action).strip()
        if a and a not in self.edit_provenance:
            self.edit_provenance.append(a)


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



def _compact_stage3_raw(out: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Store compact float32 copies of the Stage 3 probability heads needed for fast pin-guided re-decoding."""
    keep: dict[str, np.ndarray] = {}
    for k in ("col_y_prob", "exist_prob", "drop_prob", "censor_hm_prob", "censor_dens"):
        if k in out and out[k] is not None:
            keep[k] = np.asarray(out[k], dtype=np.float32).copy()
    return keep

