"""Exact Vector PDF Kaplan-Meier extractor (skips ML entirely on vector journal figures).

Reads vector drawing paths and text spans from a PDF page (via PyMuPDF / fitz when
available) and directly recovers:
- Exact axis spines and major tick coordinates
- Exact step-function (t, S) coordinates per treatment arm grouped by (color, dash)
- Exact censoring tick times along each curve
- Aligned risk-table counts

All geometry logic lives in `extract_km_from_primitives(...)` with zero PyMuPDF
dependency so it can be unit-tested deterministically anywhere.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from kmdigitize.ml.stage2_ocr.calibration import (
    AxisCalibration,
    TickObservation,
    calibrate_axes,
    detect_cumhaz_from_title,
    detect_y_scale_from_title,
    parse_tick_number,
    y_scale_divisor,
)
from kmdigitize.schema import BBox


@dataclass
class VectorSegment:
    """Normalized straight stroke segment in PDF page coordinates (top-left origin)."""

    x0: float
    y0: float
    x1: float
    y1: float
    color: tuple[float, float, float] = (0.0, 0.0, 0.0)  # RGB in [0, 1]
    width: float = 1.0
    dashes: str = "solid"

    @property
    def dx(self) -> float:
        return abs(self.x1 - self.x0)

    @property
    def dy(self) -> float:
        return abs(self.y1 - self.y0)

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def is_horizontal(self) -> bool:
        return self.dy <= 0.75 and self.dx > 0.5

    @property
    def is_vertical(self) -> bool:
        return self.dx <= 0.75 and self.dy > 0.5

    @property
    def mid_x(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def mid_y(self) -> float:
        return 0.5 * (self.y0 + self.y1)


@dataclass
class TextSpan:
    """Text token with bounding box in PDF page coordinates (top-left origin)."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    font_size: float = 8.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


@dataclass
class VectorArmResult:
    """Extracted exact step curve and censoring times for one treatment arm."""

    arm_index: int
    label: str
    color_hex: str
    dashes: str
    times: np.ndarray
    survivals: np.ndarray
    censoring_times: np.ndarray
    n_segments: int


@dataclass
class VectorKMExtraction:
    """Complete result of vector PDF KM extraction."""

    is_vector_km: bool
    confidence: float
    curve_type: str = "survival"  # "survival" or "cumulative_incidence"
    calibration: Optional[AxisCalibration] = None
    plot_panel: Optional[BBox] = None
    page_width: Optional[float] = None
    page_height: Optional[float] = None
    x_ticks_obs: list[TickObservation] = field(default_factory=list)
    y_ticks_obs: list[TickObservation] = field(default_factory=list)
    arms: list[VectorArmResult] = field(default_factory=list)
    risk_table_times: list[float] = field(default_factory=list)
    risk_table_rows: list[list[int]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _quantize_color(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return (
        int(round(max(0.0, min(1.0, rgb[0])) * 255 / 12) * 12),
        int(round(max(0.0, min(1.0, rgb[1])) * 255 / 12) * 12),
        int(round(max(0.0, min(1.0, rgb[2])) * 255 / 12) * 12),
    )


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r = int(round(max(0.0, min(1.0, rgb[0])) * 255))
    g = int(round(max(0.0, min(1.0, rgb[1])) * 255))
    b = int(round(max(0.0, min(1.0, rgb[2])) * 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def _is_dark_neutral(rgb: tuple[float, float, float]) -> bool:
    mx, mn = max(rgb), min(rgb)
    return (mx - mn) < 0.15 and mx < 0.45


def _is_light_gray(rgb: tuple[float, float, float]) -> bool:
    mx, mn = max(rgb), min(rgb)
    return (mx - mn) < 0.08 and mn > 0.70


def _detect_axis_frame(
    segments: list[VectorSegment],
    page_width: float,
    page_height: float,
) -> Optional[tuple[VectorSegment, VectorSegment, BBox]]:
    """Find the orthogonal (x_spine, y_spine) L-frame forming the KM plot panel."""
    min_w = max(40.0, 0.20 * page_width)
    min_h = max(30.0, 0.15 * page_height)

    h_cands = [
        s for s in segments
        if s.is_horizontal and s.dx >= min_w and not _is_light_gray(s.color)
    ]
    v_cands = [
        s for s in segments
        if s.is_vertical and s.dy >= min_h and not _is_light_gray(s.color)
    ]
    if not h_cands or not v_cands:
        return None

    best_score = -1.0
    best_pair: Optional[tuple[VectorSegment, VectorSegment]] = None

    for hs in h_cands:
        hx_left, hx_right = min(hs.x0, hs.x1), max(hs.x0, hs.x1)
        hy = hs.mid_y
        for vs in v_cands:
            vy_top, vy_bot = min(vs.y0, vs.y1), max(vs.y0, vs.y1)
            vx = vs.mid_x
            # Allow modest axis offset (e.g. R/SAS detached spines up to 8% of axis length)
            dx_corner = abs(hx_left - vx)
            dy_corner = abs(hy - vy_bot)
            if dx_corner > 0.12 * hs.dx or dy_corner > 0.12 * vs.dy:
                continue
            # Prefer dark neutral spines with large enclosed area and tight corner junction
            dark_bonus = 1.5 if (_is_dark_neutral(hs.color) and _is_dark_neutral(vs.color)) else 1.0
            area = hs.dx * vs.dy
            corner_pen = 1.0 / (1.0 + 0.05 * (dx_corner + dy_corner))
            score = area * dark_bonus * corner_pen
            if score > best_score:
                best_score = score
                best_pair = (hs, vs)

    if best_pair is None:
        return None

    hs, vs = best_pair
    panel = BBox(
        x1=float(min(vs.mid_x, min(hs.x0, hs.x1))),
        y1=float(min(vs.y0, vs.y1)),
        x2=float(max(hs.x0, hs.x1)),
        y2=float(max(hs.mid_y, max(vs.y0, vs.y1))),
    )
    return hs, vs, panel


def _collect_axis_ticks(
    segments: list[VectorSegment],
    text_spans: list[TextSpan],
    hs: VectorSegment,
    vs: VectorSegment,
    panel: BBox,
) -> tuple[list[TickObservation], list[TickObservation]]:
    """Pair vector tick marks (if present) and numeric text spans along x- and y-spines."""
    hx_y = hs.mid_y
    vy_x = vs.mid_x
    pw = max(1.0, panel.width)
    ph = max(1.0, panel.height)

    # Physical tick strokes along x-spine (short vertical segments crossing/touching hx_y)
    x_tick_xs: list[float] = []
    for s in segments:
        if s.is_vertical and 1.5 <= s.dy <= 14.0:
            if (panel.x1 - 5.0) <= s.mid_x <= (panel.x2 + 5.0):
                if min(abs(s.y0 - hx_y), abs(s.y1 - hx_y), abs(s.mid_y - hx_y)) <= 4.0:
                    x_tick_xs.append(s.mid_x)

    # Physical tick strokes along y-spine (short horizontal segments crossing/touching vy_x)
    y_tick_ys: list[float] = []
    for s in segments:
        if s.is_horizontal and 1.5 <= s.dx <= 14.0:
            if (panel.y1 - 5.0) <= s.mid_y <= (panel.y2 + 5.0):
                if min(abs(s.x0 - vy_x), abs(s.x1 - vy_x), abs(s.mid_x - vy_x)) <= 4.0:
                    y_tick_ys.append(s.mid_y)

    # Numeric text labels immediately below x-spine
    x_band_max = max(28.0, 0.14 * ph)
    x_obs: list[TickObservation] = []
    for sp in text_spans:
        if (panel.x1 - 15.0) <= sp.cx <= (panel.x2 + 15.0) and hx_y <= sp.cy <= (hx_y + x_band_max):
            val, has_pct = parse_tick_number(sp.text)
            if val is None:
                continue
            px = sp.cx
            if x_tick_xs:
                nearest = min(x_tick_xs, key=lambda tx: abs(tx - sp.cx))
                if abs(nearest - sp.cx) <= max(10.0, 0.04 * pw):
                    px = nearest
            x_obs.append(TickObservation(px=px, raw_text=sp.text, parsed_value=val, has_percent=has_pct))

    # Numeric text labels immediately left of y-spine
    y_band_max = max(48.0, 0.18 * pw)
    y_obs: list[TickObservation] = []
    for sp in text_spans:
        if (vy_x - y_band_max) <= sp.cx <= vy_x and (panel.y1 - 12.0) <= sp.cy <= (panel.y2 + 12.0):
            val, has_pct = parse_tick_number(sp.text)
            if val is None:
                continue
            px = sp.cy
            if y_tick_ys:
                nearest = min(y_tick_ys, key=lambda ty: abs(ty - sp.cy))
                if abs(nearest - sp.cy) <= max(8.0, 0.04 * ph):
                    px = nearest
            y_obs.append(TickObservation(px=px, raw_text=sp.text, parsed_value=val, has_percent=has_pct))

    return x_obs, y_obs


def _build_step_curve_from_segments(
    arm_segs: list[VectorSegment],
    calib: AxisCalibration,
) -> tuple[np.ndarray, np.ndarray, list[VectorSegment]]:
    """Convert horizontal+vertical curve segments of one arm into exact (t, S) step arrays.

    Returns (times, survivals_0_1, short_censor_candidates).
    """
    # H7: Separate primary thick stroke from thinner outlined CI envelopes sharing the same colour/dashes
    widths = [s.width for s in arm_segs if s.is_horizontal and s.dx > 2.0]
    if widths:
        max_w = float(max(widths))
        min_w = float(min(widths))
        if max_w >= 1.35 * max(min_w, 0.1):
            primary = [s for s in arm_segs if s.width >= 0.80 * max_w]
            if sum(1 for s in primary if s.is_horizontal) >= 2:
                arm_segs = primary

    h_segs = [s for s in arm_segs if s.is_horizontal]
    v_segs = [s for s in arm_segs if s.is_vertical]

    # Identify censoring ticks: short vertical marks touching (centered, upward, or downward) a locally
    # overlapping horizontal plateau without bridging two distinct plateau levels (X-local check, C4 fix).
    h_spans = [(min(s.x0, s.x1), max(s.x0, s.x1), s.mid_y) for s in h_segs]
    censor_candidates: list[VectorSegment] = []
    step_v_segs: list[VectorSegment] = []
    for vs in v_segs:
        y_top, y_bot = min(vs.y0, vs.y1), max(vs.y0, vs.y1)
        vx = vs.mid_x
        local_hy = [hy for xl, xr, hy in h_spans if (xl - 2.0) <= vx <= (xr + 2.0)]
        near_top = any(abs(hy - y_top) <= 1.2 for hy in local_hy)
        near_bot = any(abs(hy - y_bot) <= 1.2 for hy in local_hy)
        near_mid = any(abs(hy - vs.mid_y) <= 1.2 for hy in local_hy)
        touches_one_level = (near_mid or near_top or near_bot) and not (near_top and near_bot)
        if touches_one_level and vs.dy <= 14.0:
            censor_candidates.append(vs)
        else:
            step_v_segs.append(vs)

    if not h_segs:
        return np.array([]), np.array([]), censor_candidates

    # Sort horizontal plateaus left-to-right; drop overlapping secondary CI segments at same x
    h_sorted = sorted(h_segs, key=lambda s: (min(s.x0, s.x1), -s.width, max(s.x0, s.x1)))
    pts_x: list[float] = []
    pts_y: list[float] = []

    for s in h_sorted:
        xl, xr = min(s.x0, s.x1), max(s.x0, s.x1)
        ym = s.mid_y
        if not pts_x:
            pts_x.extend([xl, xr])
            pts_y.extend([ym, ym])
        else:
            # Skip overlapping secondary trace (e.g. outlined CI band) whose span is already covered
            if xr <= pts_x[-1] - 1.5 and abs(ym - pts_y[-1]) > 2.5:
                continue
            # Merge collinear contiguous plateaus (including dashed segments separated by up to 8 pt)
            if abs(ym - pts_y[-1]) <= 0.6 and xl <= pts_x[-1] + 8.0:
                pts_x[-1] = max(pts_x[-1], xr)
            else:
                step_x = xl if xl >= pts_x[-1] - 1.5 else pts_x[-1]
                if step_x > pts_x[-1] + 0.5:
                    pts_x.append(step_x)
                    pts_y.append(pts_y[-1])
                pts_x.extend([step_x, xr])
                pts_y.extend([ym, ym])

    t_arr, y_arr = calib.px_to_data(np.asarray(pts_x), np.asarray(pts_y))
    y_div = y_scale_divisor(calib.y_scale)
    if y_div > 1.0:
        y_arr = y_arr / y_div
    if getattr(calib, "is_cumhaz", False):
        y_arr = np.maximum(y_arr, 0.0)
    else:
        y_arr = np.clip(y_arr, 0.0, 1.0)
    return t_arr, y_arr, censor_candidates


def _extract_risk_table(
    text_spans: list[TextSpan],
    calib: AxisCalibration,
    panel: BBox,
) -> tuple[list[float], list[list[int]]]:
    """Recover integer number-at-risk rows located below the x-axis label band."""
    y_start = panel.y2 + max(24.0, 0.10 * panel.height)
    below = [
        sp for sp in text_spans
        if sp.cy > y_start and (panel.x1 - 20.0) <= sp.cx <= (panel.x2 + 20.0)
    ]
    int_spans: list[tuple[TextSpan, int]] = []
    for sp in below:
        s = sp.text.strip().replace(",", "")
        if s.isdigit():
            int_spans.append((sp, int(s)))

    if len(int_spans) < 2:
        return [], []

    # Cluster integer spans into horizontal rows by y-center
    int_spans.sort(key=lambda item: item[0].cy)
    rows_raw: list[list[tuple[TextSpan, int]]] = []
    for item in int_spans:
        if not rows_raw or abs(item[0].cy - rows_raw[-1][0][0].cy) > 8.0:
            rows_raw.append([item])
        else:
            rows_raw[-1].append(item)

    # Keep rows with >= 2 aligned columns
    valid_rows = [sorted(r, key=lambda it: it[0].cx) for r in rows_raw if len(r) >= 2]
    if not valid_rows:
        return [], []

    # Determine canonical time columns from the first row
    ref_xs = np.array([it[0].cx for it in valid_rows[0]], dtype=np.float64)
    times_raw, _ = calib.px_to_data(ref_xs, np.zeros_like(ref_xs))
    risk_times = [round(float(t), 4) for t in times_raw]

    aligned_rows: list[list[int]] = []
    for row in valid_rows:
        if len(row) == len(ref_xs):
            aligned_rows.append([it[1] for it in row])

    return risk_times, aligned_rows


def extract_km_from_primitives(
    segments: list[VectorSegment],
    text_spans: list[TextSpan],
    page_width: float,
    page_height: float,
) -> VectorKMExtraction:
    """Pure-Python exact vector KM extraction from normalized segments and text spans."""
    warnings: list[str] = []
    frame = _detect_axis_frame(segments, page_width, page_height)
    if frame is None:
        return VectorKMExtraction(
            is_vector_km=False,
            confidence=0.0,
            warnings=["No orthogonal vector axis frame detected; route to raster ML pipeline."],
        )

    hs, vs, panel = frame
    x_obs, y_obs = _collect_axis_ticks(segments, text_spans, hs, vs, panel)
    if len(x_obs) < 2 or len(y_obs) < 2:
        return VectorKMExtraction(
            is_vector_km=False,
            confidence=0.0,
            plot_panel=panel,
            warnings=[f"Insufficient vector axis tick labels (x={len(x_obs)}, y={len(y_obs)})."],
        )

    try:
        calib = calibrate_axes(x_obs, y_obs)
    except ValueError as exc:
        return VectorKMExtraction(
            is_vector_km=False,
            confidence=0.0,
            plot_panel=panel,
            warnings=[f"Vector axis calibration failed: {exc}"],
        )

    # C4 guardrail: reject RANSAC fallback or wrong-sign slopes instead of accepting them at 0.999 confidence!
    has_ransac_fb = any("RANSAC fallback" in w for w in calib.warnings)
    if calib.is_fallback or has_ransac_fb or calib.x_slope <= 0.0 or calib.y_slope >= 0.0:
        return VectorKMExtraction(
            is_vector_km=False,
            confidence=0.0,
            calibration=calib,
            plot_panel=panel,
            warnings=[
                "Vector axis calibration hit fallback or invalid slope sign; route to raster ML pipeline."
            ]
            + list(calib.warnings),
        )

    # Check Y-axis title spans (left of y-spine or above panel) for Nelson-Aalen cumhaz or per-N rate scales (C4)
    y_title_spans = [
        sp.text
        for sp in text_spans
        if (sp.cx <= vs.mid_x + 4.0 and (panel.y1 - 24.0) <= sp.cy <= (panel.y2 + 12.0))
        or (sp.cy <= panel.y1 + 6.0 and sp.cx <= panel.x1 + 0.65 * panel.width)
    ]
    joined_y_title = " ".join(y_title_spans)
    y_vals_in = [
        float(o.parsed_value)
        for o, ok in zip(y_obs, calib.y_inlier_mask)
        if ok and o.parsed_value is not None
    ]
    max_y_in = max(y_vals_in) if y_vals_in else 1.0
    if detect_cumhaz_from_title(joined_y_title):
        calib.is_cumhaz = True
        if calib.y_scale == "percent" and max_y_in <= 5.0:
            calib.y_scale = "proportion"
    elif calib.y_scale == "percent":
        per_n = detect_y_scale_from_title(joined_y_title)
        if per_n is not None:
            calib.y_scale = per_n

    # Collect interior axis-aligned segments belonging to curves / censoring marks
    margin = 2.0
    pw, ph = panel.width, panel.height
    interior_by_style: dict[tuple[tuple[int, int, int], str], list[VectorSegment]] = defaultdict(list)

    for s in segments:
        if s is hs or s is vs:
            continue
        if not (s.is_horizontal or s.is_vertical):
            continue
        # Must lie inside plot panel
        if not (
            (panel.x1 - margin) <= s.mid_x <= (panel.x2 + margin)
            and (panel.y1 - margin) <= s.mid_y <= (panel.y2 + margin)
        ):
            continue
        # Skip border spines (hugging panel edges closely and spanning > 80% of panel)
        if s.is_horizontal and s.dx > 0.80 * pw and (abs(s.mid_y - panel.y1) <= 2.5 or abs(s.mid_y - panel.y2) <= 2.5):
            continue
        if s.is_vertical and s.dy > 0.80 * ph and (abs(s.mid_x - panel.x1) <= 2.5 or abs(s.mid_x - panel.x2) <= 2.5):
            continue
        # Skip light gray gridlines
        if _is_light_gray(s.color) and (s.dx > 0.50 * pw or s.dy > 0.50 * ph):
            continue
        # Skip physical tick strokes sitting on spines
        if s.is_vertical and s.dy <= 14.0 and abs(s.mid_y - hs.mid_y) <= 6.0:
            continue
        if s.is_horizontal and s.dx <= 14.0 and abs(s.mid_x - vs.mid_x) <= 6.0:
            continue

        key = (_quantize_color(s.color), s.dashes)
        interior_by_style[key].append(s)

    arms: list[VectorArmResult] = []
    for key, arm_segs in interior_by_style.items():
        # Filter out legend swatches / tiny clutter (< 2 horizontal plateaus and short total horizontal span)
        total_h_span = sum(s.dx for s in arm_segs if s.is_horizontal)
        if total_h_span < 0.25 * pw:
            continue
        times, survs, censor_segs = _build_step_curve_from_segments(arm_segs, calib)
        if len(times) < 2:
            continue
        c_times = np.array([], dtype=np.float64)
        if censor_segs:
            cx_arr = np.array([cs.mid_x for cs in censor_segs], dtype=np.float64)
            ct, _ = calib.px_to_data(cx_arr, np.zeros_like(cx_arr))
            c_times = np.sort(ct[(ct >= times.min() - 1e-6) & (ct <= times.max() + 1e-6)])

        rep_color = arm_segs[0].color
        arms.append(
            VectorArmResult(
                arm_index=len(arms),
                label=f"Arm {len(arms) + 1}",
                color_hex=_rgb_to_hex(rep_color),
                dashes=key[1],
                times=times,
                survivals=survs,
                censoring_times=c_times,
                n_segments=len(arm_segs),
            )
        )

    if not arms:
        return VectorKMExtraction(
            is_vector_km=False,
            confidence=0.0,
            calibration=calib,
            plot_panel=panel,
            warnings=["Detected vector axes but no interior step curves; route to raster ML pipeline."],
        )

    # Infer curve direction from average initial vs final y (uses Stage 4 'cuminc' contract!)
    mean_start = float(np.mean([a.survivals[0] for a in arms]))
    mean_end = float(np.mean([a.survivals[-1] for a in arms]))
    if getattr(calib, "is_cumhaz", False):
        curve_type = "cuminc"
    else:
        curve_type = "cuminc" if (mean_start < 0.25 and mean_end >= mean_start) else "survival"

    risk_times, risk_rows = _extract_risk_table(text_spans, calib, panel)

    axis_err = max(calib.x_residual_px, calib.y_residual_px)
    conf = float(np.clip(1.0 - 0.15 * axis_err, 0.5, 0.999)) if axis_err <= 2.0 else 0.4
    warnings.extend(calib.warnings)

    return VectorKMExtraction(
        is_vector_km=True,
        confidence=conf,
        curve_type=curve_type,
        calibration=calib,
        plot_panel=panel,
        page_width=float(page_width),
        page_height=float(page_height),
        x_ticks_obs=x_obs,
        y_ticks_obs=y_obs,
        arms=arms,
        risk_table_times=risk_times,
        risk_table_rows=risk_rows,
        warnings=warnings,
    )


def _pdf_page_to_primitives(pdf_path: Path, page_index: int = 0) -> tuple[list[VectorSegment], list[TextSpan], float, float]:
    """Extract normalized VectorSegments and TextSpans from a PDF page using PyMuPDF."""
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("PyMuPDF (`pip install pymupdf`) is required to read PDF files directly.") from exc

    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_index]
        pw, ph = float(page.rect.width), float(page.rect.height)

        segments: list[VectorSegment] = []
        for d in page.get_drawings():
            color = d.get("color")
            fill = d.get("fill")
            # Accept stroked drawings OR thin filled strokes/rects (some PDF exporters stroke curves as thin filled rects)
            raw_col = color if color is not None else fill
            if raw_col is None:
                continue
            rgb = tuple(float(c) for c in raw_col[:3]) if len(raw_col) >= 3 else (float(raw_col[0]),) * 3
            width = float(d.get("width") or 1.0)
            dashes_raw = str(d.get("dashes") or "").strip()
            # Normalize dash pattern by stripping trailing phase offset (e.g. "[4 2] 1.5" -> "[4 2]") so phase
            # shifts never split a single dashed arm into multiple groups (C4).
            if not dashes_raw or dashes_raw in ("[] 0", "[]"):
                dashes = "solid"
            elif "]" in dashes_raw:
                pattern_part = dashes_raw[: dashes_raw.index("]") + 1].strip()
                dashes = "solid" if pattern_part == "[]" else pattern_part
            else:
                dashes = dashes_raw

            for item in d.get("items", []):
                op = item[0]
                if op == "l" and color is not None:
                    p0, p1 = item[1], item[2]
                    segments.append(VectorSegment(p0.x, p0.y, p1.x, p1.y, rgb, width, dashes))
                elif op == "re":
                    r = item[1]
                    rw, rh = abs(float(r.x1 - r.x0)), abs(float(r.y1 - r.y0))
                    if fill is not None and (rh <= 3.0 and rw > 3.0):
                        # Thin filled (or filled-and-stroked) horizontal stroke
                        ym = 0.5 * (r.y0 + r.y1)
                        segments.append(VectorSegment(r.x0, ym, r.x1, ym, rgb, max(rh, width), dashes))
                    elif fill is not None and (rw <= 3.0 and rh > 3.0):
                        # Thin filled (or filled-and-stroked) vertical stroke
                        xm = 0.5 * (r.x0 + r.x1)
                        segments.append(VectorSegment(xm, r.y0, xm, r.y1, rgb, max(rw, width), dashes))
                    elif color is not None:
                        segments.append(VectorSegment(r.x0, r.y0, r.x1, r.y0, rgb, width, dashes))
                        segments.append(VectorSegment(r.x0, r.y1, r.x1, r.y1, rgb, width, dashes))
                        segments.append(VectorSegment(r.x0, r.y0, r.x0, r.y1, rgb, width, dashes))
                        segments.append(VectorSegment(r.x1, r.y0, r.x1, r.y1, rgb, width, dashes))

        text_spans: list[TextSpan] = []
        td = page.get_text("dict")
        for blk in td.get("blocks", []):
            for line in blk.get("lines", []):
                for sp in line.get("spans", []):
                    txt = str(sp.get("text", "")).strip()
                    if not txt:
                        continue
                    x0, y0, x1, y1 = sp["bbox"]
                    text_spans.append(
                        TextSpan(
                            text=txt,
                            x0=float(x0),
                            y0=float(y0),
                            x1=float(x1),
                            y1=float(y1),
                            font_size=float(sp.get("size", 8.0)),
                        )
                    )
        return segments, text_spans, pw, ph
    finally:
        doc.close()


def extract_km_from_pdf(pdf_path: Path | str, page_index: int = 0) -> VectorKMExtraction:
    """Run exact vector KM extraction on a PDF page (returns is_vector_km=False if raster-only)."""
    segments, text_spans, pw, ph = _pdf_page_to_primitives(Path(pdf_path), page_index=page_index)
    if len(segments) < 6:
        return VectorKMExtraction(
            is_vector_km=False,
            confidence=0.0,
            warnings=["PDF page contains < 6 vector segments (likely raster-only); route to ML pipeline."],
        )
    return extract_km_from_primitives(segments, text_spans, pw, ph)


def is_vector_km_pdf(pdf_path: Path | str, page_index: int = 0) -> bool:
    """Return True if the PDF page contains extractable vector KM geometry."""
    try:
        res = extract_km_from_pdf(pdf_path, page_index=page_index)
        return res.is_vector_km and res.confidence >= 0.65 and len(res.arms) >= 1
    except Exception:
        return False
