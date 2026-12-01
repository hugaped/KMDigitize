"""Fast 100% offline scanner for identifying and splitting potential KM plots in PDFs & multi-panel figures.

Combines:
1. Fast PyMuPDF page pre-screening (<2s on a 500-page NICE dossier) finding both embedded raster
   figure pages (including textless scanned PDFs) and vector plot pages while skipping prose/table pages.
2. Stage 1 ONNX layout detection per candidate page (~0.6s/page on CPU) with automatic multi-panel
   splitting: each distinct ``plot_panel`` is paired with its own axes, legend, and risk table, and
   clamped against neighboring panel territories so multi-panel figures (A/B/C) become individual
   magnified crop candidates.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from kmdigitize.ml.onnx_runners import LayoutDetection, LayoutDetectorBackend
from kmdigitize.schema import BBox


_KM_POS_RE = re.compile(
    r"(kaplan[\s\-–]*meier|survival|at\s+risk|no\.?\s*at\s*risk|number\s+at\s+risk|"
    r"cumulative\s+incidence|event[\s\-–]*free|progression[\s\-–]*free|overall\s+survival|"
    r"disease[\s\-–]*free|relapse[\s\-–]*free|hazard\s+ratio|log[\s\-–]*rank|km\s+curve|"
    r"time\s+to\s+|\bpfs\b|\bdfs\b|\befs\b|\brfs\b|\bttdm\b)",
    re.IGNORECASE,
)
_NON_KM_RE = re.compile(
    r"(forest\s+plot|consort|prisma|flow\s*diagram|funnel\s+plot|waterfall\s+plot|swimmer\s+plot)",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(
    r"((?:Figure|Fig\.?)\s*\d+[A-Za-z]?(?:\s*[:.\-–]\s*[^\n]{8,160})?)",
    re.IGNORECASE,
)


@dataclass
class CandidateKMFigure:
    """One detected potential KM plot panel from a PDF page or multi-panel image."""

    candidate_id: int
    page_index: int                                    # 0-indexed PDF page (0 for standalone images)
    panel_index: int                                   # 0-indexed reading-order panel on this page
    n_panels_on_page: int
    crop_box_frac: tuple[float, float, float, float]   # (fx1, fy1, fx2, fy2) in [0, 1]
    panel_confidence: float                            # Stage 1 plot_panel confidence
    km_score: float                                    # Composite likelihood in [0, 1]
    confidence_tier: str                               # "High", "Medium", or "Low"
    has_risk_table: bool
    n_x_ticks: int
    n_y_ticks: int
    is_vector_page: bool
    caption_snippet: str
    thumbnail: Image.Image


def _box_iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, a.width * a.height)
    area_b = max(1e-6, b.width * b.height)
    return inter / max(1e-6, area_a + area_b - inter)


def _containment_frac(inner: BBox, outer: BBox) -> float:
    ix1, iy1 = max(inner.x1, outer.x1), max(inner.y1, outer.y1)
    ix2, iy2 = min(inner.x2, outer.x2), min(inner.y2, outer.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(1e-6, inner.width * inner.height)


def _deduplicate_panels(
    panels: list[LayoutDetection],
    img_w: int,
    img_h: int,
    min_conf: float = 0.35,
) -> list[LayoutDetection]:
    """Filter tiny/spurious plot_panel boxes and suppress nested or heavily overlapping duplicates."""
    img_area = float(max(1, img_w * img_h))
    valid = [
        d
        for d in panels
        if d.confidence >= min_conf
        and d.box.width >= max(55.0, 0.08 * img_w)
        and d.box.height >= max(45.0, 0.07 * img_h)
        and (d.box.width * d.box.height) >= 0.012 * img_area
    ]
    valid.sort(key=lambda d: d.confidence, reverse=True)
    kept: list[LayoutDetection] = []
    for cand in valid:
        is_dup = False
        for ref in kept:
            if (
                _box_iou(cand.box, ref.box) > 0.35
                or _containment_frac(cand.box, ref.box) > 0.65
                or _containment_frac(ref.box, cand.box) > 0.65
            ):
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


def _sort_panels_reading_order(panels: list[LayoutDetection]) -> list[LayoutDetection]:
    """Sort panels top-to-bottom by visual rows, then left-to-right within each row."""
    if len(panels) <= 1:
        return panels
    med_h = float(np.median([p.box.height for p in panels]))
    row_tol = max(25.0, 0.45 * med_h)
    by_y = sorted(panels, key=lambda p: 0.5 * (p.box.y1 + p.box.y2))
    rows: list[list[LayoutDetection]] = []
    for p in by_y:
        cy = 0.5 * (p.box.y1 + p.box.y2)
        if not rows:
            rows.append([p])
        else:
            row_cy = float(np.mean([0.5 * (q.box.y1 + q.box.y2) for q in rows[-1]]))
            if abs(cy - row_cy) <= row_tol:
                rows[-1].append(p)
            else:
                rows.append([p])
    ordered: list[LayoutDetection] = []
    for row in rows:
        row.sort(key=lambda p: p.box.x1)
        ordered.extend(row)
    return ordered


def _open_pymupdf():
    """Import PyMuPDF cleanly without triggering the deprecated ``fitz`` FutureWarning."""
    try:
        import pymupdf  # type: ignore[import-not-found]
        return pymupdf
    except ImportError:
        import fitz as _fitz  # type: ignore[import-not-found]
        return _fitz


def _extract_caption_snippet(page_text: str) -> str:
    """Pull a concise single-line figure caption snippet (e.g. 'Figure 9: CheckMate-816 EFS') from page text."""
    if not page_text:
        return ""
    clean_lines = [re.sub(r"\s+", " ", ln).strip() for ln in page_text.splitlines() if ln.strip()]
    joined = "\n".join(clean_lines)
    matches = list(_CAPTION_RE.finditer(joined))
    if matches:
        # Prefer a caption containing a KM keyword if multiple figure refs appear on the page
        for m in matches:
            cand = re.sub(r"\s+", " ", m.group(1)).strip()
            if _KM_POS_RE.search(cand):
                return cand[:110] + ("…" if len(cand) > 110 else "")
        cand = re.sub(r"\s+", " ", matches[0].group(1)).strip()
        return cand[:110] + ("…" if len(cand) > 110 else "")
    for ln in clean_lines:
        if _KM_POS_RE.search(ln) and 12 <= len(ln) <= 140:
            return ln[:110] + ("…" if len(ln) > 110 else "")
    return ""


def _refine_panel_x_bounds(
    panels: list[LayoutDetection],
    dets: list[LayoutDetection],
) -> list[BBox]:
    """Trim slight horizontal overshoots when Stage 1's ``plot_panel`` leaks into an adjacent panel.

    Uses each panel's own ``x_axis_region`` when available so neighbor territory splitting starts from
    accurate panel edges even on tightly packed 3-panel figures.
    """
    x_axes = [d.box for d in dets if d.cls_name == "x_axis_region"]
    refined: list[BBox] = []
    for i, pd in enumerate(panels):
        p = pd.box
        pw, ph = max(p.width, 1.0), max(p.height, 1.0)
        x1, y1, x2, y2 = p.x1, p.y1, p.x2, p.y2

        # Check if p.x2 overlaps a panel strictly to its right (by center)
        cx_p = 0.5 * (p.x1 + p.x2)
        right_neighbors = [
            q.box
            for j, q in enumerate(panels)
            if j != i
            and 0.5 * (q.box.x1 + q.box.x2) > cx_p
            and (min(p.y2, q.box.y2) - max(p.y1, q.box.y1)) > 0.25 * min(ph, max(q.box.height, 1.0))
        ]
        if right_neighbors:
            nearest_rx1 = min(ob.x1 for ob in right_neighbors)
            if x2 > nearest_rx1 - 4.0:
                # Look for an x_axis_region anchored near p.x1 and ending cleanly before nearest_rx1
                matching_xa = [
                    xa
                    for xa in x_axes
                    if abs(xa.x1 - p.x1) <= max(28.0, 0.20 * pw)
                    and abs(0.5 * (xa.y1 + xa.y2) - p.y2) <= max(45.0, 0.28 * ph)
                    and xa.x2 < nearest_rx1
                    and xa.width >= 0.45 * pw
                ]
                if matching_xa:
                    x2 = min(x2, max(xa.x2 for xa in matching_xa))
                else:
                    x2 = min(x2, max(x1 + 20.0, nearest_rx1 - 8.0))
        refined.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2))
    return refined


def _compute_panel_territory(
    panel_idx: int,
    refined_panels: list[BBox],
    dets: list[LayoutDetection],
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Compute clean, non-overlapping territory bounds ``(lim_x1, lim_y1, lim_x2, lim_y2)`` around a panel.

    Respects right-side external legends (e.g. SPSS/SAS) and left-side y-axis labels/titles of adjacent
    panels by splitting the actual whitespace between neighboring panels' outer features.
    """
    panel = refined_panels[panel_idx]
    lim_x1, lim_y1 = 0.0, 0.0
    lim_x2, lim_y2 = float(img_w), float(img_h)
    pw, ph = max(panel.width, 1.0), max(panel.height, 1.0)
    cx_p = 0.5 * (panel.x1 + panel.x2)
    cy_p = 0.5 * (panel.y1 + panel.y2)

    y_axes_all = [d.box for d in dets if d.cls_name == "y_axis_region"]
    legends_all = [d.box for d in dets if d.cls_name == "legend_box"]

    def _left_feature_edge(b: BBox) -> float:
        bw, bh = max(b.width, 1.0), max(b.height, 1.0)
        left = b.x1
        for ya in y_axes_all:
            v_ov = min(b.y2, ya.y2) - max(b.y1, ya.y1)
            if v_ov > 0.30 * min(bh, max(ya.height, 1.0)) and b.x1 - 0.30 * bw <= ya.x2 <= b.x1 + 0.15 * bw:
                left = min(left, ya.x1)
        # Reserve room for rotated y-axis title just left of tick labels
        return left - max(8.0, 0.05 * bw)

    def _right_feature_edge(b: BBox, neighbor_left_x: float) -> float:
        bw, bh = max(b.width, 1.0), max(b.height, 1.0)
        right = b.x2
        gap = max(0.0, neighbor_left_x - b.x2)
        if gap > 12.0:
            for lg in legends_all:
                v_ov = min(b.y2, lg.y2) - max(b.y1, lg.y1)
                if (
                    v_ov > 0.10 * min(bh, max(lg.height, 1.0))
                    and lg.x1 >= b.x2 - 10.0
                    and lg.x2 <= neighbor_left_x - 4.0
                    and (lg.x1 - b.x2) <= 0.35 * bw
                ):
                    right = max(right, lg.x2 + 4.0)
        return right

    for j, ob in enumerate(refined_panels):
        if j == panel_idx:
            continue
        ob_w, ob_h = max(ob.width, 1.0), max(ob.height, 1.0)
        cx_ob = 0.5 * (ob.x1 + ob.x2)
        cy_ob = 0.5 * (ob.y1 + ob.y2)

        # Horizontal neighbors (same visual row)
        v_ov = min(panel.y2, ob.y2) - max(panel.y1, ob.y1)
        if v_ov > 0.25 * min(ph, ob_h):
            if cx_ob < cx_p:
                # Neighbor to the left -> split whitespace between neighbor's right edge (+legend) and our y-axis
                my_left = _left_feature_edge(panel)
                ob_right = _right_feature_edge(ob, my_left)
                if ob_right < my_left:
                    split_x = 0.5 * (ob_right + my_left)
                else:
                    split_x = max(ob.x2, min(panel.x1, 0.5 * (ob.x2 + panel.x1)))
                lim_x1 = max(lim_x1, split_x)
            elif cx_ob > cx_p:
                # Neighbor to the right -> split whitespace between our right edge (+legend) and neighbor's y-axis
                ob_left = _left_feature_edge(ob)
                my_right = _right_feature_edge(panel, ob_left)
                if my_right < ob_left:
                    split_x = 0.5 * (my_right + ob_left)
                else:
                    split_x = min(ob.x1, max(panel.x2, 0.5 * (panel.x2 + ob.x1)))
                lim_x2 = min(lim_x2, split_x)

        # Vertical neighbors (same visual column)
        h_ov = min(panel.x2, ob.x2) - max(panel.x1, ob.x1)
        if h_ov > 0.25 * min(pw, ob_w):
            if cy_ob < cy_p:
                # Neighbor above -> leave room for neighbor's risk table, stop cleanly above our title
                gap = max(0.0, panel.y1 - ob.y2)
                lim_y1 = max(lim_y1, panel.y1 - min(0.28 * ph, 0.35 * gap))
            elif cy_ob > cy_p:
                # Neighbor below -> allow room for our x-axis & risk table, stop above neighbor's title
                gap = max(0.0, ob.y1 - panel.y2)
                lim_y2 = min(lim_y2, ob.y1 - min(0.22 * ob_h, 0.28 * gap))

    return (lim_x1, lim_y1, lim_x2, lim_y2)


def detect_panel_candidates_on_image(
    img: Image.Image,
    stage1_detector: LayoutDetectorBackend,
    page_index: int = 0,
    page_text: str = "",
    is_vector_page: bool = False,
    min_panel_conf: float = 0.35,
    min_km_score: float = 0.32,
    start_candidate_id: int = 0,
    thumb_max_width: int = 440,
) -> list[CandidateKMFigure]:
    """Run Stage 1 on one image/PDF page and split every distinct KM panel into its own crop candidate."""
    rgb = img.convert("RGB")
    img_w, img_h = rgb.size
    layout = stage1_detector.detect(rgb)
    dets = layout.all_detections

    raw_panels = [d for d in dets if d.cls_name == "plot_panel"]
    panels = _sort_panels_reading_order(_deduplicate_panels(raw_panels, img_w, img_h, min_conf=min_panel_conf))
    if not panels:
        return []

    kw_hits = len(_KM_POS_RE.findall(page_text or ""))
    non_km_hits = len(_NON_KM_RE.findall(page_text or ""))
    caption_snippet = _extract_caption_snippet(page_text)

    out: list[CandidateKMFigure] = []
    n_p = len(panels)
    refined_panels = _refine_panel_x_bounds(panels, dets)

    for p_idx, p_det in enumerate(panels):
        p = refined_panels[p_idx]
        pw, ph = max(p.width, 1.0), max(p.height, 1.0)
        lim_x1, lim_y1, lim_x2, lim_y2 = _compute_panel_territory(p_idx, refined_panels, dets, img_w, img_h)

        # Find associated axes, ticks, risk table, and legend strictly within this panel's territory
        def _in_territory(b: BBox) -> bool:
            cx, cy = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
            return (lim_x1 - 8.0 <= cx <= lim_x2 + 8.0) and (lim_y1 - 8.0 <= cy <= lim_y2 + 8.0)

        def _x_ov(b: BBox) -> float:
            ov = max(0.0, min(b.x2, p.x2) - max(b.x1, p.x1))
            return ov / max(min(b.width, pw), 1.0)

        def _y_ov(b: BBox) -> float:
            ov = max(0.0, min(b.y2, p.y2) - max(b.y1, p.y1))
            return ov / max(min(b.height, ph), 1.0)

        x_axes = [
            d.box
            for d in dets
            if d.cls_name == "x_axis_region"
            and _in_territory(d.box)
            and _x_ov(d.box) >= 0.25
            and p.y1 <= 0.5 * (d.box.y1 + d.box.y2) <= p.y2 + max(90.0, 0.45 * ph)
        ]
        y_axes = [
            d.box
            for d in dets
            if d.cls_name == "y_axis_region"
            and _in_territory(d.box)
            and _y_ov(d.box) >= 0.25
            and p.x1 - max(140.0, 0.45 * pw) <= 0.5 * (d.box.x1 + d.box.x2) <= p.x2
        ]
        rts = [
            d.box
            for d in dets
            if d.cls_name == "risk_table_box"
            and _in_territory(d.box)
            and _x_ov(d.box) >= 0.20
            and d.box.y2 >= p.y1 + 0.4 * ph
            and d.box.y1 <= p.y2 + max(180.0, 0.90 * ph)
        ]
        legs = [
            d.box
            for d in dets
            if d.cls_name == "legend_box"
            and _in_territory(d.box)
            and p.x1 - 0.35 * pw <= 0.5 * (d.box.x1 + d.box.x2) <= p.x2 + 0.55 * pw
            and p.y1 - 0.40 * ph <= 0.5 * (d.box.y1 + d.box.y2) <= p.y2 + 0.35 * ph
        ]
        x_ticks = [
            d
            for d in dets
            if d.cls_name == "x_tick_spine"
            and (p.x1 - 24.0 <= 0.5 * (d.box.x1 + d.box.x2) <= p.x2 + 24.0)
            and abs(0.5 * (d.box.y1 + d.box.y2) - p.y2) <= max(32.0, 0.18 * ph)
        ]
        y_ticks = [
            d
            for d in dets
            if d.cls_name == "y_tick_spine"
            and (p.y1 - 24.0 <= 0.5 * (d.box.y1 + d.box.y2) <= p.y2 + 24.0)
            and abs(0.5 * (d.box.x1 + d.box.x2) - p.x1) <= max(32.0, 0.18 * pw)
        ]

        # Reject plain text tables / forms that contain no detected axis ticks at all
        if (len(x_ticks) + len(y_ticks)) < 2:
            continue

        # Build clean per-panel crop box = union(panel, y_axis, x_axis, risk_table, legend) + margins clamped to territory
        ux1, uy1, ux2, uy2 = p.x1, p.y1, p.x2, p.y2
        for b in x_axes + y_axes + rts + legs:
            ux1 = min(ux1, b.x1)
            uy1 = min(uy1, b.y1)
            ux2 = max(ux2, b.x2)
            uy2 = max(uy2, b.y2)

        # Ensure generous breathing room for axis titles, panel titles, top inset tables, and left-margin risk labels
        pad_l = max(0.14 * pw, 22.0) if not y_axes else max(0.09 * pw, 16.0)
        pad_r = max(0.06 * pw, 14.0)
        pad_t = max(0.14 * ph, 20.0)
        pad_b = max(0.18 * ph, 24.0) if not (x_axes or rts) else max(0.08 * ph, 16.0)
        if rts:
            # Allow space to the left of risk table for arm labels when risk_table_box only covered numbers
            pad_l = max(pad_l, 0.22 * pw)

        cx1 = max(lim_x1, min(ux1, p.x1) - pad_l)
        cy1 = max(lim_y1, uy1 - pad_t)
        cx2 = min(lim_x2, ux2 + pad_r)
        cy2 = min(lim_y2, uy2 + pad_b)

        # If this is a single-panel standalone image (not PDF) covering >85% of the image, snap to full image cleanly
        if n_p == 1 and (cx2 - cx1) > 0.85 * img_w and (cy2 - cy1) > 0.85 * img_h:
            cx1, cy1, cx2, cy2 = 0.0, 0.0, float(img_w), float(img_h)

        crop_frac = (
            float(np.clip(cx1 / max(img_w, 1), 0.0, 0.98)),
            float(np.clip(cy1 / max(img_h, 1), 0.0, 0.98)),
            float(np.clip(cx2 / max(img_w, 1), 0.02, 1.0)),
            float(np.clip(cy2 / max(img_h, 1), 0.02, 1.0)),
        )
        if crop_frac[2] <= crop_frac[0] + 0.02 or crop_frac[3] <= crop_frac[1] + 0.02:
            continue

        # Composite KM likelihood score combining Stage 1 panel conf + axis ticks + risk table + page text cues.
        # Bar charts typically have categorical x-axes with 0 numeric x_ticks, so strongly penalize x_ticks == 0.
        if len(x_ticks) == 0:
            tick_score = 0.0
            no_x_pen = 0.42
        else:
            tick_score = 0.5 * min(1.0, len(x_ticks) / 4.0) + 0.5 * min(1.0, len(y_ticks) / 4.0)
            no_x_pen = 0.0
        rt_bonus = 0.16 if (rts and len(x_ticks) > 0) else 0.0
        kw_bonus = min(0.14, 0.04 * kw_hits) if kw_hits > 0 else 0.0
        non_km_pen = 0.22 if (non_km_hits > 0 and kw_hits == 0 and not rts) else 0.0
        km_score = float(
            np.clip(
                0.55 * float(p_det.confidence) + 0.25 * tick_score + rt_bonus + kw_bonus - non_km_pen - no_x_pen,
                0.0,
                1.0,
            )
        )
        if km_score < min_km_score:
            continue

        tier = "High" if km_score >= 0.72 else ("Medium" if km_score >= 0.48 else "Low")

        # Crop thumbnail for instant gallery display
        tx1, ty1 = int(round(crop_frac[0] * img_w)), int(round(crop_frac[1] * img_h))
        tx2, ty2 = int(round(crop_frac[2] * img_w)), int(round(crop_frac[3] * img_h))
        thumb = rgb.crop((tx1, ty1, max(tx1 + 2, tx2), max(ty1 + 2, ty2)))
        if thumb.width > thumb_max_width:
            th = max(40, int(round(thumb.height * (thumb_max_width / float(thumb.width)))))
            thumb = thumb.resize((thumb_max_width, th), resample=Image.Resampling.LANCZOS)

        out.append(
            CandidateKMFigure(
                candidate_id=start_candidate_id + len(out),
                page_index=int(page_index),
                panel_index=len(out),
                n_panels_on_page=n_p,
                crop_box_frac=crop_frac,
                panel_confidence=float(p_det.confidence),
                km_score=km_score,
                confidence_tier=tier,
                has_risk_table=bool(rts),
                n_x_ticks=len(x_ticks),
                n_y_ticks=len(y_ticks),
                is_vector_page=bool(is_vector_page),
                caption_snippet=caption_snippet,
                thumbnail=thumb,
            )
        )

    # Keep n_panels_on_page consistent with the surviving valid KM panels on this page
    if out:
        n_kept = len(out)
        for idx_k, cand in enumerate(out):
            cand.panel_index = idx_k
            cand.n_panels_on_page = n_kept

    return out


def _page_has_vector_plot_primitives(drawings: list[dict], page_w: float, page_h: float) -> bool:
    """Distinguish vector figure pages (coloured OR monochrome step curves) from plain rectangular text tables."""
    if not drawings:
        return False
    n_line_segs = 0
    n_colored_segs = 0
    n_step_paths = 0
    n_horiz_ortho = 0
    n_vert_ortho = 0
    for d in drawings:
        items = d.get("items") or []
        col = d.get("color")
        is_colored = False
        if col and len(col) == 3:
            r, g, b = float(col[0]), float(col[1]), float(col[2])
            if max(abs(r - g), abs(g - b), abs(r - b)) > 0.12:
                is_colored = True
        local_segs = 0
        for it in items:
            if it and it[0] == "l":
                p0, p1 = it[1], it[2]
                dx, dy = abs(float(p1.x) - float(p0.x)), abs(float(p1.y) - float(p0.y))
                # Ignore full-page horizontal header/footer/table rules (> 70% of page width)
                if dx < 0.70 * page_w and dy < 0.70 * page_h and (dx > 1.0 or dy > 1.0):
                    local_segs += 1
                    if dy <= 1.0 and dx > 2.0:
                        n_horiz_ortho += 1
                    elif dx <= 1.0 and dy > 2.0:
                        n_vert_ortho += 1
        n_line_segs += local_segs
        if is_colored:
            n_colored_segs += local_segs
        if local_segs >= 4:
            n_step_paths += 1
    return (
        (n_colored_segs >= 8 and n_line_segs >= 12)
        or (n_step_paths >= 1 and n_line_segs >= 16)
        or (n_horiz_ortho >= 12 and n_vert_ortho >= 10)
    )


def prescreen_pdf_pages(
    pdf_bytes: bytes,
    min_img_w: int = 200,
    min_img_h: int = 140,
    recurring_xref_frac: float = 0.20,
) -> tuple[int, list[tuple[int, str, bool]]]:
    """Fast Pass-A PyMuPDF scan returning ``(total_pages, [(page_idx, page_text, is_vector_page), ...])``.

    Includes BOTH:
    - Any page with a non-recurring embedded raster image >= (min_img_w x min_img_h) (even if textless/scanned!), AND
    - Any page with non-table vector plot drawings (coloured or monochrome) + survival/KM text cues.

    Automatically deduplicates recurring header/footer/watermark image ``xref``s appearing across
    ``>= max(3, ceil(recurring_xref_frac * n_pages))`` pages so 500-page dossiers with a repeating
    banner logo don't force Stage 1 inference on every prose page.
    """
    fitz = _open_pymupdf()

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        n_pages = len(doc)
        # Pass 0 (fast metadata-only): count how many pages each embedded image xref appears on
        page_imgs: list[list[tuple[int, int, int]]] = []
        xref_page_counts: Counter[int] = Counter()
        for idx in range(n_pages):
            raw_imgs = doc[idx].get_images(full=True)
            big_on_page = [
                (int(im[0]), int(im[2]), int(im[3]))
                for im in raw_imgs
                if int(im[2]) >= min_img_w and int(im[3]) >= min_img_h
            ]
            page_imgs.append(big_on_page)
            for xr in {x[0] for x in big_on_page}:
                xref_page_counts[xr] += 1

        recurring_min = max(3, int(math.ceil(float(recurring_xref_frac) * n_pages)))
        recurring_xrefs = (
            {xr for xr, cnt in xref_page_counts.items() if cnt >= recurring_min}
            if n_pages >= 5
            else set()
        )

        shortlist: list[tuple[int, str, bool]] = []
        for idx in range(n_pages):
            page = doc[idx]
            has_unique_big_img = any(xr not in recurring_xrefs for xr, _w, _h in page_imgs[idx])
            txt = page.get_text("text") or ""
            if has_unique_big_img:
                shortlist.append((idx, txt, False))
                continue

            # Check vector plots on pages without non-recurring big embedded images
            kw_hits = len(_KM_POS_RE.findall(txt))
            if kw_hits >= 1 or bool(_CAPTION_RE.search(txt)):
                drawings = page.get_drawings()
                if _page_has_vector_plot_primitives(drawings, float(page.rect.width), float(page.rect.height)):
                    shortlist.append((idx, txt, True))
        return n_pages, shortlist
    finally:
        doc.close()


def scan_pdf_for_km_candidates(
    pdf_source: bytes | Path | str,
    stage1_detector: LayoutDetectorBackend,
    render_dpi: int = 135,
    min_panel_conf: float = 0.35,
    min_km_score: float = 0.35,
    progress_cb: Optional[Callable[[int, int, int, int], None]] = None,
) -> tuple[int, int, list[CandidateKMFigure]]:
    """Scan an entire PDF for potential KM plots & split multi-panel figures into individual candidates.

    Args:
        pdf_source: Raw PDF bytes or file path.
        stage1_detector: Loaded offline Stage 1 ONNX layout detector.
        render_dpi: Fast preview render DPI for Stage 1 layout scanning (135 DPI is fast & sharp).
        min_panel_conf: Minimum Stage 1 ``plot_panel`` confidence.
        min_km_score: Minimum composite KM score in ``[0, 1]`` to keep a candidate.
        progress_cb: Optional callback ``(done_pages, total_shortlist, current_page_1idx, found_so_far)``.

    Returns:
        ``(total_pdf_pages, prescreened_page_count, candidates)`` ordered by page & reading order.
    """
    fitz = _open_pymupdf()

    pdf_bytes = Path(pdf_source).read_bytes() if isinstance(pdf_source, (str, Path)) else bytes(pdf_source)
    total_pages, shortlist = prescreen_pdf_pages(pdf_bytes)
    if not shortlist:
        return total_pages, 0, []

    candidates: list[CandidateKMFigure] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        zoom = float(render_dpi) / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for step_i, (pidx, txt, is_vec) in enumerate(shortlist):
            pix = doc[pidx].get_pixmap(matrix=mat, alpha=False)
            page_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            found = detect_panel_candidates_on_image(
                page_img,
                stage1_detector=stage1_detector,
                page_index=pidx,
                page_text=txt,
                is_vector_page=is_vec,
                min_panel_conf=min_panel_conf,
                min_km_score=min_km_score,
                start_candidate_id=len(candidates),
            )
            candidates.extend(found)
            if progress_cb is not None:
                progress_cb(step_i + 1, len(shortlist), pidx + 1, len(candidates))
    finally:
        doc.close()

    return total_pages, len(shortlist), candidates
