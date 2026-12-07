"""Stage 2: Axis spine & tick refinement, offline OCR calibration, and structured risk-table parsing."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from kmdigitize.ml.stage2_ocr.calibration import (
    AxisCalibration,
    TickObservation,
    _fit_ransac_huber_1d,
    calibrate_axes,
    detect_cumhaz_from_title,
    detect_percent_from_title,
    detect_y_scale_from_title,
    parse_tick_number,
)
from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, parse_risk_cell, parse_risk_table_tokens
from kmdigitize.ml.stage2_ocr.spine_refiner import (
    detect_axis_spines,
    detect_spine_ticks,
    refine_tick_positions,
)
from kmdigitize.schema import BBox
from kmdigitize.stages.arm_matching import _sample_risk_table_row_colors
from kmdigitize.stages.state import DigitizationState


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



def run_stage2(pipeline: Any, state: DigitizationState) -> None:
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

    has_read_cell = hasattr(pipeline.ocr, "read_cell") and callable(getattr(pipeline.ocr, "read_cell"))
    has_read_cells_batch = hasattr(pipeline.ocr, "read_cells_batch") and callable(getattr(pipeline.ocr, "read_cells_batch"))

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
                return pipeline.ocr.read_cells_batch(  # type: ignore[attr-defined]
                    state.image,
                    cboxes,
                    rotate_deg=rotate_deg,
                    strip_edge_band=strip_edge_band,
                    max_width=max_width,
                )
            except TypeError:
                return pipeline.ocr.read_cells_batch(  # type: ignore[attr-defined]
                    state.image, cboxes, rotate_deg=rotate_deg, strip_edge_band=strip_edge_band
                )
        out: list[tuple[str, float]] = []
        for cbox in cboxes:
            try:
                out.append(
                    pipeline.ocr.read_cell(  # type: ignore[attr-defined]
                        state.image,
                        cbox,
                        rotate_deg=rotate_deg,
                        strip_edge_band=strip_edge_band,
                        max_width=max_width,
                    )
                )
            except TypeError:
                try:
                    out.append(pipeline.ocr.read_cell(state.image, cbox, rotate_deg=rotate_deg))  # type: ignore[attr-defined]
                except TypeError:
                    out.append(pipeline.ocr.read_cell(state.image, cbox))  # type: ignore[attr-defined]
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
        x_tokens = pipeline.ocr.read_crop(state.image, x_box)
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
        y_tokens = pipeline.ocr.read_crop(state.image, y_box)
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
                for tok in pipeline.ocr.read_crop(state.image, t_left_box):
                    title_texts.append(tok.text)
                if panel.y1 >= 18.0:
                    t_top_box = BBox(
                        x1=0.0,
                        y1=0.0,
                        x2=min(float(w), panel.x1 + 0.55 * panel.width),
                        y2=min(float(h), panel.y1 + 14.0),
                    )
                    for tok in pipeline.ocr.read_crop(state.image, t_top_box):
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
                elif (
                    1.05 < max_y_in <= 5.0
                    and not any(o.has_percent for o in state.y_ticks_obs)
                    and not detect_percent_from_title(joined)
                ):
                    state.flag_review("y_scale_ambiguous", latch=True)
                    state.warnings.append(
                        f"Ambiguous Y-axis scale (max tick {max_y_in:g} <= 5 with no '%' or Y-title unit cue) — "
                        "confirm whether percent cumulative incidence or Nelson-Aalen cumulative hazard."
                    )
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
            or state.calibration.is_fallback
            or state.calibration.x_slope <= 0.0
            or state.calibration.y_slope >= 0.0
            or any(
                "Low x-axis RANSAC inlier" in w or "Low y-axis RANSAC inlier" in w or "RANSAC fallback" in w
                for w in state.calibration.warnings
            )
        ):
            state.flag_review("calibration_review", latch=False)
    else:
        # Partial fallback: preserve whichever axis DID pair >= 2 ticks instead of discarding both!
        state.flag_review("calibration_fallback", latch=False)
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
            rt_tokens, eff_txs, eff_tvs = pipeline._read_risk_table_cells(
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
            rt_tokens_fb = pipeline.ocr.read_crop(state.image, eff_rt_box)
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
                    state.flag_review("risk_table_ocr_warning", latch=True)
        elif parsed_rt is not None:
            parsed_rt.row_colors_rgb = _sample_risk_table_row_colors(
                state.image, eff_rt_box, parsed_rt, rt_panel_left_x
            )
            state.risk_table = parsed_rt
            state.warnings.extend(state.risk_table.warnings)
            if any("review manually" in w or "check OCR" in w for w in state.risk_table.warnings):
                state.flag_review("risk_table_ocr_warning", latch=True)


def read_risk_table_cells(
    ocr: OfflineOCR,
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
        hdr_toks = ocr.read_crop(img, hdr_box)
        if hdr_toks:
            tokens.extend(hdr_toks)

    has_batch = hasattr(ocr, "read_cells_batch") and callable(getattr(ocr, "read_cells_batch"))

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
                return ocr.read_cells_batch(clean_sub_pil, shifted)  # type: ignore[attr-defined]
            return [ocr.read_cell(clean_sub_pil, b) for b in shifted]  # type: ignore[attr-defined]
        if has_batch:
            return ocr.read_cells_batch(img, boxes)  # type: ignore[attr-defined]
        return [ocr.read_cell(img, b) for b in boxes]  # type: ignore[attr-defined]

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
                wtoks = ocr.read_crop(img, wbox)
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
