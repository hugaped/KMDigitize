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

Implementation lives in focused stage submodules under ``kmdigitize.stages``; this module
provides ``KMDigitizePipeline`` and re-exports all public & tested symbols for backward compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np
from PIL import Image

from kmdigitize.ml.decoding.step_decoder import (
    eval_step_curve_y_at_x,
    patch_curve_segment_px,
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
    y_scale_divisor,
)
from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, ParsedRiskTable
from kmdigitize.schema import BBox
from kmdigitize.stages.arm_matching import (
    _NON_ARM_FLOATING_RE,
    _delta_e_lab,
    _extract_legend_labels_for_swatches,
    _match_traced_arms_to_floating_labels,
    _match_traced_arms_to_legend,
    _rgb_to_lab,
    _sample_risk_table_row_colors,
    _survival_vs_risk_consistency,
    _text_similarity,
    match_arms_to_risk_table,
)
from kmdigitize.stages.export import export_outputs, render_qc_overlay
from kmdigitize.stages.stage2_axes_rt import (
    _pair_ticks_with_ocr,
    read_risk_table_cells,
    run_stage2,
)
from kmdigitize.stages.stage3_curves import (
    _blend_stage3_outputs_near_pins,
    _clean_axis_reference_lines,
    _deduplicate_extracted_arms,
    _detect_horizontal_50pct_ref_line,
    _is_spurious_stage3_arm,
    decode_stage3_output,
    run_stage3,
)
from kmdigitize.stages.stage4_ipd import (
    recompute_summaries_only,
    refresh_needs_review,
    run_stage4,
)
from kmdigitize.stages.state import (
    _N_IN_LABEL_RE,
    ArmMatchInfo,
    DigitizationState,
    DirectCurveSummary,
    ExtractedArm,
    _choose_shared_default_landmarks,
    _compact_stage3_raw,
    _effective_curve_type,
    _render_pdf_page,
    _sample_dominant_color,
    compute_direct_curve_summary,
    extract_n_from_label,
)
from kmdigitize.vector_pdf.extractor import VectorKMExtraction, extract_km_from_pdf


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
            is_cumhaz=bool(getattr(raw_calib, "is_cumhaz", False)),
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
        # C4 safety gate: default unbenchmarked vector_pdf fast path to needs_review until validated on real PDFs
        state.flag_review("unverified_vector_pdf_path", latch=True)
        state.warnings.append(
            "Extracted via vector PDF fast-path — visually verify arm grouping and axes on QC overlay."
        )
        if rt_parsed is not None and len(rt_parsed.n_risk_matrix) != len(arms):
            state.flag_review("vector_arm_count_mismatch", latch=True)
            state.warnings.append(
                f"Vector PDF extracted {len(arms)} arm(s) vs {len(rt_parsed.n_risk_matrix)} risk-table row(s) — verify arm grouping."
            )
        state.arm_matches = match_arms_to_risk_table(
            arms,
            rt_parsed,
            curve_type=_effective_curve_type(state),
            y_scale=calib.y_scale,
            start_time=start_t,
        )
        match_warns: list[str] = []
        for m in state.arm_matches:
            if m.needs_review:
                state.flag_review("arm_match_uncertain", latch=False)
                match_warns.append(f"Arm {m.arm_id} <-> Risk row match uncertain ({m.match_reason}) — please confirm.")
        state._match_warnings = match_warns
        state.warnings.extend(match_warns)
        return state

    def _run_stage2(self, state: DigitizationState) -> None:
        run_stage2(self, state)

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
        return read_risk_table_cells(
            self.ocr,
            img,
            rt_box,
            tick_xs,
            panel_left_x,
            orig_y2=orig_y2,
            calibration=calibration,
            tick_vs=tick_vs,
        )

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
        return decode_stage3_output(
            out=out,
            panel_rgb=panel_rgb,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
            calib=calib,
            curve_type=curve_type,
            arm_id=arm_id,
            label=label,
            color_rgb=color_rgb,
            prompt_source=prompt_source,
            swatch_box=swatch_box,
            seed_xy=seed_xy,
            guide_pins=guide_pins,
        )

    def _run_stage3(
        self,
        state: DigitizationState,
        curve_type_override: Optional[Literal["survival", "cuminc"]] = None,
        trace_strategy: Literal["pass1_seed", "swatch_first"] = "pass1_seed",
    ) -> None:
        run_stage3(
            self,
            state,
            curve_type_override=curve_type_override,
            trace_strategy=trace_strategy,
        )

    def _refresh_needs_review(self, state: DigitizationState, skipped_ipd_arms: Sequence[str] = ()) -> None:
        refresh_needs_review(state, skipped_ipd_arms=skipped_ipd_arms)

    def recompute_summaries_only(
        self,
        state: DigitizationState,
        landmark_times: Optional[list[float]] = None,
        ref_arm_id: Optional[int] = None,
    ) -> None:
        recompute_summaries_only(state, landmark_times=landmark_times, ref_arm_id=ref_arm_id)

    def run_stage4(
        self,
        state: DigitizationState,
        compare_guyot: bool = False,
        run_ensemble: bool = False,
        ensemble_samples: int = 25,
        landmark_times: Optional[list[float]] = None,
        ref_arm_id: Optional[int] = None,
    ) -> None:
        run_stage4(
            self,
            state,
            compare_guyot=compare_guyot,
            run_ensemble=run_ensemble,
            ensemble_samples=ensemble_samples,
            landmark_times=landmark_times,
            ref_arm_id=ref_arm_id,
        )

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
        confirm_review_reasons: Optional[Sequence[str]] = None,
        compare_guyot: bool = False,
        run_ensemble: bool = False,
        ensemble_samples: int = 25,
        landmark_times: Optional[list[float]] = None,
    ) -> DigitizationState:
        """Incrementally apply user edits and re-run ONLY affected downstream steps (<1s for math edits!)."""
        if confirm_review_reasons:
            for rsn in confirm_review_reasons:
                state.clear_review_reason(rsn)
            state.record_edit("confirmed_review_reasons")
        dropped_any = False
        if drop_arm_ids:
            drop_set = {int(aid) for aid in drop_arm_ids}
            prev_n = len(state.extracted_arms)
            state.extracted_arms = [a for a in state.extracted_arms if a.arm_id not in drop_set]
            for aid in drop_set:
                state.n_init_overrides.pop(aid, None)
            dropped_any = len(state.extracted_arms) != prev_n
            if dropped_any:
                state.record_edit("dropped_arms")
        recalibrated = False
        if x_ticks_obs is not None:
            state.x_ticks_obs = x_ticks_obs
            recalibrated = True
        if y_ticks_obs is not None:
            state.y_ticks_obs = y_ticks_obs
            recalibrated = True
        if recalibrated:
            state.record_edit("recalibrated_axes")
            prev_cal = state.calibration
            prev_is_cumhaz = bool(getattr(prev_cal, "is_cumhaz", False)) if prev_cal is not None else False
            prev_y_scale = prev_cal.y_scale if prev_cal is not None else None
            state.calibration = calibrate_axes(state.x_ticks_obs, state.y_ticks_obs)
            state.calibration.is_cumhaz = prev_is_cumhaz
            # M4 fix: preserve title-derived rate scales (per_1000+, or cumhaz proportion) across tick edits
            # unless the user explicitly annotated '%' on the new Y ticks.
            new_has_pct = any(o.has_percent for o in state.y_ticks_obs)
            if not new_has_pct:
                if prev_y_scale in ("per_1000", "per_10000", "per_100000") and state.calibration.y_scale == "percent":
                    state.calibration.y_scale = prev_y_scale
                elif prev_is_cumhaz and prev_y_scale == "proportion" and state.calibration.y_scale == "percent":
                    state.calibration.y_scale = "proportion"
            if (
                not state.calibration.is_fallback
                and state.calibration.x_slope > 0.0
                and state.calibration.y_slope < 0.0
                and state.calibration.x_residual_px <= 2.5
                and state.calibration.y_residual_px <= 2.5
            ):
                state.warnings = [w for w in state.warnings if "calibrat" not in w.lower()]
                if new_has_pct:
                    state.clear_review_reason("y_scale_ambiguous")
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
            state.clear_review_reason("curve_type_ambiguous")
            state.record_edit("curve_type_override")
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
            state.clear_review_reason("risk_table_sanitized")
            state.clear_review_reason("risk_table_ocr_warning")
            state.record_edit("edited_risk_table")
        if n_init_overrides is not None:
            state.n_init_overrides.update(n_init_overrides)
            state.record_edit("n_init_override")

        # Preserve full prior ArmMatchInfo (including unconfirmed needs_review flags!) before modifying a curve in place
        existing_matches_by_id: dict[int, ArmMatchInfo] = {m.arm_id: m for m in state.arm_matches}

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
            state.record_edit("edited_arm_labels")
            for arm in state.extracted_arms:
                if arm.arm_id in arm_labels:
                    arm.label = arm_labels[arm.arm_id]
                    arm.n_init_hint = extract_n_from_label(arm.label)

        if fixed_existing_arm:
            state.record_edit("fixed_arm_curve")
        if added_new_arm:
            state.record_edit("added_arm")
        if arm_to_risk_row is not None:
            state.record_edit("manual_arm_match")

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
            # C3 fix: when fixing an existing curve in place without an explicit user arm_to_risk_row mapping,
            # preserve each arm's prior ArmMatchInfo verbatim (keeping its original match_reason and needs_review
            # flag intact — NEVER stamping 'user_override' / needs_review=False on unconfirmed rows!).
            if (
                arm_to_risk_row is None
                and fixed_existing_arm
                and risk_table is None
                and not added_new_arm
                and not dropped_any
                and not curve_type_changed
                and existing_matches_by_id
            ):
                preserved: list[ArmMatchInfo] = []
                for arm in state.extracted_arms:
                    prev_m = existing_matches_by_id.get(arm.arm_id)
                    if prev_m is not None:
                        disp_lbl = (
                            arm.label
                            if (arm_labels is not None and arm.arm_id in arm_labels)
                            else prev_m.arm_label
                        )
                        preserved.append(
                            ArmMatchInfo(
                                arm_id=arm.arm_id,
                                arm_label=disp_lbl,
                                risk_row_idx=prev_m.risk_row_idx,
                                risk_row_label=prev_m.risk_row_label,
                                match_confidence=prev_m.match_confidence,
                                match_reason=prev_m.match_reason,
                                needs_review=prev_m.needs_review,
                            )
                        )
                if len(preserved) == len(state.extracted_arms):
                    state.arm_matches = preserved
                else:
                    state.arm_matches = match_arms_to_risk_table(
                        state.extracted_arms,
                        state.risk_table,
                        curve_type=_effective_curve_type(state),
                        y_scale=y_scale,
                        start_time=state.start_time,
                        manual_mapping=None,
                    )
            else:
                state.arm_matches = match_arms_to_risk_table(
                    state.extracted_arms,
                    state.risk_table,
                    curve_type=_effective_curve_type(state),
                    y_scale=y_scale,
                    start_time=state.start_time,
                    manual_mapping=arm_to_risk_row,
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

