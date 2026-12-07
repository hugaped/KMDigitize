"""Unit tests for pre-HPC training hygiene (M12), safety latches (C3/C4/M4), decoder (M3/M5), matching (M7), and stats/export (M19/m13/m15)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pytest

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.data_gen.sharding import ShardedSampleIndex, split_indices_by_sample_id
from kmdigitize.ml.decoding.step_decoder import (
    decode_monotonic_step_curve,
    refine_plateaus_fullres,
)
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, TickObservation
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, ParsedRiskTable
from kmdigitize.pipeline import KMDigitizePipeline
from kmdigitize.reconstruction.constrained_ipd import reconstruct_ipd_constrained
from kmdigitize.reconstruction.stats import compute_arm_summary, compute_study_summary, cox_ph_two_arms
from kmdigitize.schema import BBox
from kmdigitize.stages.arm_matching import (
    _NON_ARM_FLOATING_RE,
    _match_traced_arms_to_legend,
    _text_similarity,
    match_arms_to_risk_table,
)
from kmdigitize.stages.export import export_outputs
from kmdigitize.stages.stage3_curves import choose_curve_direction_by_viterbi, decode_stage3_output
from kmdigitize.stages.stage4_ipd import refresh_needs_review
from kmdigitize.stages.state import ArmMatchInfo, DigitizationState, ExtractedArm
from kmdigitize.vector_pdf.extractor import (
    TextSpan,
    VectorArmResult,
    VectorKMExtraction,
    VectorSegment,
    extract_km_from_primitives,
)


# ---------------------------------------------------------------------------
# M12: Training hygiene (sample_id-hash split, LambdaLR halving, composite score)
# ---------------------------------------------------------------------------

def test_m12_sample_id_hash_split_invariant_to_dataset_growth(tmp_path: Path) -> None:
    """Expanding dataset from N -> N + M samples must never move any existing sample between train and val."""
    def _write_dummy_dir(root: Path, sid: str) -> None:
        sdir = root / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "meta.json").write_text(json.dumps({"sample_id": sid, "engine": "python_matplotlib"}), encoding="utf-8")

    for i in range(40):
        _write_dummy_dir(tmp_path, f"py_sample_{i:05d}")

    idx_base = ShardedSampleIndex(tmp_path)
    tr_b, va_b = split_indices_by_sample_id(idx_base, val_fraction=0.15, salt="test_salt")
    tr_b_ids = {idx_base.sample_id_at(i) for i in tr_b}
    va_b_ids = {idx_base.sample_id_at(i) for i in va_b}
    assert tr_b_ids and va_b_ids
    assert tr_b_ids.isdisjoint(va_b_ids)
    idx_base.close()

    # Add 40 new Sprint C samples -> existing assignments must be 100% unchanged!
    for i in range(40):
        _write_dummy_dir(tmp_path, f"sc_sample_{i:05d}")

    idx_full = ShardedSampleIndex(tmp_path)
    tr_f, va_f = split_indices_by_sample_id(idx_full, val_fraction=0.15, salt="test_salt")
    tr_f_ids = {idx_full.sample_id_at(i) for i in tr_f}
    va_f_ids = {idx_full.sample_id_at(i) for i in va_f}
    idx_full.close()

    assert tr_b_ids.issubset(tr_f_ids)
    assert va_b_ids.issubset(va_f_ids)


def test_m12_halve_scheduler_lr_persists_across_lambda_steps_and_resume() -> None:
    """halve_scheduler_lr must persist across subsequent LambdaLR.step() calls and state_dict reload."""
    torch = pytest.importorskip("torch")
    from kmdigitize.ml.stage3_curves.train import compute_stage3_selection_score, halve_scheduler_lr

    def _make_opt_sched() -> tuple:
        p = torch.nn.Parameter(torch.zeros(4))
        opt = torch.optim.AdamW([p], lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: 0.2 + 0.8 * math.cos(0.05 * min(step, 20)))
        return opt, sched

    opt_ref, sched_ref = _make_opt_sched()
    opt_cut, sched_cut = _make_opt_sched()

    for _ in range(5):
        opt_ref.step()
        sched_ref.step()
        opt_cut.step()
        sched_cut.step()

    halve_scheduler_lr(opt_cut, sched_cut, factor=0.5)
    assert math.isclose(opt_cut.param_groups[0]["lr"], 0.5 * opt_ref.param_groups[0]["lr"], rel_tol=1e-6)

    for _ in range(8):
        opt_ref.step()
        sched_ref.step()
        opt_cut.step()
        sched_cut.step()
        assert math.isclose(opt_cut.param_groups[0]["lr"], 0.5 * opt_ref.param_groups[0]["lr"], rel_tol=1e-6)

    # Verify persistence across checkpoint resume
    sd = sched_cut.state_dict()
    opt_res, sched_res = _make_opt_sched()
    sched_res.load_state_dict(sd)
    opt_res.step()
    sched_res.step()
    opt_ref.step()
    sched_ref.step()
    assert math.isclose(opt_res.param_groups[0]["lr"], 0.5 * opt_ref.param_groups[0]["lr"], rel_tol=1e-6)

    # Composite selection score must reward Pass-1 aux/inst and censoring F1 improvements
    s_bad = compute_stage3_selection_score({"sw_mae": 1.0, "sd_mae": 1.0, "p1_aux": 0.4, "p1_inst": 0.5, "c_f1": 0.6})
    s_good = compute_stage3_selection_score({"sw_mae": 1.0, "sd_mae": 1.0, "p1_aux": 0.15, "p1_inst": 0.2, "c_f1": 0.9})
    assert s_good < s_bad - 0.5


# ---------------------------------------------------------------------------
# C3: Monotonic needs_review latch, in-place edit preservation & generic labels
# ---------------------------------------------------------------------------

def test_c3_needs_review_latch_survives_refresh_and_inplace_curve_fix() -> None:
    """Latched review reasons and unconfirmed ArmMatchInfo flags must never be silently cleared."""
    calib = AxisCalibration(
        x_slope=0.1, x_intercept=0.0, y_slope=-0.01, y_intercept=1.0,
        x_residual_px=0.2, y_residual_px=0.2, y_scale="proportion", x_inliers=5, y_inliers=5,
    )
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A",
        steps_px=[(0.0, 0.0), (50.0, 30.0), (100.0, 50.0)],
        times=np.array([0.0, 5.0, 10.0]),
        values=np.array([1.0, 0.7, 0.5]),
    )
    arm1 = ExtractedArm(
        arm_id=1, label="Placebo",
        steps_px=[(0.0, 0.0), (50.0, 40.0), (100.0, 60.0)],
        times=np.array([0.0, 5.0, 10.0]),
        values=np.array([1.0, 0.6, 0.4]),
    )
    # Risk table with an OCR spike that triggers Stage 4 sanitization (100 -> 9999 -> 50)
    rt_bad = ParsedRiskTable(
        timepoints=[0.0, 5.0, 10.0],
        row_labels=["Drug A", "Placebo"],
        n_risk_matrix=[[100, 9999, 50], [100, 60, 40]],
    )
    state = DigitizationState(
        source_path=None, source_kind="raster_ml",
        image=Image.new("RGB", (120, 120), (255, 255, 255)),
        calibration=calib, curve_type="survival",
        risk_table=rt_bad,
        extracted_arms=[arm0, arm1],
        arm_matches=[
            ArmMatchInfo(0, "Drug A", 0, "Drug A", 0.52, "low_confidence_best_guess", needs_review=True),
            ArmMatchInfo(1, "Placebo", 1, "Placebo", 0.92, "text_match", needs_review=False),
        ],
    )
    pipe = KMDigitizePipeline()
    pipe.run_stage4(state)
    assert state.needs_review is True
    assert "risk_table_sanitized" in state.review_reasons
    assert "arm_match_uncertain" in state.review_reasons

    # Fixing arm 0's curve in place (manual_patch) must NEVER stamp 'user_override' or clear match needs_review!
    pipe.recompute_from_edits(
        state,
        fix_arm_id=0,
        guide_pins_px=[(50.0, 28.0), (100.0, 48.0)],
        pin_mode="manual_patch",
    )
    m0 = next(m for m in state.arm_matches if m.arm_id == 0)
    assert m0.match_reason == "low_confidence_best_guess"
    assert m0.needs_review is True
    assert state.needs_review is True
    assert "risk_table_sanitized" in state.review_reasons
    assert "fixed_arm_curve" in state.edit_provenance

    # Only explicit risk table fix + explicit arm mapping clears those reasons
    rt_clean = ParsedRiskTable(
        timepoints=[0.0, 5.0, 10.0],
        row_labels=["Drug A", "Placebo"],
        n_risk_matrix=[[100, 70, 50], [100, 60, 40]],
    )
    pipe.recompute_from_edits(state, risk_table=rt_clean, arm_to_risk_row={0: 0, 1: 1})
    assert "risk_table_sanitized" not in state.review_reasons
    assert "arm_match_uncertain" not in state.review_reasons
    assert state.needs_review is False


def test_c3_cal_bad_slope_fallback_and_generic_labels_flagged() -> None:
    """Fallback calibration, inverted slope signs, and multi-arm generic labels must set named review reasons."""
    bad_cal = AxisCalibration(
        x_slope=-0.1, x_intercept=10.0, y_slope=-0.01, y_intercept=1.0,
        x_residual_px=99.0, y_residual_px=0.2, y_scale="proportion", x_inliers=0, y_inliers=4,
    )
    arm0 = ExtractedArm(arm_id=0, label="Arm 1", steps_px=[(0, 0), (10, 10)], times=np.array([0.0, 1.0]), values=np.array([1.0, 0.9]))
    arm1 = ExtractedArm(arm_id=1, label="Arm 2", steps_px=[(0, 0), (10, 20)], times=np.array([0.0, 1.0]), values=np.array([1.0, 0.8]))
    state = DigitizationState(
        source_path=None, source_kind="raster_ml",
        image=Image.new("RGB", (40, 40), (255, 255, 255)),
        calibration=bad_cal, extracted_arms=[arm0, arm1],
    )
    refresh_needs_review(state)
    assert state.needs_review is True
    assert "calibration_fallback" in state.review_reasons
    assert "calibration_bad_slope" in state.review_reasons
    assert "generic_arm_labels" in state.review_reasons


# ---------------------------------------------------------------------------
# C4: Vector PDF slope/fallback guardrails & default review latch
# ---------------------------------------------------------------------------

def test_c4_vector_pdf_rejects_inverted_slope_and_defaults_to_review() -> None:
    """Vector extractor must reject inverted-slope fallback calibrations and flag accepted extractions for review."""
    # 1. Inverted X-axis tick labels (decreasing left-to-right -> triggers RANSAC fallback & wrong slope sign!)
    segs = [
        VectorSegment(60.0, 300.0, 360.0, 300.0, (0.0, 0.0, 0.0), 1.0, "solid"),  # x spine
        VectorSegment(60.0, 50.0, 60.0, 300.0, (0.0, 0.0, 0.0), 1.0, "solid"),    # y spine
        VectorSegment(60.0, 50.0, 300.0, 50.0, (0.8, 0.1, 0.1), 1.5, "solid"),    # arm curve
        VectorSegment(300.0, 50.0, 300.0, 150.0, (0.8, 0.1, 0.1), 1.5, "solid"),
        VectorSegment(300.0, 150.0, 360.0, 150.0, (0.8, 0.1, 0.1), 1.5, "solid"),
    ]
    bad_spans = [
        TextSpan("100", 55.0, 308.0, 75.0, 318.0),
        TextSpan("0", 350.0, 308.0, 365.0, 318.0),  # Inverted X ticks!
        TextSpan("0", 20.0, 292.0, 35.0, 302.0),    # Clearly in Y-axis band, outside X-axis band
        TextSpan("1", 20.0, 45.0, 35.0, 55.0),
    ]
    res_bad = extract_km_from_primitives(segs, bad_spans, page_width=400.0, page_height=350.0)
    assert res_bad.is_vector_km is False
    assert res_bad.confidence == 0.0

    # 2. Valid vector extraction still defaults to needs_review=True ('unverified_vector_pdf_path') in pipeline
    good_spans = [
        TextSpan("0", 55.0, 308.0, 65.0, 318.0),
        TextSpan("10", 350.0, 308.0, 368.0, 318.0),
        TextSpan("0", 20.0, 292.0, 35.0, 302.0),
        TextSpan("1", 20.0, 45.0, 35.0, 55.0),
    ]
    res_ok = extract_km_from_primitives(segs, good_spans, page_width=400.0, page_height=350.0)
    assert res_ok.is_vector_km is True
    pipe = KMDigitizePipeline()
    st = pipe._state_from_vector_pdf(Path("dummy.pdf"), Image.new("RGB", (800, 700), (255, 255, 255)), res_ok)
    pipe.run_stage4(st)
    assert st.needs_review is True
    assert "unverified_vector_pdf_path" in st.review_reasons


# ---------------------------------------------------------------------------
# M3: Dual-direction Viterbi DP direction selection
# ---------------------------------------------------------------------------

def test_m3_dual_direction_viterbi_identifies_rising_and_falling_regardless_of_start_level() -> None:
    """Dual-direction Viterbi must correctly pick cuminc even when start >= 0.25, and survival when start <= 0.20."""
    H, W = 120, 160
    ys = np.arange(H, dtype=np.float64)[:, None]
    exist_p = np.ones(W, dtype=np.float32)
    calib = AxisCalibration(
        x_slope=0.1, x_intercept=0.0, y_slope=-1.0 / H, y_intercept=1.0,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=5, y_inliers=5,
    )
    panel_rgb = np.full((H, W, 3), 255, dtype=np.uint8)

    # Rising curve starting at y_data=0.35 (y_px=78 -> y_px=12): old '<0.25' rule got this WRONG!
    true_y_rise = np.linspace(78.0, 12.0, W)[None, :]
    p_rise = np.exp(-0.5 * ((ys - true_y_rise) / 1.4) ** 2) + 1e-6
    p_rise /= p_rise.sum(axis=0, keepdims=True)
    out_rise = {"col_y_prob": p_rise.astype(np.float32), "exist_prob": exist_p, "y_hat_col": true_y_rise[0].astype(np.float32)}
    ct_rise, margin_rise, ambig_rise = choose_curve_direction_by_viterbi(
        [(out_rise, "Arm 1", (0, 0, 0), "pass1_seed", None, (80.0, 45.0))],
        calib, panel_rgb, 0, 0,
    )
    assert ct_rise == "cuminc"
    assert margin_rise > 0.5
    assert ambig_rise is False

    # Falling curve starting at y_data=0.22 (y_px=93 -> y_px=116): Viterbi must pick 'survival'
    true_y_fall = np.linspace(93.0, 116.0, W)[None, :]
    p_fall = np.exp(-0.5 * ((ys - true_y_fall) / 1.4) ** 2) + 1e-6
    p_fall /= p_fall.sum(axis=0, keepdims=True)
    out_fall = {"col_y_prob": p_fall.astype(np.float32), "exist_prob": exist_p, "y_hat_col": true_y_fall[0].astype(np.float32)}
    ct_fall, margin_fall, _ = choose_curve_direction_by_viterbi(
        [(out_fall, "Arm 1", (0, 0, 0), "pass1_seed", None, (80.0, 105.0))],
        calib, panel_rgb, 0, 0,
    )
    assert ct_fall == "survival"
    assert margin_fall > 0.2


# ---------------------------------------------------------------------------
# M5: Tail fidelity (terminal vertex refiner, plunge guard, scaled tail censoring)
# ---------------------------------------------------------------------------

def test_m5_refine_plateaus_fullres_no_spurious_terminal_drop() -> None:
    """Refining a flat plateau slightly upward must keep the final endpoint flat (no spurious 1-px terminal drop)."""
    H, W = 80, 100
    panel = np.full((H, W, 3), 255, dtype=np.uint8)
    # Draw crisp black horizontal stroke at y = 30 across the whole panel
    panel[29:32, 5:96, :] = 10

    # Decoder outputs a flat plateau at y = 31.2 (1.2 px below true stroke centerline y=30)
    ys = np.arange(H, dtype=np.float64)[:, None]
    col_p = np.broadcast_to(np.exp(-0.5 * ((ys - 31.2) / 1.0) ** 2) + 1e-8, (H, W)).copy()
    col_p /= col_p.sum(axis=0, keepdims=True)
    exist_p = np.zeros(W, dtype=np.float64)
    exist_p[5:96] = 1.0
    dec = decode_monotonic_step_curve(col_p, exist_p, curve_type="survival")
    refined = refine_plateaus_fullres(dec, panel, curve_type="survival", dec_h=H)
    assert len(refined) >= 2
    # Start and end of the flat plateau must share the exact refined centerline (~30.0, zero terminal jump!)
    assert abs(refined[-1][1] - refined[-2][1]) <= 1e-6
    assert abs(refined[-1][1] - 30.0) < 0.6


def test_m5_plunge_guard_preserves_genuine_terminal_drop_to_zero() -> None:
    """Genuine survival drop to S=0 with zero above-axis mass and strong drop_prob must not be erased or lifted."""
    H, W = 100, 120
    ys = np.arange(H, dtype=np.float64)[:, None]
    # Plateau at y=40 (S=0.60) until col 104, then genuine event drop to y=99 (S=0.0) for cols 105..114
    true_y = np.where(np.arange(W) < 105, 40.0, 99.0)[None, :]
    col_p = np.exp(-0.5 * ((ys - true_y) / 0.8) ** 2) + 1e-9
    col_p /= col_p.sum(axis=0, keepdims=True)
    exist_p = np.zeros(W, dtype=np.float32)
    exist_p[5:115] = 1.0
    drop_p = np.zeros(W, dtype=np.float32)
    drop_p[105] = 0.95
    out = {
        "col_y_prob": col_p.astype(np.float32),
        "exist_prob": exist_p,
        "drop_prob": drop_p,
        "censor_hm_prob": np.zeros((H, W), dtype=np.float32),
    }
    calib = AxisCalibration(
        x_slope=0.1, x_intercept=0.0, y_slope=-1.0 / 99.0, y_intercept=1.0,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=5, y_inliers=5,
    )
    arm = decode_stage3_output(
        out=out,
        panel_rgb=np.full((H, W, 3), 255, dtype=np.uint8),
        crop_x0=0, crop_y0=0, calib=calib, curve_type="survival",
        arm_id=0, label="Arm 1", color_rgb=(0, 0, 0), prompt_source="pass1_seed",
    )
    assert float(np.min(arm.values)) < 0.05


def test_m5_tail_censoring_scales_to_shrinking_risk_set() -> None:
    """Tail censoring with no ticks must scale with n_tail/n_bar rather than applying raw prior count rate."""
    # Heavy early censoring (1000 -> 200 -> 40 over [0, 20]), small n_tail=40 over [20, 30] with flat survival
    t = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
    s = np.array([1.0, 0.90, 0.80, 0.70, 0.60, 0.45, 0.30])
    res = reconstruct_ipd_constrained(
        times=t, survival=s,
        risk_times=[0.0, 10.0, 20.0],
        n_risk=[1000, 200, 40],
        curve_type="survival",
    )
    # Previously raw count rate ~38/yr * 10yr = 380 -> clipped to 40, wiping out ALL 40 tail subjects as censored (0 tail events)!
    # With risk-set-scaled censoring hazard (~0.10/yr -> ~65% censored over 10yr), remaining risk set reproduces the drop (~5+ events)!
    tail_ev = int(((res.ipd["time"] > 20.0) & (res.ipd["status"] == 1)).sum())
    tail_cens_before_end = int(((res.ipd["time"] > 20.0) & (res.ipd["time"] < 29.99) & (res.ipd["status"] == 0)).sum())
    assert tail_ev >= 4
    assert tail_cens_before_end < 35
    assert res.km_mae < 0.05


# ---------------------------------------------------------------------------
# M7: Monochrome line-style matching, comparator similarity, margin & n_init_hint
# ---------------------------------------------------------------------------

def test_m7_monochrome_solid_vs_dashed_legend_matching() -> None:
    """Two all-black curves (solid vs dashed) must match their respective monochrome legend swatches."""
    img = Image.new("RGB", (400, 260), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Swatch 0 (solid black) at y=25, Swatch 1 (dashed black) at y=55
    draw.line([(20, 25), (70, 25)], fill=(0, 0, 0), width=2)
    for x in range(20, 70, 10):
        draw.line([(x, 55), (min(x + 4, 70), 55)], fill=(0, 0, 0), width=2)

    # Arm 0 drawn DASHED at y=130 across x=60..340; Arm 1 drawn SOLID at y=180 across x=60..340
    for x in range(60, 340, 10):
        draw.line([(x, 130), (min(x + 4, 340), 130)], fill=(0, 0, 0), width=2)
    draw.line([(60, 180), (340, 180)], fill=(0, 0, 0), width=2)

    swatches = [BBox(x1=18, y1=18, x2=72, y2=32), BBox(x1=18, y1=48, x2=72, y2=62)]
    legend_tokens = [
        OCRToken(text="Alendronate (n=400)", box=BBox(x1=80, y1=18, x2=210, y2=32), confidence=0.98),
        OCRToken(text="Placebo (n=410)", box=BBox(x1=80, y1=48, x2=180, y2=62), confidence=0.98),
    ]
    arm_dashed = ExtractedArm(
        arm_id=0, label="Arm 1",
        steps_px=[(60.0, 130.0), (340.0, 130.0)],
        times=np.array([0.0, 36.0]), values=np.array([0.0, 0.1]),
        color_rgb=(0, 0, 0), prompt_source="pass1_seed",
    )
    arm_solid = ExtractedArm(
        arm_id=1, label="Arm 2",
        steps_px=[(60.0, 180.0), (340.0, 180.0)],
        times=np.array([0.0, 36.0]), values=np.array([0.0, 0.2]),
        color_rgb=(0, 0, 0), prompt_source="pass1_seed",
    )
    _match_traced_arms_to_legend([arm_dashed, arm_solid], img, swatches, legend_tokens)
    assert arm_dashed.label == "Placebo (n=410)"
    assert arm_dashed.n_init_hint == 410
    assert arm_solid.label == "Alendronate (n=400)"
    assert arm_solid.n_init_hint == 400


def test_m7_comparator_similarity_margin_n_hint_and_floating_regex() -> None:
    """Comparator polarity, runner-up margin, n_init_hint matching, and clinical duration labels must all work."""
    # 1. Comparator polarity (fixes onc__empower_fig3 PD-L1 >=1% vs <1% collision!)
    assert _text_similarity("Cemiplimab, PD-L1 ≥1%", "Cemiplimab, PD-L1 >=1%") == pytest.approx(1.0)
    assert _text_similarity("Cemiplimab, PD-L1 ≥1%", "Cemiplimab, PD-L1 <1%") < 0.60
    assert _text_similarity("HER2+", "HER2-") < 0.60

    # 2. Floating regex accepts duration regimens, rejects axis captions
    assert not _NON_ARM_FLOATING_RE.search("Chemo (6 months)")
    assert not _NON_ARM_FLOATING_RE.search("Tamoxifen 5 years")
    assert _NON_ARM_FLOATING_RE.search("Time (Months)")
    assert _NON_ARM_FLOATING_RE.search("Months")
    assert _NON_ARM_FLOATING_RE.search("Time from randomization (months)")
    assert _NON_ARM_FLOATING_RE.search("Follow-up (years)")

    # 3. Runner-up margin flags near-tied labels ('Treatment Arm' vs 'Treatment Arm A' / 'Treatment Arm B': t_sim=0.93, margin=0.0!)
    rt_tie = ParsedRiskTable(
        timepoints=[0.0, 12.0],
        row_labels=["Treatment Arm A", "Treatment Arm B"],
        n_risk_matrix=[[100, 70], [100, 70]],
    )
    a0 = ExtractedArm(0, "Treatment Arm", [(0, 0), (10, 10)], np.array([0.0, 12.0]), np.array([1.0, 0.7]))
    a1 = ExtractedArm(1, "Treatment Arm", [(0, 0), (10, 10)], np.array([0.0, 12.0]), np.array([1.0, 0.7]))
    matches_tie = match_arms_to_risk_table([a0, a1], rt_tie)
    assert all(m.needs_review for m in matches_tie)
    assert all("ambiguous_text_match" in m.match_reason for m in matches_tie)

    # 4. n_init_hint resolves generic labels unambiguously when risk-table N0 differs
    rt_n = ParsedRiskTable(
        timepoints=[0.0, 12.0],
        row_labels=["Row A", "Row B"],
        n_risk_matrix=[[410, 280], [206, 140]],
    )
    b0 = ExtractedArm(0, "Arm 1", [(0, 0), (10, 10)], np.array([0.0, 12.0]), np.array([1.0, 0.7]), n_init_hint=206)
    b1 = ExtractedArm(1, "Arm 2", [(0, 0), (10, 10)], np.array([0.0, 12.0]), np.array([1.0, 0.7]), n_init_hint=410)
    matches_n = match_arms_to_risk_table([b0, b1], rt_n)
    by_id = {m.arm_id: m for m in matches_n}
    assert by_id[0].risk_row_idx == 1 and by_id[0].needs_review is False
    assert by_id[1].risk_row_idx == 0 and by_id[1].needs_review is False


# ---------------------------------------------------------------------------
# M19, M4, m13, m15: Cumhaz round-trip export, Greenwood S==0 CI, valid JSON
# ---------------------------------------------------------------------------

def test_m19_m4_m15_cumhaz_export_recalibration_and_strict_json(tmp_path: Path) -> None:
    """Nelson-Aalen cumhaz must export H(t)=-ln(S) under landmark_H_*, survive recalibration, and write valid JSON."""
    t_vals = np.array([0.0, 6.0, 12.0, 18.0, 24.0])
    h_vals = np.array([0.0, 0.30, 0.70, 1.15, 1.60])  # H(t) > 1.0!
    calib = AxisCalibration(
        x_slope=0.1, x_intercept=0.0, y_slope=-0.02, y_intercept=2.0,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=5, y_inliers=5,
        is_cumhaz=True,
    )
    px_x, px_y = calib.data_to_px(t_vals, h_vals)
    arm0 = ExtractedArm(
        arm_id=0, label="Cohort A",
        steps_px=list(zip(px_x.tolist(), px_y.tolist())),
        times=t_vals, values=h_vals,
    )
    rt = ParsedRiskTable(timepoints=[0.0, 12.0, 24.0], row_labels=["Cohort A"], n_risk_matrix=[[200, 100, 40]])
    state = DigitizationState(
        source_path=None, source_kind="raster_ml",
        image=Image.new("RGB", (300, 140), (255, 255, 255)),
        calibration=calib, curve_type="cuminc",
        risk_table=rt, extracted_arms=[arm0],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(
        state,
        x_ticks_obs=[TickObservation(0.0, "0", 0.0), TickObservation(240.0, "24", 24.0)],
        y_ticks_obs=[TickObservation(100.0, "0", 0.0), TickObservation(50.0, "1", 1.0), TickObservation(0.0, "2", 2.0)],
        arm_to_risk_row={0: 0},
        landmark_times=[12.0, 24.0],
    )
    # M4 fix: recalibration preserved is_cumhaz=True AND y_scale='proportion' (not flipped to 'percent'!)
    assert state.calibration is not None
    assert state.calibration.is_cumhaz is True
    assert state.calibration.y_scale == "proportion"

    written = export_outputs(state, tmp_path)
    arms_df = pd.read_csv(written["summary_arms_csv"])
    assert "landmark_H_12" in arms_df.columns
    assert "landmark_H_24" in arms_df.columns
    assert "landmark_F_12" not in arms_df.columns
    assert float(arms_df.loc[0, "landmark_H_24"]) == pytest.approx(1.60, abs=0.12)

    # Strict RFC-8259 JSON check (no NaN/Infinity!) + provenance & fit diagnostics present
    raw_json = written["summary_json"].read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    payload = json.loads(raw_json)
    assert payload["effective_curve_type"] == "cumhaz"
    assert "review_reasons" in payload
    assert "recalibrated_axes" in payload["edit_provenance"]
    assert payload["arm_summaries"][0]["km_mae"] is not None
    assert payload["direct_curve_summaries"][0]["landmarks"]["24"] == pytest.approx(1.60, abs=0.05)


def test_m13_greenwood_ci_nan_at_s_zero_and_cox_final_info() -> None:
    """KM CI at S==0 must be NaN (like R survfit) so upper median CI stays None when not crossed before S==0."""
    # Small cohort where survival drops to 0.55 then jumps straight to 0.0 at t=10
    times = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 10.0, 10.0, 10.0])
    status = np.array([1, 0, 1, 0, 1, 1, 1, 1], dtype=np.int32)
    km = fit_kaplan_meier(times, status)
    assert km["survival"][-1] == pytest.approx(0.0)
    assert math.isnan(float(km["ci_lower"][-1]))
    assert math.isnan(float(km["ci_upper"][-1]))

    df_arm = pd.DataFrame({"arm_id": 0, "arm_label": "A", "time": times, "status": status})
    st = compute_arm_summary(df_arm)
    assert st.median == pytest.approx(10.0)
    # Upper 95% CI curve never dropped <= 0.5 before S hit 0 (where CI is NaN), so upper CI must be None (NR)!
    assert st.median_ci_upper is None

    # Cox PH sanity check & convergence flag
    t0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    e0 = np.array([1, 1, 1, 1, 1, 1, 0, 0])
    t1 = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
    e1 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    hr, lo, hi, pval = cox_ph_two_arms(t0, e0, t1, e1)
    assert 0.0 < lo < hr < hi
    assert 0.0 <= pval <= 1.0
    df_two = pd.concat([
        pd.DataFrame({"arm_id": 0, "arm_label": "Ref", "time": t0, "status": e0}),
        pd.DataFrame({"arm_id": 1, "arm_label": "Comp", "time": t1, "status": e1}),
    ], ignore_index=True)
    _, pw = compute_study_summary(df_two, ref_arm_id=0)
    assert len(pw) == 1 and pw[0].cox_converged is True and pw[0].cox_separated is False
