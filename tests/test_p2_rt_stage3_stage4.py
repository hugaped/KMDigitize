"""Unit tests for P2 general Stage 2 risk-table, Stage 3 decoding/re-seeding, and Stage 4 IPD guardrails."""

from __future__ import annotations

import numpy as np

from kmdigitize.ml.decoding.step_decoder import decode_monotonic_step_curve
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, parse_risk_cell, parse_risk_table_tokens
from kmdigitize.pipeline import (
    DigitizationState,
    ExtractedArm,
    KMDigitizePipeline,
    _detect_horizontal_50pct_ref_line,
    _is_spurious_stage3_arm,
)
from kmdigitize.schema import BBox


def test_parse_risk_cell_clipped_paren_and_interleaved_cumevents_rows() -> None:
    """Risk-table parser must tolerate OCR-clipped trailing ')', drop noisy 1-cell header rows,
    and skip per-arm inline 'Cumulative no. of events' rows without stopping the next arm!
    """
    assert parse_risk_cell("171 (0)") == (171, 0)
    assert parse_risk_cell("171 (0") == (171, 0)
    assert parse_risk_cell("171 (") == (171, None)
    assert parse_risk_cell("27.3") == (None, None)

    tick_xs = [200.0, 300.0, 400.0, 500.0]
    tick_vs = [0.0, 2.0, 4.0, 6.0]
    tokens = [
        # Stray header row with a single noise '0'
        OCRToken("No at t Risk", BBox(x1=20, y1=10, x2=130, y2=24)),
        OCRToken("0", BBox(x1=495, y1=10, x2=505, y2=24)),
        # Arm 1 header + inline Cumulative no. of events row + No. at risk row (JAMA/NEJM layout)
        OCRToken("Placebo Group", BBox(x1=20, y1=40, x2=140, y2=54)),
        OCRToken("Cumulative no. of events", BBox(x1=20, y1=64, x2=170, y2=78)),
        OCRToken("60", BBox(x1=295, y1=64, x2=315, y2=78)),
        OCRToken("160", BBox(x1=395, y1=64, x2=420, y2=78)),
        OCRToken("295", BBox(x1=495, y1=64, x2=520, y2=78)),
        OCRToken("No. at risk", BBox(x1=20, y1=88, x2=120, y2=102)),
        OCRToken("500", BBox(x1=195, y1=88, x2=220, y2=102)),
        OCRToken("440", BBox(x1=295, y1=88, x2=320, y2=102)),
        OCRToken("340", BBox(x1=395, y1=88, x2=420, y2=102)),
        OCRToken("205", BBox(x1=495, y1=88, x2=520, y2=102)),
        # Arm 2 header + inline Cumulative no. of events row + No. at risk row
        OCRToken("Treatment Group", BBox(x1=20, y1=120, x2=150, y2=134)),
        OCRToken("Cumulative no. of events", BBox(x1=20, y1=144, x2=170, y2=158)),
        OCRToken("40", BBox(x1=295, y1=144, x2=315, y2=158)),
        OCRToken("110", BBox(x1=395, y1=144, x2=420, y2=158)),
        OCRToken("190", BBox(x1=495, y1=144, x2=520, y2=158)),
        OCRToken("No. at risk", BBox(x1=20, y1=168, x2=120, y2=182)),
        OCRToken("510", BBox(x1=195, y1=168, x2=220, y2=182)),
        OCRToken("470", BBox(x1=295, y1=168, x2=320, y2=182)),
        OCRToken("400", BBox(x1=395, y1=168, x2=420, y2=182)),
        OCRToken("310", BBox(x1=495, y1=168, x2=520, y2=182)),
    ]
    rt = parse_risk_table_tokens(tokens, tick_xs, tick_vs, panel_left_x=200.0)
    assert len(rt.n_risk_matrix) == 2
    assert rt.n_risk_matrix[0] == [500, 440, 340, 205]
    assert rt.n_risk_matrix[1] == [510, 470, 400, 310]
    assert "Placebo" in rt.row_labels[0]
    assert "Treatment" in rt.row_labels[1]


def test_step_decoder_bridges_monotonic_occlusion_gap_and_ignores_tiny_blip() -> None:
    """Monotonic step decoder must bridge substantive active runs separated by an occlusion gap
    (e.g. curve crossing / annotation) while still ignoring tiny isolated edge noise blips.
    """
    H, W = 128, 400
    col_y_prob = np.full((H, W), 1e-5, dtype=np.float64)
    # Clean descending survival curve from y=10 (x=10) down to y=95 (x=320)
    for x in range(10, 325):
        yc = int(round(10 + 85 * (x - 10) / 315.0))
        col_y_prob[max(0, yc - 1) : min(H, yc + 2), x] = 0.33
    # Tiny 3-col noise blip at far right x=390..392 at non-monotonic y=20
    col_y_prob[19:22, 390:393] = 0.33
    col_y_prob /= col_y_prob.sum(axis=0, keepdims=True)

    exist_prob = np.zeros(W, dtype=np.float64)
    exist_prob[10:90] = 0.92     # Left substantive run (80 cols)
    # Occlusion gap x=90..150 (60 cols > old fixed 12-col limit!)
    exist_prob[150:320] = 0.94   # Right substantive run (170 cols)
    exist_prob[390:393] = 0.95   # Tiny 3-col edge blip -> MUST NOT merge!

    dec = decode_monotonic_step_curve(col_y_prob, exist_prob, curve_type="survival")
    ac = np.where(dec.active_cols)[0]
    assert int(ac[0]) == 10
    assert int(ac[-1]) == 319  # Bridged [10..89] + [150..319] cleanly, excluded blip at 390!


def test_detect_horizontal_50pct_ref_line_and_spurious_arm_rejection() -> None:
    """Verify 50% horizontal dotted reference-line detection and spurious floating/dead-seed rejection."""
    panel = np.full((300, 500, 3), 255, dtype=np.uint8)
    # Dotted horizontal reference line at y=150 (S=50%) from x=5 to x=480
    for x in range(5, 480, 6):
        panel[149:151, x : x + 3] = 80
    calib = AxisCalibration(
        x_slope=0.1,
        x_intercept=0.0,
        y_slope=-100.0 / 260.0,
        y_intercept=100.0 + (100.0 / 260.0) * 20.0,
        x_residual_px=0.2,
        y_residual_px=0.2,
        y_scale="percent",
        x_inliers=5,
        y_inliers=5,
    )
    # At y=150 -> S = 100 - 100*(150-20)/260 = 50.0%
    y50 = _detect_horizontal_50pct_ref_line(panel, crop_y0=0, calib=calib)
    assert y50 is not None and abs(y50 - 150.0) < 1.5

    # Clean panel without a 50% line must return None
    clean_panel = np.full((300, 500, 3), 255, dtype=np.uint8)
    assert _detect_horizontal_50pct_ref_line(clean_panel, crop_y0=0, calib=calib) is None

    # Spurious floating horizontal table rule at x=[550..950] of W=1024, flat y=87%
    from kmdigitize.ml.decoding.step_decoder import DecodedArmCurve

    ac_flat = np.zeros(1024, dtype=bool)
    ac_flat[550:950] = True
    arm_rule = ExtractedArm(
        arm_id=0,
        label="Arm 1",
        steps_px=[(550.0, 50.0), (950.0, 50.0)],
        times=np.array([27.0, 48.0]),
        values=np.array([86.8, 86.7]),
        prompt_source="pass1_seed",
        seed_xy_panel=(700.0, 50.0),
        decoded=DecodedArmCurve(steps_px=[(550.0, 50.0), (950.0, 50.0)], y_per_col=np.full(1024, 50.0), active_cols=ac_flat, censor_px=[]),
    )
    out_ok = {"exist_prob": np.ones(1024, dtype=np.float32)}
    assert _is_spurious_stage3_arm(arm_rule, out_ok, calib, "survival", dec_w=1024) == "floating_horizontal_rule"

    # Valid curve starting near origin must NOT be flagged
    ac_real = np.zeros(1024, dtype=bool)
    ac_real[10:900] = True
    arm_real = ExtractedArm(
        arm_id=1,
        label="Arm 2",
        steps_px=[(10.0, 20.0), (200.0, 120.0), (900.0, 240.0)],
        times=np.array([0.2, 10.0, 45.0]),
        values=np.array([99.5, 60.0, 12.0]),
        prompt_source="pass1_seed",
        seed_xy_panel=(500.0, 180.0),
        decoded=DecodedArmCurve(steps_px=[(10.0, 20.0), (200.0, 120.0), (900.0, 240.0)], y_per_col=np.full(1024, 150.0), active_cols=ac_real, censor_px=[]),
    )
    assert _is_spurious_stage3_arm(arm_real, out_ok, calib, "survival", dec_w=1024) is None


def test_stage4_guardrail_skips_late_n0_and_strips_concatenated_spike() -> None:
    """Stage 4 must NOT treat a late non-null risk count (e.g. t=24) as N(0), and must ignore
    non-monotonic OCR-concatenated interior spikes (e.g. 89 -> 121010 -> 45).
    """
    from PIL import Image
    from kmdigitize.ml.stage2_ocr.risk_table import ParsedRiskTable
    from kmdigitize.pipeline import ArmMatchInfo

    pipe = KMDigitizePipeline()
    calib = AxisCalibration(
        x_slope=1.0, x_intercept=0.0, y_slope=-1.0, y_intercept=1.0,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=5, y_inliers=5,
    )
    arm0 = ExtractedArm(
        arm_id=0, label="Arm A", steps_px=[], times=np.array([0.0, 12.0, 24.0, 36.0, 48.0]),
        values=np.array([1.0, 0.75, 0.55, 0.35, 0.20]),
    )
    arm1 = ExtractedArm(
        arm_id=1, label="Arm B", steps_px=[], times=np.array([0.0, 12.0, 24.0, 36.0, 48.0]),
        values=np.array([1.0, 0.65, 0.40, 0.22, 0.10]),
    )
    rt = ParsedRiskTable(
        timepoints=[0.0, 12.0, 24.0, 36.0, 48.0],
        row_labels=["Arm A", "Arm B"],
        n_risk_matrix=[
            [None, None, 29, 15, 6],         # Late first count at t=24 (50% of span) -> MUST skip IPD!
            [100, 121010, 45, 22, 10],       # OCR spike 121010 at t=12 -> MUST strip spike, reconstruct N=100!
        ],
    )
    st = DigitizationState(
        source_path=None,
        source_kind="raster_ml",
        image=Image.new("RGB", (100, 100), (255, 255, 255)),
        calibration=calib,
        risk_table=rt,
        extracted_arms=[arm0, arm1],
        arm_matches=[
            ArmMatchInfo(0, "Arm A", 0, "Arm A", 1.0, "test", False),
            ArmMatchInfo(1, "Arm B", 1, "Arm B", 1.0, "test", False),
        ],
        curve_type="survival",
        start_time=0.0,
    )
    pipe.run_stage4(st)
    # Arm A must be skipped (missing N0 at t=0), Arm B reconstructed with N=100 (spike stripped!)
    assert len(st.arm_results_constrained) == 1
    assert st.arm_results_constrained[0].arm_label == "Arm B"
    assert len(st.arm_results_constrained[0].ipd) == 100
    assert any("missing starting N" in w for w in st.warnings)
    assert any("ignored non-monotonic risk-table spike" in w for w in st.warnings)

    # Also verify 2-sided single-cell dip sanitizer (e.g. 500 -> 43 -> 350 drops ONLY 43, keeps 350!)
    rt_dip = ParsedRiskTable(
        timepoints=[0.0, 12.0, 24.0, 36.0, 48.0],
        row_labels=["Arm A"],
        n_risk_matrix=[[500, 43, 350, 220, 100]],
    )
    st_dip = DigitizationState(
        source_path=None,
        source_kind="raster_ml",
        image=Image.new("RGB", (100, 100), (255, 255, 255)),
        calibration=calib,
        risk_table=rt_dip,
        extracted_arms=[arm0],
        arm_matches=[ArmMatchInfo(0, "Arm A", 0, "Arm A", 1.0, "test", False)],
        curve_type="survival",
        start_time=0.0,
    )
    pipe.run_stage4(st_dip)
    assert len(st_dip.arm_results_constrained) == 1
    assert any("ignored single-cell risk-table dip" in w for w in st_dip.warnings)
    assert not any("ignored non-monotonic risk-table spike" in w for w in st_dip.warnings)


def test_pass1_seeding_ranks_clusters_by_mass_rejecting_small_outlier_swatch() -> None:
    """Over-clustering + cluster-mass ranking in propose_arm_seeds_from_pass1 must prefer two
    large curves over a tiny corner outlier swatch when n_arms_hint=2.
    """
    from kmdigitize.ml.stage3_curves.model import propose_arm_seeds_from_pass1

    H, W = 200, 400
    prob = np.zeros((H, W), dtype=np.float32)
    emb = np.zeros((8, H, W), dtype=np.float32)
    # Tiny top-right outlier swatch (40 pixels, embedding e2) — sits at lowest y (would be pool_idx[0]!)
    prob[10:14, 340:350] = 0.95
    emb[2, 10:14, 340:350] = 1.0
    # Big Arm 1 curve (~1200 pixels, embedding e0)
    prob[60:64, 40:340] = 0.95
    emb[0, 60:64, 40:340] = 1.0
    # Big Arm 2 curve (~1200 pixels, embedding e1)
    prob[140:144, 40:340] = 0.95
    emb[1, 140:144, 40:340] = 1.0

    seeds = propose_arm_seeds_from_pass1(prob, emb, n_arms_hint=2)
    assert len(seeds) == 2
    # Both seeds must land on y~62 and y~142, NOT on the top-right y~12 outlier!
    ys = sorted(s[1] for s in seeds)
    assert 55 <= ys[0] <= 68
    assert 135 <= ys[1] <= 148
