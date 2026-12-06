"""Unit tests for universal Sprint A + Sprint B (v1.6) fixes (F1-F10)."""
from __future__ import annotations

import time
import numpy as np
import pytest

from kmdigitize.eval_benchmark import _load_pred_curves, _load_saved_figure_outputs
from kmdigitize.ml.stage2_ocr.calibration import (
    AxisCalibration,
    TickObservation,
    calibrate_axes,
    detect_cumhaz_from_title,
    detect_percent_from_title,
    parse_tick_number,
)
from kmdigitize.ml.stage2_ocr.risk_table import (
    OCRToken,
    ParsedRiskTable,
    parse_risk_cell,
    parse_risk_table_tokens,
    sanitize_risk_row_with_curve,
)
from kmdigitize.pipeline import (
    DigitizationState,
    ExtractedArm,
    _clean_axis_reference_lines,
    export_outputs,
    match_arms_to_risk_table,
)
from kmdigitize.reconstruction.constrained_ipd import reconstruct_ipd_constrained
from kmdigitize.reconstruction.guyot import _prepare_curve, reconstruct_ipd_guyot
from kmdigitize.schema import BBox


def test_f1_large_n_constrained_and_guyot_fast():
    """F1: Multi-million-patient EHR cohort reconstructs in <5s with exact RT conservation."""
    t = np.linspace(0.0, 34.0, 35)
    f = np.linspace(0.0, 0.06, 35)
    rt = [0.0, 7.0, 14.0, 21.0, 34.0]
    nr = [3_111_159, 2_104_022, 1_341_356, 750_000, 40_000]

    t0 = time.perf_counter()
    res = reconstruct_ipd_constrained(t, f, risk_times=rt, n_risk=nr, curve_type="cuminc")
    dt_c = time.perf_counter() - t0
    assert dt_c < 5.0, f"Large-N constrained IPD too slow: {dt_c:.2f}s"
    assert res.n_reconstructed == 3_111_159
    assert res.risk_table_mae is not None and res.risk_table_mae < 1.0
    assert res.km_mae < 1e-3

    t1 = time.perf_counter()
    g_res = reconstruct_ipd_guyot(t, f, risk_times=rt, n_risk=nr, curve_type="cuminc")
    dt_g = time.perf_counter() - t1
    assert dt_g < 5.0, f"Large-N Guyot IPD too slow: {dt_g:.2f}s"
    assert g_res.n_reconstructed == 3_111_159
    assert g_res.km_mae < 1e-3


def test_f2_implausible_ocr_count_blocked():
    """F2: Merged multi-trillion OCR counts are rejected cleanly without MemoryError."""
    toks = [
        OCRToken(text="Arm A", box=BBox(x1=10, y1=10, x2=70, y2=24)),
        OCRToken(text="7976280911962", box=BBox(x1=90, y1=10, x2=150, y2=24)),
        OCRToken(text="249595", box=BBox(x1=200, y1=10, x2=240, y2=24)),
    ]
    parsed = parse_risk_table_tokens(toks, tick_x_positions=[120.0, 220.0], tick_values=[0.0, 10.0], panel_left_x=100.0)
    assert parsed.n_risk_matrix[0][0] is None
    assert parsed.n_risk_matrix[0][1] == 249595
    assert any("implausible" in w.lower() for w in parsed.warnings)

    with pytest.raises(ValueError, match="safety limit"):
        reconstruct_ipd_constrained(
            np.array([0.0, 10.0]),
            np.array([1.0, 0.8]),
            risk_times=[0.0, 10.0],
            n_risk=[7_976_280_911_962, 100],
        )


def test_f3_f7_y_title_percent_and_cumhaz():
    """F3 & F7: Y-axis title detectors and exact Nelson-Aalen exp(-H(t)) conversion."""
    assert detect_percent_from_title("Cumulative incidence (%)")
    assert not detect_percent_from_title("Survival probability")
    assert detect_cumhaz_from_title("Cumulative Event Hazard")
    assert detect_cumhaz_from_title("Nelson-Aalen cumulative hazard")
    assert not detect_cumhaz_from_title("Cumulative incidence (%)")

    # H(t) > 1.0 must NOT be divided by 100 and must map via exp(-H(t))
    t_out, s_out = _prepare_curve(
        np.array([0.0, 10.0, 20.0]),
        np.array([0.0, 0.5, 1.25]),
        curve_type="cumhaz",
        y_scale="proportion",
    )
    assert np.isclose(s_out[0], 1.0)
    assert np.isclose(s_out[1], np.exp(-0.5), atol=1e-6)
    assert np.isclose(s_out[2], np.exp(-1.25), atol=1e-6)


def test_f4_stata_leading_decimal_recovery_and_no_false_positives():
    """F4: Recover Stata .2..1 and .25/.5/.75 ticks while leaving real 0..10% axes untouched."""
    dummy_x = [TickObservation(px=100.0, raw_text="0"), TickObservation(px=500.0, raw_text="10")]

    # Case 1: Stata .2..1 with dropped dots and top '1'
    y_stata1 = [
        TickObservation(px=100.0, raw_text="1"),
        TickObservation(px=140.0, raw_text="9"),
        TickObservation(px=180.0, raw_text="8"),
        TickObservation(px=220.0, raw_text="7"),
        TickObservation(px=260.0, raw_text="6."),
        TickObservation(px=300.0, raw_text="5."),
        TickObservation(px=340.0, raw_text="4"),
        TickObservation(px=380.0, raw_text="3"),
        TickObservation(px=420.0, raw_text="2"),
    ]
    cal1 = calibrate_axes(dummy_x, y_stata1)
    assert cal1.y_scale == "proportion"
    assert cal1.y_inliers == 9
    _, y_top = cal1.px_to_data(100.0, 100.0)
    _, y_bot = cal1.px_to_data(100.0, 420.0)
    assert np.isclose(y_top, 1.0, atol=1e-3)
    assert np.isclose(y_bot, 0.2, atol=1e-3)

    # Case 2: Stata 0, .25, .5, .75, 1
    y_stata2 = [
        TickObservation(px=100.0, raw_text="1"),
        TickObservation(px=200.0, raw_text="75"),
        TickObservation(px=300.0, raw_text="5"),
        TickObservation(px=400.0, raw_text="25"),
        TickObservation(px=500.0, raw_text="0"),
    ]
    cal2 = calibrate_axes(dummy_x, y_stata2)
    assert cal2.y_scale == "proportion"
    assert cal2.y_inliers == 5

    # Case 3: Stata 0, .2, .4, .6, .8 with trailing-dot OCR ('6.', '2.')
    y_stata3 = [
        TickObservation(px=100.0, raw_text="8"),
        TickObservation(px=200.0, raw_text="6."),
        TickObservation(px=300.0, raw_text="4"),
        TickObservation(px=400.0, raw_text="2."),
        TickObservation(px=500.0, raw_text="0"),
    ]
    cal3 = calibrate_axes(dummy_x, y_stata3)
    assert cal3.y_scale == "proportion"
    assert np.isclose(cal3.px_to_data(100.0, 100.0)[1], 0.8, atol=1e-3)

    # Negative control: genuine 0, 2, 4, 6, 8, 10% axis must STAY percent!
    y_real_pct = [
        TickObservation(px=100.0, raw_text="10"),
        TickObservation(px=180.0, raw_text="8"),
        TickObservation(px=260.0, raw_text="6"),
        TickObservation(px=340.0, raw_text="4"),
        TickObservation(px=420.0, raw_text="2"),
        TickObservation(px=500.0, raw_text="0"),
    ]
    cal_pct = calibrate_axes(dummy_x, y_real_pct)
    assert cal_pct.y_scale == "percent"
    assert np.isclose(cal_pct.px_to_data(100.0, 100.0)[1], 10.0, atol=1e-3)


def test_f5_f6_comma_decimals_and_3tick_broken_axis():
    """F5 & F6: European decimal commas and 3-tick top-of-axis break (0, 10 // 100)."""
    assert parse_tick_number("0,2") == (0.2, False)
    assert parse_tick_number("1,0") == (1.0, False)

    dummy_x = [TickObservation(px=100.0, raw_text="0"), TickObservation(px=500.0, raw_text="12")]
    # Broken 3-tick axis: 0.0 at y=930, 10.0 at y=480 (53% of height), cap 100.0 at y=80
    y_broken = [
        TickObservation(px=80.0, raw_text="100.0"),
        TickObservation(px=480.0, raw_text="10.0"),
        TickObservation(px=930.0, raw_text="0.0"),
    ]
    cal_b = calibrate_axes(dummy_x, y_broken)
    assert cal_b.y_scale == "percent"
    assert cal_b.y_inlier_mask == [False, True, True]
    assert np.isclose(cal_b.px_to_data(100.0, 480.0)[1], 10.0, atol=1e-3)
    assert np.isclose(cal_b.px_to_data(100.0, 930.0)[1], 0.0, atol=1e-3)

    # Normal unbroken 3-tick axis: 0, 50, 100 must keep all 3 ticks!
    y_lin = [
        TickObservation(px=80.0, raw_text="100"),
        TickObservation(px=505.0, raw_text="50"),
        TickObservation(px=930.0, raw_text="0"),
    ]
    cal_l = calibrate_axes(dummy_x, y_lin)
    assert cal_l.y_inliers == 3


def test_f8_f9_space_thousands_and_survminer_dash_cells():
    """F8 & F9: Space-grouped thousands, survminer '-801869' tick dash, and no cross-column merge."""
    assert parse_risk_cell("215 814") == (215814, None)
    assert parse_risk_cell("1 030 088 (14)") == (1030088, 14)
    assert parse_risk_cell("-801869") == (801869, None)
    assert parse_risk_cell("= 381") == (381, None)

    # Distinct 3-digit columns (248, 200, 131) must NEVER merge across columns
    toks = [
        OCRToken(text="Q1", box=BBox(x1=20, y1=100, x2=60, y2=116)),
        OCRToken(text="248", box=BBox(x1=120, y1=100, x2=180, y2=116)),
        OCRToken(text="200", box=BBox(x1=220, y1=100, x2=280, y2=116)),
        OCRToken(text="131", box=BBox(x1=320, y1=100, x2=380, y2=116)),
    ]
    parsed = parse_risk_table_tokens(toks, tick_x_positions=[150.0, 250.0, 350.0], tick_values=[0.0, 5.0, 10.0], panel_left_x=110.0)
    assert parsed.n_risk_matrix == [[248, 200, 131]]

    # Detached col-0 prefix ('1' + '030 088') SHOULD merge into 1,030,088
    toks2 = [
        OCRToken(text="1", box=BBox(x1=10, y1=100, x2=114, y2=116)),
        OCRToken(text="030 088", box=BBox(x1=118, y1=100, x2=218, y2=116)),
        OCRToken(text="817 314", box=BBox(x1=240, y1=100, x2=330, y2=116)),
    ]
    parsed2 = parse_risk_table_tokens(toks2, tick_x_positions=[158.0, 283.0], tick_values=[0.0, 3.0], panel_left_x=160.0)
    assert parsed2.n_risk_matrix == [[1030088, 817314]]


def test_f10_color_based_arm_to_rt_matching():
    """F10: Color-encoded survminer RT rows match generic Arm 1/2/3 unambiguously in CIE Lab."""
    t = np.array([0.0, 2.0, 4.0, 6.0])
    arms = [
        ExtractedArm(arm_id=0, label="Arm 1", steps_px=[], times=t, values=np.array([1.0, 0.8, 0.7, 0.6]), color_rgb=(210, 60, 70)),
        ExtractedArm(arm_id=1, label="Arm 2", steps_px=[], times=t, values=np.array([1.0, 0.8, 0.7, 0.6]), color_rgb=(50, 110, 190)),
        ExtractedArm(arm_id=2, label="Arm 3", steps_px=[], times=t, values=np.array([1.0, 0.8, 0.7, 0.6]), color_rgb=(40, 160, 100)),
    ]
    rt = ParsedRiskTable(
        timepoints=[0.0, 2.0, 4.0, 6.0],
        row_labels=["Cluster 1", "Cluster 2", "Cluster 3"],
        n_risk_matrix=[[50, 40, 35, 30], [70, 56, 49, 42], [45, 36, 31, 27]],
        row_colors_rgb=[(55, 115, 195), (215, 65, 75), (45, 165, 105)],  # blue, red, green
    )
    matches = match_arms_to_risk_table(arms, rt, curve_type="survival", y_scale="proportion")
    mapping = {m.arm_id: m.risk_row_idx for m in matches}
    assert mapping == {0: 1, 1: 0, 2: 2}
    assert all(not m.needs_review for m in matches)


def test_is_fallback_property_and_cumhaz_loading():
    """AxisCalibration.is_fallback accurately flags 99px fallbacks; cumhaz curves are not clipped to [0,1]."""
    import pandas as pd

    cal_ok = AxisCalibration(0.1, 0.0, -0.002, 1.0, x_residual_px=0.3, y_residual_px=0.2, y_scale="proportion", x_inliers=4, y_inliers=4)
    cal_xfb = AxisCalibration(0.1, 0.0, -0.002, 1.0, x_residual_px=99.0, y_residual_px=0.2, y_scale="proportion", x_inliers=0, y_inliers=4)
    cal_yfb = AxisCalibration(0.1, 0.0, -0.002, 1.0, x_residual_px=0.2, y_residual_px=99.0, y_scale="proportion", x_inliers=4, y_inliers=0)
    assert not cal_ok.is_fallback
    assert cal_xfb.is_fallback
    assert cal_yfb.is_fallback

    df = pd.DataFrame({"arm_id": [0, 0, 0], "arm_label": ["A", "A", "A"], "time": [0.0, 5.0, 10.0], "value": [0.0, 0.8, 1.45]})
    curves_ch = _load_pred_curves(df, y_scale="proportion", is_cumhaz=True)
    assert float(curves_ch[0]["value"][-1]) == pytest.approx(1.45, abs=1e-6)
    curves_ci = _load_pred_curves(df, y_scale="proportion", is_cumhaz=False)
    assert float(curves_ci[0]["value"][-1]) == pytest.approx(1.0, abs=1e-6)


def test_large_n_export_writes_weighted_and_gzip_and_reloads(tmp_path):
    """Mega-cohort (>200k rows) writes ipd_weighted.csv + ipd.csv.gz instead of huge flat CSV and reloads cleanly."""
    import json
    import pandas as pd
    from PIL import Image

    n_rows = 210_000
    ipd_df = pd.DataFrame(
        {
            "arm_id": np.zeros(n_rows, dtype=np.int32),
            "arm_label": "Cohort A",
            "time": np.repeat(np.array([1.0, 2.0, 3.0]), n_rows // 3),
            "status": np.zeros(n_rows, dtype=np.int8),
        }
    )
    cal = AxisCalibration(0.1, 0.0, -0.005, 1.0, 0.1, 0.1, "proportion", 4, 4, is_cumhaz=True)
    st = DigitizationState(
        source_path=None,
        image=Image.new("RGB", (120, 80), (255, 255, 255)),
        source_kind="raster_ml",
        curve_type="cuminc",
        calibration=cal,
        ipd_constrained=ipd_df,
    )
    written = export_outputs(st, tmp_path)
    assert "ipd_csv" not in written
    assert (tmp_path / "ipd_weighted.csv").exists()
    assert (tmp_path / "ipd.csv.gz").exists()
    w_df = pd.read_csv(tmp_path / "ipd_weighted.csv")
    assert int(w_df["weight"].sum()) == n_rows

    summary, reloaded_ipd, _ = _load_saved_figure_outputs(tmp_path)
    assert summary is not None
    assert summary["effective_curve_type"] == "cumhaz"
    assert summary["calibration"]["is_cumhaz"] is True
    assert summary["calibration"]["is_fallback"] is False
    assert reloaded_ipd is not None and len(reloaded_ipd) == n_rows


def test_orphan_footer_row_pruning():
    """Orphan footer noise rows missing N0 (e.g. '[None, None, 199899, None, 8]') are dropped when real arm rows exist."""
    toks = [
        OCRToken(text="Arm A", box=BBox(x1=10, y1=100, x2=80, y2=114)),
        OCRToken(text="78", box=BBox(x1=140, y1=100, x2=160, y2=114)),
        OCRToken(text="22", box=BBox(x1=240, y1=100, x2=260, y2=114)),
        OCRToken(text="10", box=BBox(x1=340, y1=100, x2=360, y2=114)),
        OCRToken(text="2", box=BBox(x1=440, y1=100, x2=460, y2=114)),
        OCRToken(text="Arm B", box=BBox(x1=10, y1=130, x2=80, y2=144)),
        OCRToken(text="29", box=BBox(x1=140, y1=130, x2=160, y2=144)),
        OCRToken(text="10", box=BBox(x1=240, y1=130, x2=260, y2=144)),
        OCRToken(text="3", box=BBox(x1=340, y1=130, x2=360, y2=144)),
        OCRToken(text="0", box=BBox(x1=440, y1=130, x2=460, y2=144)),
        # Spurious footer row (no N0, only 2 stray numbers)
        OCRToken(text="199899", box=BBox(x1=330, y1=170, x2=370, y2=184)),
        OCRToken(text="8", box=BBox(x1=440, y1=170, x2=460, y2=184)),
    ]
    # Spurious footer row (no N0, only 2 stray numbers) AND spurious header row starting at N0=0 ('[0, None, None, 1]')
    toks_extra = toks + [
        OCRToken(text="0", box=BBox(x1=140, y1=70, x2=160, y2=84)),
        OCRToken(text="1", box=BBox(x1=440, y1=70, x2=460, y2=84)),
    ]
    parsed = parse_risk_table_tokens(toks_extra, [150.0, 250.0, 350.0, 450.0], [0.0, 2.0, 4.0, 6.0], panel_left_x=130.0)
    assert len(parsed.n_risk_matrix) == 2
    assert parsed.n_risk_matrix == [[78, 22, 10, 2], [29, 10, 3, 0]]

    # Glued label + N0 + parenthetical '(0)' at col 0 (e.g. 'Docetaxel group 174 (0)')
    toks_g = [
        OCRToken(text="Docetaxel group 174 (0)", box=BBox(x1=10, y1=100, x2=165, y2=116)),
        OCRToken(text="93 (39)", box=BBox(x1=240, y1=100, x2=280, y2=116)),
    ]
    parsed_g = parse_risk_table_tokens(toks_g, [150.0, 260.0], [0.0, 2.0], panel_left_x=140.0)
    assert parsed_g.n_risk_matrix == [[174, 93]]
    assert parsed_g.aux_matrix == [[0, 39]]

    # Negative control for Stata proof_trail_dot: integer 0..8% axis with OCR trailing dots ('2.', '4.') must NOT divide by 10!
    dummy_x = [TickObservation(px=100.0, raw_text="0"), TickObservation(px=500.0, raw_text="20")]
    y_pct8 = [
        TickObservation(px=50.0, raw_text="8"),
        TickObservation(px=100.0, raw_text="7"),
        TickObservation(px=150.0, raw_text="6"),
        TickObservation(px=200.0, raw_text="5"),
        TickObservation(px=250.0, raw_text="4."),
        TickObservation(px=300.0, raw_text="3"),
        TickObservation(px=350.0, raw_text="2."),
        TickObservation(px=400.0, raw_text="1"),
        TickObservation(px=450.0, raw_text="0"),
    ]
    cal_8 = calibrate_axes(dummy_x, y_pct8)
    assert cal_8.y_scale == "percent"
    assert not any("Stata" in w for w in cal_8.warnings)


def test_sanitize_risk_row_with_curve_repairs_ocr_misreads_and_keeps_valid_rows():
    """Curve-guided KM sanitizer redacts non-monotonic valleys/spikes and KM-impossible interior OCR cells."""
    t_c = np.linspace(0.0, 6.0, 61)
    s_c = 1.0 - 0.10 * (t_c / 6.0)  # Gentle decline 1.00 -> 0.90 (like osteo__ensrud2008_nonvert)

    # 1. Non-monotonic dropped-digit valleys ('433', '2096' before '3572') -> keeps 3572, redacts 433 & 2096
    rt = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    nr_valley = [5057, 4848, 4564, 433, 2096, 3572, 1522]
    clean_v, warns_v = sanitize_risk_row_with_curve(rt, nr_valley, t_c, s_c, arm_label="Placebo")
    assert clean_v == [5057, 4848, 4564, None, None, 3572, 1522]
    assert len(warns_v) == 2

    # 2. Non-monotonic upward OCR spike ('4000' after '3000') -> drops 4000, keeps 3000
    rt2 = [0.0, 2.0, 4.0, 6.0]
    nr_spike = [5000, 3000, 4000, 1500]
    clean_s, warns_s = sanitize_risk_row_with_curve(rt2, nr_spike, t_c, s_c, arm_label="Active")
    assert clean_s == [5000, 3000, None, 1500]
    assert len(warns_s) == 1

    # 3. Monotonic but KM-impossible interior cell: S drops to 0.50 at t=3, so at most ~500 can remain, yet OCR read 920
    s_steep = np.where(t_c < 3.0, 1.0, 0.50)
    clean_env, warns_env = sanitize_risk_row_with_curve([0.0, 3.0, 6.0], [1000, 920, 420], t_c, s_steep, arm_label="Steep")
    assert clean_env == [1000, None, 420]
    assert len(warns_env) == 1

    # 4. Negative control: completely valid KM-consistent row is NEVER modified
    nr_ok = [5057, 4848, 4584, 4333, 4096, 3572, 1522]
    clean_ok, warns_ok = sanitize_risk_row_with_curve(rt, nr_ok, t_c, s_c, arm_label="Clean")
    assert clean_ok == nr_ok
    assert warns_ok == []


def test_clean_axis_reference_lines_removes_dashed_guides_and_preserves_curves():
    """Dashed median/landmark axis-touching guides are erased while crossing KM curves and solid drops stay intact."""
    h, w = 220, 320
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Calibrated axes: x=20..300 -> t=0..28, y=20..200 -> S=1.0..0.0 (y=110 is S=0.50, y=200 is S=0.0)
    cal = AxisCalibration(
        x_slope=28.0 / 280.0,
        x_intercept=-2.0,
        y_slope=-1.0 / 180.0,
        y_intercept=200.0 / 180.0,
        x_residual_px=0.1,
        y_residual_px=0.1,
        y_scale="proportion",
        x_inliers=4,
        y_inliers=4,
    )
    # Draw axes spines
    img[20:201, 20] = 0
    img[200, 20:301] = 0
    # Draw a real solid red survival curve: S=1.0 (x=20..90), drops to S=0.50 (y=110, x=90..180), solid drop to S=0.25 (y=155, x=180..280)
    img[20:22, 20:91] = [200, 30, 30]
    img[20:111, 90:92] = [200, 30, 30]
    img[110:112, 90:181] = [200, 30, 30]
    img[110:156, 180:182] = [200, 30, 30]
    img[155:157, 180:281] = [200, 30, 30]
    # Draw horizontal black dashed 50% reference line from Y-axis (x=22..90) at y=110
    for dx in range(24, 88, 10):
        img[110, dx : dx + 5] = [40, 40, 40]
    # Draw vertical red dashed median drop-line at x=120 from y=112 down to X-axis (y=199), crossing curve at y=110!
    for dy in range(114, 198, 10):
        img[dy : dy + 5, 120:122] = [200, 30, 30]
    # Draw vertical dotted landmark drop-line at x=220 from y=90 down to X-axis (y=199), crossing curve at y=155!
    for dy in range(90, 199, 8):
        img[dy : dy + 3, 220:222] = [30, 30, 30]

    cleaned, y50_p, erased_vxs = _clean_axis_reference_lines(img, crop_x0=0, crop_y0=0, calib=cal)
    assert y50_p is not None and abs(y50_p - 110.0) <= 2.0
    assert len(erased_vxs) == 2
    # Vertical dashed drop-lines away from curve crossings are erased to white
    assert int(cleaned[140, 120].min()) > 240
    assert int(cleaned[180, 220].min()) > 240
    # Horizontal dashed 50% line strictly left of curve is erased to white
    assert int(cleaned[110, 45].min()) > 240
    # Real red curve at the crossing points (x=120, y=110) and (x=220, y=155) AND solid drop riser (x=180, y=130) are 100% preserved!
    assert int(cleaned[110, 120, 0]) > 180 and int(cleaned[110, 120, 1]) < 60
    assert np.array_equal(cleaned[155, 220], img[155, 220]) and int(cleaned[155, 220].max()) < 60
    assert int(cleaned[130, 180, 0]) > 180 and int(cleaned[130, 180, 1]) < 60
