"""Regression tests for Wave 3: C4 PMC miner schema, H9 large-registry exact N, arm-match polish, and Streamlit app helpers."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from kmdigitize.app import (
    build_export_zip_bytes,
    dataframe_to_risk_table,
    dataframe_to_ticks,
    parse_landmark_text,
    render_crop_preview,
    render_seed_crosshair_preview,
    risk_table_to_dataframe,
    ticks_to_dataframe,
)
from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier, simulate_study
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, TickObservation
from kmdigitize.ml.stage2_ocr.risk_table import ParsedRiskTable
from kmdigitize.pipeline import (
    DigitizationState,
    ExtractedArm,
    KMDigitizePipeline,
    match_arms_to_risk_table,
)
from kmdigitize.schema import BBox, save_sample_bundle, validate_sample_bundle
from kmdigitize.vector_pdf.extractor import VectorArmResult, VectorKMExtraction
from kmdigitize.vector_pdf.pmc_miner import _extraction_to_metadata


def test_c4_pmc_miner_metadata_validates_and_matches_schema(tmp_path: Path) -> None:
    """C4: Mined VectorKMExtraction converts cleanly into unified SampleMetadata and passes validate_sample_bundle."""
    calib = AxisCalibration(
        x_slope=0.1,
        x_intercept=-10.0,   # px=100 -> t=0, px=400 -> t=30
        y_slope=-0.005,
        y_intercept=1.25,    # px=50 -> S=1.0, px=250 -> S=0.0
        x_residual_px=0.0,
        y_residual_px=0.0,
        y_scale="proportion",
        x_inliers=5,
        y_inliers=5,
    )
    ext = VectorKMExtraction(
        is_vector_km=True,
        confidence=0.95,
        curve_type="survival",
        calibration=calib,
        plot_panel=BBox(x1=100.0, y1=50.0, x2=400.0, y2=250.0),
        arms=[
            VectorArmResult(
                arm_index=0,
                label="Drug A",
                color_hex="#1f77b4",
                dashes="solid",
                times=np.array([0.0, 10.0, 20.0, 30.0]),
                survivals=np.array([1.0, 0.85, 0.70, 0.60]),
                censoring_times=np.array([15.0, 25.0]),
                n_segments=12,
            ),
            VectorArmResult(
                arm_index=1,
                label="Placebo",
                color_hex="#d62728",
                dashes="dashed",
                times=np.array([0.0, 10.0, 20.0, 30.0]),
                survivals=np.array([1.0, 0.75, 0.50, 0.35]),
                censoring_times=np.array([12.0]),
                n_segments=10,
            ),
        ],
        risk_table_times=[0.0, 15.0, 30.0],
        risk_table_rows=[[120, 90, 50], [118, 76, 30]],
    )

    img_w, img_h = 600, 400
    meta = _extraction_to_metadata(
        ext,
        sample_id="pmc_test_01",
        img_w=img_w,
        img_h=img_h,
        scale_x=1.0,
        scale_y=1.0,
        crop_x0=0.0,
        crop_y0=0.0,
    )
    assert meta.layout.plot_panel.x1 == 100.0
    assert len(meta.arms) == 2
    assert meta.arms[0].color_rgb == (31, 119, 180)
    assert meta.arms[0].n_init == 120
    assert len(meta.arms[0].censoring) == 2
    assert meta.risk_table.present is True

    # Write full sample bundle and verify validate_sample_bundle passes with 0 errors
    sdir = tmp_path / "pmc_test_01"
    sdir.mkdir(parents=True)
    Image.new("RGB", (img_w, img_h), (255, 255, 255)).save(sdir / meta.image_file)
    arm_masks = np.zeros((2, img_h, img_w), dtype=np.uint8)
    arm_masks[0, 60, 100:400] = 255
    arm_masks[1, 120, 100:400] = 255
    censor_kps = np.array(
        [[cp.px_x, cp.px_y, float(a.arm_id)] for a in meta.arms for cp in a.censoring],
        dtype=np.float32,
    )
    save_sample_bundle(sdir, meta, arm_masks=arm_masks, censor_keypoints=censor_kps)
    errors = validate_sample_bundle(sdir)
    assert errors == [], f"Mined bundle failed schema validation: {errors}"


def test_h9_large_registry_simulates_exact_full_n_and_fast_km() -> None:
    """H9: large_registry studies simulate full exact N (no n_sim=750 scaling mismatch) and fast O(N log N) KM matches."""
    found_large = False
    for seed in range(100, 160):
        study = simulate_study(np.random.default_rng(seed), hard_case=False)
        if "large_n_registry" in study.difficulty_tags:
            found_large = True
            for arm in study.arms:
                arm_df = study.ipd[study.ipd["arm_id"] == arm.arm_id]
                assert len(arm_df) == arm.n_init, f"Expected full N={arm.n_init} rows in IPD, got {len(arm_df)}"
                assert study.risk_counts[arm.arm_id][0] == arm.n_init
            break
    assert found_large, "Did not sample a large_registry cohort in seeds 100..159"

    # Also verify vectorized O(N log N) fit_kaplan_meier exactness on tied times
    t = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 5.0])
    s = np.array([1, 1, 0, 1, 0, 1])
    km = fit_kaplan_meier(t, s, start_time=0.0)
    # t=1: 1/6 -> 5/6; t=2: 1/5 -> 4/6 (then 1 censored -> n=3); t=4: 1/3 -> 4/9; t=5: 1/2 -> 2/9
    assert np.allclose(km["survival"], [1.0, 5 / 6, 4 / 6, 4 / 9, 2 / 9], atol=1e-12)


def test_shared_censoring_arm_match_and_drop_arm_ids() -> None:
    """Shared-censoring retention aligns higher-S arms with higher-n_risk rows (e.g. CheckMate 816 TTDM) and drop_arm_ids works."""
    # Upper arm (S: 1.0 -> 0.86 -> 0.76), Lower arm (S: 1.0 -> 0.76 -> 0.57) under ~35% shared administrative censoring
    arm_upper = ExtractedArm(
        arm_id=0, label="Arm 1", steps_px=[(0.0, 0.0), (24.0, 24.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([100.0, 86.0, 76.0]),
    )
    arm_lower = ExtractedArm(
        arm_id=1, label="Arm 2", steps_px=[(0.0, 0.0), (24.0, 43.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([100.0, 76.0, 57.0]),
    )
    rt = ParsedRiskTable(
        timepoints=[0.0, 12.0, 24.0],
        row_labels=["Nivo + Chemo", "Chemo"],
        n_risk_matrix=[[179, 138, 89], [179, 120, 64]],
    )
    matches = match_arms_to_risk_table([arm_upper, arm_lower], rt, curve_type="survival", y_scale="percent")
    by_id = {m.arm_id: m for m in matches}
    assert by_id[0].risk_row_idx == 0, f"Upper curve mis-matched to row {by_id[0].risk_row_idx}"
    assert by_id[1].risk_row_idx == 1, f"Lower curve mis-matched to row {by_id[1].risk_row_idx}"
    assert by_id[0].needs_review is True  # Still flags direct-labeled / generic Arm 1 for confirmation!

    # Exercise drop_arm_ids & ref_arm_id in recompute_from_edits
    spurious = ExtractedArm(
        arm_id=2, label="Arm 3 (CI artifact)", steps_px=[(0.0, 5.0), (24.0, 10.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([98.0, 95.0, 92.0]),
    )
    calib = AxisCalibration(
        x_slope=0.1, x_intercept=0.0, y_slope=-0.5, y_intercept=100.0,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="percent", x_inliers=4, y_inliers=4,
    )
    state = DigitizationState(
        source_path=None,
        source_kind="raster_ml",
        image=Image.new("RGB", (300, 220), (255, 255, 255)),
        calibration=calib,
        risk_table=rt,
        extracted_arms=[arm_upper, arm_lower, spurious],
    )
    pipe = KMDigitizePipeline(stage1_detector=None, stage3_extractor=None, ocr=None)  # lazy — not invoked!
    pipe.recompute_from_edits(state, drop_arm_ids=[2], ref_arm_id=1)
    assert [a.arm_id for a in state.extracted_arms] == [0, 1]
    assert state.ipd_constrained is not None and len(state.ipd_constrained) == 358
    assert state.pairwise_comparisons and state.pairwise_comparisons[0].ref_arm_id == 1
    assert state.pairwise_comparisons[0].hazard_ratio < 1.0  # Upper arm vs Lower ref -> HR < 1!


def test_streamlit_app_helpers_and_zip_export() -> None:
    """Verify all offline Streamlit UI data-conversion, preview, and ZIP-export helpers work cleanly."""
    assert parse_landmark_text("12, 24; 36") == [12.0, 24.0, 36.0]
    assert parse_landmark_text("   ") is None

    img = Image.new("RGB", (200, 140), (255, 255, 255))
    cropped_prev = render_crop_preview(img, (0.1, 0.1, 0.8, 0.9))
    assert cropped_prev.size == img.size
    seed_prev = render_seed_crosshair_preview(img, 100.0, 70.0)
    assert seed_prev.size == img.size

    rt = ParsedRiskTable(
        timepoints=[0.0, 12.0, 24.0],
        row_labels=["Drug A", "Control"],
        n_risk_matrix=[[100, 80, 50], [100, 70, 35]],
    )
    df_rt, tps = risk_table_to_dataframe(rt)
    assert tps == [0.0, 12.0, 24.0]
    rt_back = dataframe_to_risk_table(df_rt, tps)
    assert rt_back is not None
    assert rt_back.row_labels == ["Drug A", "Control"]
    assert rt_back.n_risk_matrix == [[100, 80, 50], [100, 70, 35]]

    ticks = [TickObservation(px=20.0, raw_text="0", parsed_value=0.0), TickObservation(px=180.0, raw_text="24", parsed_value=24.0)]
    t_df = ticks_to_dataframe(ticks)
    t_back = dataframe_to_ticks(t_df)
    assert len(t_back) == 2 and t_back[1].parsed_value == 24.0

    # End-to-end ZIP export bundle check
    calib = AxisCalibration(
        x_slope=0.15, x_intercept=-3.0, y_slope=-0.01, y_intercept=1.2,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=2, y_inliers=2,
    )
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A", steps_px=[(20.0, 20.0), (100.0, 40.0), (180.0, 60.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.8, 0.6]),
    )
    rt_demo = ParsedRiskTable([0.0, 12.0, 24.0], ["Drug A"], [[100, 80, 50]])
    state = DigitizationState(
        source_path=Path("demo.png"),
        source_kind="raster_ml",
        image=img,
        calibration=calib,
        risk_table=rt_demo,
        extracted_arms=[arm0],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(state, risk_table=rt_demo)
    zbytes, fmap = build_export_zip_bytes(state)
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = set(zf.namelist())
    assert {"curves.csv", "ipd.csv", "summary_arms.csv", "summary.json", "qc_overlay.png"}.issubset(names)
    assert len(fmap["qc_overlay.png"]) > 1000


def test_streamlit_apptest_renders_all_five_tabs() -> None:
    """Headless Streamlit AppTest verifying both empty startup and full 5-tab active review workspace render with 0 errors."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception, f"Startup render exception: {at.exception}"

    # Inject a realistic digitized 2-arm state and verify all 5 review tabs + downloads render cleanly
    img = Image.new("RGB", (240, 180), (255, 255, 255))
    calib = AxisCalibration(
        x_slope=0.15, x_intercept=-3.0, y_slope=-0.01, y_intercept=1.2,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=2, y_inliers=2,
    )
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A", steps_px=[(20.0, 20.0), (100.0, 35.0), (180.0, 50.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.85, 0.70]),
    )
    arm1 = ExtractedArm(
        arm_id=1, label="Control", steps_px=[(20.0, 20.0), (100.0, 50.0), (180.0, 80.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.70, 0.40]),
    )
    rt = ParsedRiskTable([0.0, 12.0, 24.0], ["Drug A", "Control"], [[100, 80, 50], [100, 65, 30]])
    state = DigitizationState(
        source_path=Path("trial.png"),
        source_kind="raster_ml",
        image=img,
        calibration=calib,
        risk_table=rt,
        extracted_arms=[arm0, arm1],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(state, risk_table=rt, compare_guyot=True)

    at.session_state["km_state"] = state
    at.session_state["km_elapsed"] = 12.3
    at.session_state["km_opts"] = {"compare_guyot": True, "run_ensemble": False, "weights_dir": "weights"}
    at.run()
    assert not at.exception, f"Active 5-tab workspace render exception: {at.exception}"
    assert len(at.tabs) == 5


def test_ux_shared_landmarks_crop_seed_calibration_and_invert_hr() -> None:
    """Verify shared landmark grid across unequal arm lengths, Plotly crop/seed parsers, calibration overlay, and HR invert."""
    from kmdigitize.app import (
        crop_pil_by_frac,
        extract_box_crop_from_plotly_event,
        extract_seed_xy_from_plotly_event,
        format_pairwise_row,
        render_calibration_overlay,
    )
    from kmdigitize.reconstruction.stats import PairwiseComparisonStats

    # 1. Shared landmark timepoints MUST be identical across arms even when arm max follow-ups differ!
    img = Image.new("RGB", (320, 220), (255, 255, 255))
    calib = AxisCalibration(
        x_slope=0.15, x_intercept=-3.0, y_slope=-0.01, y_intercept=1.2,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=4, y_inliers=4,
    )
    arm_short = ExtractedArm(
        arm_id=0, label="Short Arm", steps_px=[(20.0, 20.0), (160.0, 60.0)],
        times=np.array([0.0, 21.3]), values=np.array([1.0, 0.6]),
    )
    arm_long = ExtractedArm(
        arm_id=1, label="Long Arm", steps_px=[(20.0, 20.0), (260.0, 90.0)],
        times=np.array([0.0, 36.7]), values=np.array([1.0, 0.3]),
    )
    state = DigitizationState(
        source_path=Path("test.png"),
        source_kind="raster_ml",
        image=img,
        calibration=calib,
        x_ticks_obs=[TickObservation(px=20.0, raw_text="0", parsed_value=0.0), TickObservation(px=260.0, raw_text="36", parsed_value=36.0)],
        y_ticks_obs=[TickObservation(px=20.0, raw_text="1.0", parsed_value=1.0), TickObservation(px=120.0, raw_text="0.0", parsed_value=0.0)],
        extracted_arms=[arm_short, arm_long],
    )
    pipe = KMDigitizePipeline()
    pipe.run_stage4(state)  # landmark_times=None!
    assert len(state.direct_curve_summaries) == 2
    lm_keys_0 = list(state.direct_curve_summaries[0].landmarks.keys())
    lm_keys_1 = list(state.direct_curve_summaries[1].landmarks.keys())
    assert lm_keys_0 == lm_keys_1 and len(lm_keys_0) >= 2, f"Landmarks differed between arms: {lm_keys_0} vs {lm_keys_1}"

    # 2. Pan-first & zoomable Plotly calibration plot with boxed value+(px) annotations + data URI helper
    from kmdigitize.app import (
        _make_clickable_plotly_image,
        build_calibration_plotly_figure,
        pil_to_png_data_uri,
        update_pairwise_reference_arm,
    )

    cal_im = render_calibration_overlay(state)
    assert cal_im.width > 100 and cal_im.height > 100
    cal_fig = build_calibration_plotly_figure(state)
    assert cal_fig.layout.dragmode == "pan"
    assert len(cal_fig.data) >= 3  # Image + X-ticks + Y-ticks
    assert len(cal_fig.layout.annotations) == 4  # 2 X-tick + 2 Y-tick boxed labels with (px)
    assert "(20px)" in cal_fig.layout.annotations[0].text
    assert pil_to_png_data_uri(img).startswith("data:image/png;base64,")

    # 3. Locked seed-picker Plotly figure disables zoom/pan/box
    seed_fig = _make_clickable_plotly_image(img, dragmode=False, grid_nx=10, grid_ny=8, lock_view=True)
    assert seed_fig.layout.dragmode is False
    assert seed_fig.layout.xaxis.fixedrange is True
    assert seed_fig.layout.yaxis.fixedrange is True

    # 4. Reference-arm switching updates BOTH Cox HRs and Log-rank statistics across 3 arms
    arm_mid = ExtractedArm(
        arm_id=2, label="Mid Arm", steps_px=[(20.0, 20.0), (220.0, 75.0)],
        times=np.array([0.0, 28.0]), values=np.array([1.0, 0.48]),
    )
    rt3 = ParsedRiskTable(
        timepoints=[0.0, 12.0, 24.0],
        row_labels=["Short Arm", "Long Arm", "Mid Arm"],
        n_risk_matrix=[[100, 75, 50], [100, 60, 25], [100, 68, 38]],
    )
    state3 = DigitizationState(
        source_path=Path("test3.png"),
        source_kind="raster_ml",
        image=img,
        calibration=calib,
        risk_table=rt3,
        extracted_arms=[arm_short, arm_long, arm_mid],
    )
    pipe.recompute_from_edits(state3, risk_table=rt3)
    assert state3.pairwise_comparisons[0].ref_arm_id == 0
    hr_1_vs_0 = next(c.hazard_ratio for c in state3.pairwise_comparisons if c.comp_arm_id == 1)
    lr_1_vs_0 = next(c.logrank_chi2 for c in state3.pairwise_comparisons if c.comp_arm_id == 1)
    update_pairwise_reference_arm(state3, ref_arm_id=1)
    assert all(c.ref_arm_id == 1 for c in state3.pairwise_comparisons)
    c_0_vs_1 = next(c for c in state3.pairwise_comparisons if c.comp_arm_id == 0)
    c_2_vs_1 = next(c for c in state3.pairwise_comparisons if c.comp_arm_id == 2)
    assert abs(c_0_vs_1.hazard_ratio - (1.0 / hr_1_vs_0)) < 1e-3
    assert abs(c_0_vs_1.logrank_chi2 - lr_1_vs_0) < 1e-6
    assert c_2_vs_1.logrank_chi2 >= 0.0 and c_2_vs_1.hazard_ratio > 0.0

    # 5. Click-and-drag Plotly box crop & magnified PIL crop helper
    ev_box = {"selection": {"box": [{"x": [100.0, 400.0], "y": [50.0, 250.0]}], "points": []}}
    frac = extract_box_crop_from_plotly_event(ev_box, img_w=500, img_h=500)
    assert frac == (0.2, 0.1, 0.8, 0.5)
    cropped = crop_pil_by_frac(Image.new("RGB", (500, 500)), frac)
    assert cropped.size == (300, 200)

    # 4. Plotly click seed parser (single click point & tiny box center)
    assert extract_seed_xy_from_plotly_event({"selection": {"points": [{"x": 145.0, "y": 88.0}], "box": []}}) == (145.0, 88.0)
    assert extract_seed_xy_from_plotly_event({"selection": {"box": [{"x": [140.0, 150.0], "y": [80.0, 90.0]}]}}) == (145.0, 85.0)

    # 5. Cox HR formatter & Invert HR toggle
    comp = PairwiseComparisonStats(
        ref_arm_label="Chemo",
        comp_arm_label="Nivo + Chemo",
        hazard_ratio=0.50,
        hr_ci_lower=0.25,
        hr_ci_upper=0.80,
        cox_p_value=0.004,
        logrank_chi2=8.1,
        logrank_p_value=0.0044,
    )
    row_std = format_pairwise_row(comp, invert=False)
    assert row_std["Contrast (Arm vs Ref)"] == "Nivo + Chemo vs Chemo"
    assert row_std["Cox HR"] == "0.50" and row_std["95% CI"] == "0.25–0.80"
    row_inv = format_pairwise_row(comp, invert=True)
    assert row_inv["Contrast (Arm vs Ref)"] == "Chemo vs Nivo + Chemo"
    assert row_inv["Cox HR"] == "2.00" and row_inv["95% CI"] == "1.25–4.00"


def test_monotonic_x_tick_filtering_and_pixel_locked_qc_layers() -> None:
    """Verify non-monotonic OCR misreads ('3, 2, 15, 18, 2') are rejected & pixel-locked QC toggles keep identical size."""
    from kmdigitize.ml.stage2_ocr.calibration import calibrate_axes
    from kmdigitize.pipeline import render_qc_overlay

    # Exact user-reported failure case: ticks at 3, 12 (read '2'), 15, 18, 21 (read '2')
    x_obs = [
        TickObservation(px=130.0, raw_text="3", parsed_value=3.0),
        TickObservation(px=220.0, raw_text="2", parsed_value=2.0),
        TickObservation(px=250.0, raw_text="15", parsed_value=15.0),
        TickObservation(px=280.0, raw_text="18", parsed_value=18.0),
        TickObservation(px=310.0, raw_text="2", parsed_value=2.0),
    ]
    y_obs = [
        TickObservation(px=40.0, raw_text="100", parsed_value=100.0),
        TickObservation(px=140.0, raw_text="50", parsed_value=50.0),
        TickObservation(px=240.0, raw_text="0", parsed_value=0.0),
    ]
    cal = calibrate_axes(x_obs, y_obs)
    assert cal.x_inlier_mask == [True, False, True, True, False]
    assert cal.x_inliers == 3
    assert cal.x_residual_px < 0.05
    # Verify calibrated linear map predicts exact true values (12 and 21!) at the rejected tick pixels
    t_pred, _ = cal.px_to_data(np.array([220.0, 310.0]), np.array([0.0, 0.0]))
    assert np.allclose(t_pred, [12.0, 21.0], atol=0.05)

    # Verify toggling QC overlay layers on vs off yields EXACT identical output pixel size (zero scale jump!)
    img = Image.new("RGB", (340, 220), (255, 255, 255))
    arm0 = ExtractedArm(
        arm_id=0, label="Arm 1", steps_px=[(40.0, 40.0), (280.0, 120.0)],
        times=np.array([0.0, 18.0]), values=np.array([100.0, 60.0]),
    )
    state = DigitizationState(
        source_path=Path("qc.png"),
        source_kind="raster_ml",
        image=img,
        calibration=cal,
        extracted_arms=[arm0],
    )
    im_all = render_qc_overlay(state, show_digitized=True, show_reconstructed=True, show_panel_box=True)
    im_raw = render_qc_overlay(state, show_digitized=False, show_reconstructed=False, show_panel_box=False)
    assert im_all.size == im_raw.size, f"QC layer toggle changed image size: {im_all.size} vs {im_raw.size}"


def test_pdf_and_multipanel_scanner_splitting_filtering_and_apptest() -> None:
    """Verify multi-panel splitting, table/bar-chart rejection, PyMuPDF pre-screening, and Streamlit scanner UI."""
    from streamlit.testing.v1 import AppTest

    from kmdigitize.app import format_candidate_label, sort_km_candidates
    from kmdigitize.ml.onnx_runners import LayoutDetection, Stage1LayoutResult
    from kmdigitize.pdf_scanner import (
        CandidateKMFigure,
        _deduplicate_panels,
        _sort_panels_reading_order,
        detect_panel_candidates_on_image,
        prescreen_pdf_pages,
        scan_pdf_for_km_candidates,
    )

    def _det(cls_name: str, conf: float, x1: float, y1: float, x2: float, y2: float) -> LayoutDetection:
        return LayoutDetection(cls_id=0, cls_name=cls_name, box=BBox(x1=x1, y1=y1, x2=x2, y2=y2), confidence=conf)

    # 1. Deduplication + 2x2 reading-order sort
    raw_2x2 = [
        _det("plot_panel", 0.90, 520, 420, 920, 740),  # row 2 right
        _det("plot_panel", 0.95, 60, 60, 420, 360),    # row 1 left
        _det("plot_panel", 0.70, 68, 66, 415, 355),    # duplicate of row 1 left
        _det("plot_panel", 0.92, 520, 65, 920, 365),   # row 1 right
        _det("plot_panel", 0.91, 60, 415, 420, 735),   # row 2 left
    ]
    dedup = _deduplicate_panels(raw_2x2, img_w=1000, img_h=800)
    assert len(dedup) == 4
    ordered = _sort_panels_reading_order(dedup)
    assert [(round(d.box.x1), round(d.box.y1)) for d in ordered] == [
        (60, 60), (520, 65), (60, 415), (520, 420)
    ]

    # 2. Stub Stage 1: 2 horizontal panels where panel 0 slightly overshoots + has external right-side legend,
    #    plus a plain text table (0 ticks) and a bar chart (0 x-ticks, 5 y-ticks) -> both non-KM boxes rejected!
    class _StubStage1:
        def __init__(self, dets: list[LayoutDetection]):
            self._dets = dets

        def detect(self, image: Image.Image) -> Stage1LayoutResult:
            return Stage1LayoutResult(plot_panel=self._dets[0].box, all_detections=self._dets)

    dets_multi = [
        # Panel 0 overshoots x2=560 past panel 1's x1=540, but x_axis ends at 380 & right-side legend is 385..455
        _det("plot_panel", 0.92, 50, 40, 560, 260),
        _det("x_axis_region", 0.94, 50, 255, 380, 285),
        _det("y_axis_region", 0.94, 20, 40, 52, 260),
        _det("legend_box", 0.95, 385, 60, 455, 130),
        *[_det("x_tick_spine", 0.90, x, 256, x + 4, 264) for x in (60, 160, 260, 360)],
        *[_det("y_tick_spine", 0.90, 46, y, 54, y + 4) for y in (50, 110, 180, 250)],
        # Panel 1 cleanly at x=540..880
        _det("plot_panel", 0.96, 540, 40, 880, 260),
        _det("x_axis_region", 0.94, 540, 255, 880, 285),
        _det("y_axis_region", 0.94, 510, 40, 542, 260),
        *[_det("x_tick_spine", 0.90, x, 256, x + 4, 264) for x in (550, 650, 750, 850)],
        *[_det("y_tick_spine", 0.90, 536, y, 544, y + 4) for y in (50, 110, 180, 250)],
        # Non-KM table (0 ticks) below -> must be rejected!
        _det("plot_panel", 0.70, 60, 320, 400, 460),
        # Categorical bar chart (0 x-ticks, 5 y-ticks) below right -> must be rejected!
        _det("plot_panel", 0.85, 540, 320, 880, 460),
        *[_det("y_tick_spine", 0.90, 536, y, 544, y + 4) for y in (330, 360, 390, 420, 450)],
    ]
    cands = detect_panel_candidates_on_image(
        Image.new("RGB", (1000, 500), (255, 255, 255)),
        stage1_detector=_StubStage1(dets_multi),
    )
    assert len(cands) == 2, f"Expected exactly 2 valid KM panels (table & bar chart rejected), got {len(cands)}"
    assert cands[0].n_panels_on_page == 2 and cands[1].n_panels_on_page == 2
    # Panel 0 must preserve its external legend (x2 >= 0.455) without crossing into Panel 1's y-axis (x1 <= 0.505)!
    assert cands[0].crop_box_frac[2] >= 0.455
    assert cands[0].crop_box_frac[2] <= cands[1].crop_box_frac[0] + 1e-6

    # 3. Synthetic 3-page PDF pre-screening & full scan (page 1 prose, page 2 raster fig, page 3 vector KM)
    import pymupdf

    doc = pymupdf.open()
    p0 = doc.new_page(width=595, height=842)
    p0.insert_text((72, 100), "Plain clinical introduction paragraph with no plots or images.")

    p1 = doc.new_page(width=595, height=842)
    buf = io.BytesIO()
    Image.new("RGB", (320, 220), (240, 245, 250)).save(buf, format="PNG")
    p1.insert_image(pymupdf.Rect(80, 120, 480, 400), stream=buf.getvalue())

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 90), "Figure 2.\nKaplan-Meier overall survival by treatment arm")
    sh = p2.new_shape()
    for step_i in range(12):
        x0 = 100 + step_i * 25
        y0 = 180 + step_i * 12
        sh.draw_line(pymupdf.Point(x0, y0), pymupdf.Point(x0 + 25, y0))
        sh.draw_line(pymupdf.Point(x0 + 25, y0), pymupdf.Point(x0 + 25, y0 + 12))
    sh.finish(color=(0.1, 0.3, 0.8), width=1.5)
    sh.commit()
    pdf_bytes = doc.tobytes()
    doc.close()

    n_tot, shortlist = prescreen_pdf_pages(pdf_bytes)
    assert n_tot == 3
    assert [s[0] for s in shortlist] == [1, 2], f"Expected pages [1, 2], got {shortlist}"
    assert shortlist[0][2] is False and shortlist[1][2] is True

    # Full scan using stub Stage 1 returning 1 clean KM panel per candidate page
    dets_single = [
        _det("plot_panel", 0.94, 120, 180, 620, 520),
        _det("x_axis_region", 0.92, 120, 515, 620, 555),
        _det("y_axis_region", 0.92, 75, 180, 125, 520),
        _det("risk_table_box", 0.90, 90, 565, 620, 635),
        *[_det("x_tick_spine", 0.90, x, 518, x + 5, 526) for x in (140, 260, 380, 500, 610)],
        *[_det("y_tick_spine", 0.90, 118, y, 126, y + 5) for y in (190, 280, 370, 460, 515)],
    ]
    prog_events: list[tuple[int, int, int, int]] = []
    tot_p, pre_p, pdf_cands = scan_pdf_for_km_candidates(
        pdf_bytes,
        stage1_detector=_StubStage1(dets_single),
        progress_cb=lambda d, t, p1i, f: prog_events.append((d, t, p1i, f)),
    )
    assert tot_p == 3 and pre_p == 2 and len(pdf_cands) == 2
    assert [c.page_index for c in pdf_cands] == [1, 2]
    assert "\n" not in pdf_cands[1].caption_snippet
    assert "Figure 2" in pdf_cands[1].caption_snippet
    assert len(prog_events) == 2 and prog_events[-1] == (2, 2, 3, 2)

    # 4. Sorting, label formatting & Streamlit AppTest interactive candidate browser!
    pdf_cands[0].km_score = 0.62
    pdf_cands[0].confidence_tier = "Medium"
    pdf_cands[1].km_score = 0.97
    pdf_cands[1].confidence_tier = "High"
    by_conf = sort_km_candidates(pdf_cands, mode="confidence")
    assert by_conf[0].page_index == 2
    lbl = format_candidate_label(by_conf[0], 0, 2, is_pdf=True)
    assert "Page 3" in lbl and "[High]" in lbl and "Risk table" in lbl

    at = AppTest.from_file("app.py", default_timeout=20)
    at.session_state["km_scan_candidates"] = pdf_cands
    at.session_state["km_scan_meta"] = {"total_pages": 3, "prescreened_pages": 2, "elapsed_s": 1.2, "is_pdf": True}
    at.session_state["km_scan_selected_id"] = pdf_cands[0].candidate_id
    at.run()
    assert not at.exception, f"Scanner browser AppTest exception: {at.exception}"

    # Clicking "Next Plot ▶" should advance km_scan_selected_id cleanly to the second candidate!
    next_btns = [b for b in at.button if "Next Plot" in b.label]
    assert next_btns, "Expected 'Next Plot ▶' button in candidate browser"
    next_btns[0].click().run()
    assert not at.exception, f"Next Plot click exception: {at.exception}"
    assert at.session_state["km_scan_selected_id"] == pdf_cands[1].candidate_id
    assert at.session_state["km_pdf_page"] == pdf_cands[1].page_index
    assert at.session_state["km_crop_frac"] == pdf_cands[1].crop_box_frac

    # 5. Live end-to-end AppTest clicking "Auto-Detect / Split Panels" (verifies real KMDigitizePipeline.stage1 path!)
    esc_path = Path("benchmarks/pmc_domains/images/cardiology_PMC10966276_ehf214665-fi.jpg")
    if Path("weights/stage1_layout.onnx").exists() and esc_path.exists():
        at_live = AppTest.from_file("app.py", default_timeout=30)
        at_live.run()
        at_live.sidebar.radio[0].set_value("Local Benchmark Example").run()
        esc_opt = next(o for o in at_live.sidebar.selectbox[0].options if "ESC" in o)
        at_live.sidebar.selectbox[0].set_value(esc_opt).run()
        split_btns = [b for b in at_live.button if "Auto-Detect / Split Panels" in b.label]
        assert split_btns, "Expected 'Auto-Detect / Split Panels' button"
        split_btns[0].click().run()
        assert not at_live.exception, f"Live panel scan exception: {at_live.exception}"
        live_cands = at_live.session_state["km_scan_candidates"]
        assert live_cands is not None and len(live_cands) == 3


def test_fix_curves_pin_viterbi_segment_patch_and_apptest_undo() -> None:
    """Verify pin-constrained Viterbi snapping, direct monotonic segment patching, in-place arm fix, and AppTest Undo."""
    from streamlit.testing.v1 import AppTest

    from kmdigitize.app import get_arm_display_label, render_curve_edit_base, render_multi_pin_preview
    from kmdigitize.ml.decoding.step_decoder import (
        decode_monotonic_step_curve,
        eval_step_curve_y_at_x,
        patch_curve_segment_px,
    )
    from kmdigitize.pipeline import _blend_stage3_outputs_near_pins

    # 1. Pin-constrained Viterbi decoder snaps across a crossing AND extends a clipped tail cleanly!
    H, W = 80, 100
    ys = np.arange(H, dtype=np.float64)[:, None]
    col_p = np.full((H, W), 1e-4, dtype=np.float64)
    # Wrong upper branch dominates globally at y=20; true branch splits downward to y=45 after x=45
    col_p += 0.65 * np.exp(-0.5 * ((ys - 20.0) / 2.0) ** 2)
    col_p[:, 45:] += 0.35 * np.exp(-0.5 * ((ys - 48.0) / 2.0) ** 2)
    col_p /= np.sum(col_p, axis=0, keepdims=True)
    exist_p = np.zeros(W, dtype=np.float64)
    exist_p[5:70] = 0.95  # Artificially stops early at x=69

    dec_unpinned = decode_monotonic_step_curve(col_p, exist_p, curve_type="survival")
    assert dec_unpinned.steps_px[-1][0] <= 70.0
    assert abs(dec_unpinned.y_per_col[60] - 20.0) < 3.0  # Followed wrong upper branch

    dec_pinned = decode_monotonic_step_curve(
        col_p,
        exist_p,
        curve_type="survival",
        guide_pins=[(60.0, 48.0), (90.0, 52.0)],
    )
    assert dec_pinned.steps_px[-1][0] >= 90.0  # Tail extended cleanly to pin #2!
    assert abs(dec_pinned.y_per_col[60] - 48.0) <= 2.5  # Snapped to true lower branch!
    assert abs(dec_pinned.y_per_col[90] - 52.0) <= 2.5
    # Verify strict survival monotonicity (non-decreasing y)
    act_y = dec_pinned.y_per_col[dec_pinned.active_cols]
    assert np.all(np.diff(act_y) >= -1e-6)

    # 2. Direct monotonic segment patching (leaves outside untouched, handles tail extension & cuminc!)
    orig_steps = [(0.0, 10.0), (50.0, 30.0), (100.0, 60.0), (150.0, 80.0)]
    patched = patch_curve_segment_px(
        orig_steps,
        [(40.0, 20.0), (80.0, 40.0), (110.0, 50.0)],
        curve_type="survival",
    )
    assert patched[0] == (0.0, 10.0)  # Left untouched!
    assert patched[-1] == (150.0, 80.0)  # Right tail preserved!
    assert abs((eval_step_curve_y_at_x(patched, 80.0) or 0.0) - 40.0) < 1e-6
    assert all(patched[i + 1][1] >= patched[i][1] - 1e-6 for i in range(len(patched) - 1))

    # Tail extension test
    extended = patch_curve_segment_px(orig_steps, [(140.0, 80.0), (195.0, 96.0)], curve_type="survival")
    assert extended[-1] == (195.0, 96.0)

    # CumInc monotonicity test (non-increasing image y)
    ci_orig = [(0.0, 100.0), (60.0, 80.0), (120.0, 60.0)]
    ci_patched = patch_curve_segment_px(ci_orig, [(40.0, 85.0), (90.0, 65.0)], curve_type="cuminc")
    assert all(ci_patched[i + 1][1] <= ci_patched[i][1] + 1e-6 for i in range(len(ci_patched) - 1))

    # 3. Spatial Stage 3 blending preserves old map far from pins & adopts new map at pins
    old_raw = {
        "col_y_prob": col_p.astype(np.float32),
        "exist_prob": exist_p.astype(np.float32),
        "drop_prob": np.zeros(W, dtype=np.float32),
        "censor_hm_prob": np.zeros((H, W), dtype=np.float32),
    }
    col_new = np.full((H, W), 1e-4, dtype=np.float32)
    col_new += np.exp(-0.5 * ((ys - 50.0) / 2.0) ** 2).astype(np.float32)
    col_new /= np.sum(col_new, axis=0, keepdims=True)
    new_raw = {
        "col_y_prob": col_new,
        "exist_prob": np.ones(W, dtype=np.float32),
        "drop_prob": np.zeros(W, dtype=np.float32),
        "censor_hm_prob": np.zeros((H, W), dtype=np.float32),
    }
    blended = _blend_stage3_outputs_near_pins(old_raw, new_raw, pins_dec=[(85.0, 50.0)], sigma_cols=12.0)
    # Near pin (x=85): new peak at y=50 dominates; far from pin (x=15): old peak at y=20 stays dominant!
    assert int(np.argmax(blended["col_y_prob"][:, 85])) == 50
    assert int(np.argmax(blended["col_y_prob"][:, 15])) == 20

    # 4. In-place manual_patch via recompute_from_edits + Streamlit AppTest Patch & Undo round-trip!
    img = Image.new("RGB", (240, 180), (255, 255, 255))
    calib = AxisCalibration(
        x_slope=0.15, x_intercept=-3.0, y_slope=-0.01, y_intercept=1.2,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=2, y_inliers=2,
    )
    arm0_orig_steps = [(20.0, 20.0), (100.0, 35.0), (180.0, 50.0)]
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A", steps_px=list(arm0_orig_steps),
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.85, 0.70]),
    )
    arm1 = ExtractedArm(
        arm_id=1, label="Control", steps_px=[(20.0, 20.0), (100.0, 50.0), (180.0, 80.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.70, 0.40]),
    )
    rt = ParsedRiskTable([0.0, 12.0, 24.0], ["Drug A", "Control"], [[100, 80, 50], [100, 65, 30]])
    state = DigitizationState(
        source_path=Path("fix_test.png"),
        source_kind="raster_ml",
        image=img,
        calibration=calib,
        risk_table=rt,
        extracted_arms=[arm0, arm1],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(state, risk_table=rt)

    # Verify Fix/Add Curves uses the matched Arms & Labels name even when raw arm.label is generic "Arm 1"
    arm0.label = "Arm 1"
    pipe.recompute_from_edits(state, risk_table=rt)
    assert get_arm_display_label(state, 0) == "Drug A"

    # Pure preview helpers work cleanly
    assert render_curve_edit_base(state, focus_arm_id=0).size == img.size
    assert render_multi_pin_preview(img, [(60.0, 28.0), (140.0, 42.0)]).size == img.size

    # Streamlit AppTest: drop 2 pins on Arm 0 -> Patch Segment Directly -> verify in-place edit -> Undo!
    at = AppTest.from_file("app.py", default_timeout=20)
    at.session_state["km_state"] = state
    at.session_state["km_elapsed"] = 5.0
    at.session_state["km_opts"] = {"compare_guyot": False, "run_ensemble": False, "weights_dir": "weights"}
    at.session_state["km_edit_target_arm_id"] = 0
    at.session_state["km_edit_pins"] = [(60.0, 30.0), (140.0, 48.0)]
    at.run()
    assert not at.exception, f"Fix/Add Curves render exception: {at.exception}"

    patch_btns = [b for b in at.button if "Patch Segment Directly" in b.label]
    assert patch_btns, "Expected 'Patch Segment Directly (<0.1s)' button in Fix / Add Curves tab"
    patch_btns[0].click().run()
    assert not at.exception, f"Direct segment patch exception: {at.exception}"

    patched_state = at.session_state["km_state"]
    assert len(patched_state.extracted_arms) == 2  # Replaced IN PLACE (no duplicate arm!)
    assert get_arm_display_label(patched_state, 0) == "Drug A"  # Arms & Labels name preserved!
    assert abs((eval_step_curve_y_at_x(patched_state.extracted_arms[0].steps_px, 140.0) or 0.0) - 48.0) < 1e-6
    assert len(at.session_state["km_curve_undo_stack"]) == 1

    # Click Undo Last Curve Edit -> restores exact original steps_px!
    undo_btns = [b for b in at.button if "Undo Last Curve Edit" in b.label]
    assert undo_btns, "Expected 'Undo Last Curve Edit' button"
    undo_btns[0].click().run()
    assert not at.exception, f"Undo curve edit exception: {at.exception}"
    reverted_state = at.session_state["km_state"]
    assert reverted_state.extracted_arms[0].steps_px == arm0_orig_steps
    assert len(at.session_state["km_curve_undo_stack"]) == 0


def test_zoomable_qc_plotly_and_results_tab_landmarks_guyot_pava() -> None:
    """Verify pan-first zoomable Plotly QC figure and moved Landmarks / Guyot / PAVA controls in Results & Export."""
    from streamlit.testing.v1 import AppTest

    from kmdigitize.app import build_qc_plotly_figure, build_qc_viewer_payload

    img = Image.new("RGB", (260, 180), (255, 255, 255))
    calib = AxisCalibration(
        x_slope=0.15, x_intercept=-3.0, y_slope=-0.01, y_intercept=1.2,
        x_residual_px=0.1, y_residual_px=0.1, y_scale="proportion", x_inliers=2, y_inliers=2,
    )
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A", steps_px=[(20.0, 20.0), (100.0, 35.0), (180.0, 50.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.85, 0.70]),
    )
    arm1 = ExtractedArm(
        arm_id=1, label="Control", steps_px=[(20.0, 20.0), (100.0, 50.0), (180.0, 80.0)],
        times=np.array([0.0, 12.0, 24.0]), values=np.array([1.0, 0.70, 0.40]),
    )
    rt = ParsedRiskTable([0.0, 12.0, 24.0], ["Drug A", "Control"], [[100, 80, 50], [100, 65, 30]])
    state = DigitizationState(
        source_path=Path("qc_zoom.png"),
        source_kind="raster_ml",
        image=img,
        calibration=calib,
        risk_table=rt,
        extracted_arms=[arm0, arm1],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(state, risk_table=rt)

    # 1. Instant client-side PNG+SVG QC viewer payload (compact PNG + vector polylines + dash styles)
    payload = build_qc_viewer_payload(state, state_rev=3)
    assert payload["img_uri"].startswith("data:image/png;base64,")
    assert payload["img_w"] == 260 and payload["img_h"] == 180
    assert len(payload["digitized"]) == 2
    assert payload["digitized"][0]["label"] == "Drug A"
    assert len(payload["digitized"][0]["points"]) == 3
    assert len(payload["reconstructed"]) == 2
    assert payload["reconstructed"][0]["dash"] != payload["reconstructed"][1]["dash"]

    # Also verify fallback Plotly QC helper preserves uirevision and supports toggling layers cleanly
    fig_all = build_qc_plotly_figure(state, show_digitized=True, show_reconstructed=True, uirevision="rev_1")
    assert fig_all.layout.dragmode == "pan"
    assert fig_all.layout.uirevision == "rev_1"
    assert len(fig_all.data) >= 5  # Image + 2 digitized + 2 reconstructed (plus halos)
    fig_raw = build_qc_plotly_figure(state, show_digitized=False, show_reconstructed=False, show_panel_box=False, uirevision="rev_1")
    assert len(fig_raw.data) == 1  # Underlying original figure image only, same layout & scale!
    assert list(fig_raw.layout.xaxis.range) == list(fig_all.layout.xaxis.range)
    assert list(fig_raw.layout.yaxis.range) == list(fig_all.layout.yaxis.range)

    # 2. AppTest: sidebar no longer has Landmarks / Guyot / PAVA; Results & Export controls compute all 3 live!
    at = AppTest.from_file("app.py", default_timeout=25)
    at.session_state["km_state"] = state
    at.session_state["km_elapsed"] = 4.0
    at.session_state["km_opts"] = {"compare_guyot": False, "run_ensemble": False, "ensemble_samples": 10, "weights_dir": "weights"}
    at.run()
    assert not at.exception, f"Startup exception: {at.exception}"

    # Verify removed from left sidebar
    assert not any("Landmark" in ti.label for ti in at.sidebar.text_input)
    assert not any("Guyot" in cb.label or "PAVA" in cb.label for cb in at.sidebar.checkbox)

    # Specify custom landmarks in Results & Export tab
    lm_inputs = [ti for ti in at.text_input if "Landmark times" in ti.label]
    assert lm_inputs, "Expected Landmark times input inside Results & Export tab"
    lm_inputs[0].set_value("6, 18").run()
    assert not at.exception, f"Landmark update exception: {at.exception}"
    updated_st = at.session_state["km_state"]
    assert list(updated_st.direct_curve_summaries[0].landmarks.keys()) == [6.0, 18.0]

    # Toggle Guyot (2012) comparison ON inside Results & Export tab
    guyot_cbs = [cb for cb in at.checkbox if "Guyot (2012)" in cb.label]
    assert guyot_cbs, "Expected Guyot (2012) checkbox inside Results & Export tab"
    guyot_cbs[0].set_value(True).run()
    assert not at.exception, f"Guyot toggle exception: {at.exception}"
    assert len(at.session_state["km_state"].arm_results_guyot) == 2

    # Toggle PAVA admissible ensemble uncertainty ON inside Results & Export tab
    pava_cbs = [cb for cb in at.checkbox if "PAVA admissible ensemble" in cb.label]
    assert pava_cbs, "Expected PAVA ensemble checkbox inside Results & Export tab"
    pava_cbs[0].set_value(True).run()
    assert not at.exception, f"PAVA toggle exception: {at.exception}"
    assert len(at.session_state["km_state"].ensemble_results) == 2
