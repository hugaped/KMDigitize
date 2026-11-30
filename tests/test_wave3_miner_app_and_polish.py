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
