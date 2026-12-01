"""Regression tests for Phase 1 & Phase 2 audit fixes (backend correctness, performance, and UI polish)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from kmdigitize.app import (
    build_calibration_viewer_payload,
    build_qc_viewer_payload,
    update_pairwise_reference_arm,
)
from kmdigitize.ml.decoding.step_decoder import decode_monotonic_step_curve
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, TickObservation
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, ParsedRiskTable, parse_risk_table_tokens
from kmdigitize.ml.stage2_ocr.spine_refiner import SpineGeometry
from kmdigitize.pipeline import DigitizationState, ExtractedArm, KMDigitizePipeline, export_outputs
from kmdigitize.reconstruction.stats import cox_ph_two_arms, logrank_test_two_arms
from kmdigitize.schema import BBox


def test_vector_pdf_dpi_scaling_panel_ticks_and_censor_px(tmp_path: Path) -> None:
    """P0 fix: Vector PDF fast path must scale calibration, panel, ticks, steps_px, and censor_px from 72 DPI to rendered 200 DPI."""
    for y_percent in (False, True):
        pdf_path = tmp_path / f"vec_km_{'pct' if y_percent else 'prop'}.pdf"
        fig, ax = plt.subplots(figsize=(6, 4))
        t1 = [0, 6, 12, 18, 24, 30, 36]
        s1 = [1.0, 0.92, 0.84, 0.78, 0.70, 0.65, 0.60]
        t2 = [0, 6, 12, 18, 24, 30, 36]
        s2 = [1.0, 0.85, 0.70, 0.58, 0.45, 0.38, 0.30]
        mult = 100.0 if y_percent else 1.0
        ax.step(t1, [v * mult for v in s1], where="post", color="#1f77b4", lw=1.8)
        ax.step(t2, [v * mult for v in s2], where="post", color="#d62728", lw=1.8)
        for tc, sc in [(10, 0.92), (20, 0.78), (28, 0.70)]:
            ax.plot([tc, tc], [(sc - 0.015) * mult, (sc + 0.015) * mult], color="#1f77b4", lw=1.0)
        ax.set_xlim(0, 36)
        ax.set_ylim(0, 100.0 if y_percent else 1.0)
        ax.set_xticks([0, 6, 12, 18, 24, 30, 36])
        ax.set_yticks([0, 20, 40, 60, 80, 100] if y_percent else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        fig.savefig(pdf_path, format="pdf")
        plt.close(fig)

        pipe = KMDigitizePipeline()
        st = pipe.digitize(pdf_path)
        assert st.source_kind == "vector_pdf"
        assert st.image.size == (1200, 800)
        assert st.layout is not None
        assert st.layout.plot_panel.x2 > 0.80 * st.image.width
        assert st.layout.plot_panel.y2 > 0.80 * st.image.height
        assert len(st.x_ticks_obs) >= 5 and max(t.px for t in st.x_ticks_obs) > 0.80 * st.image.width
        assert len(st.y_ticks_obs) >= 4 and max(t.px for t in st.y_ticks_obs) > 0.80 * st.image.height
        assert len(st.extracted_arms) == 2

        a0 = st.extracted_arms[0]
        xs = [p[0] for p in a0.steps_px]
        assert max(xs) > 0.80 * st.image.width
        assert st.calibration is not None
        t_rt, v_rt = st.calibration.px_to_data(
            np.array([p[0] for p in a0.steps_px]),
            np.array([p[1] for p in a0.steps_px]),
        )
        assert np.allclose(t_rt, a0.times, atol=0.1)
        assert np.allclose(v_rt, a0.values, atol=0.5 if y_percent else 0.01)
        assert any(len(a.censor_px) == len(a.censor_times) and len(a.censor_px) >= 3 for a in st.extracted_arms)


def test_curve_type_switch_redecodes_stage3_raw_warnings_and_censor_toggle() -> None:
    """P1 fix: switching survival -> cuminc re-decodes cached stage3_raw; warnings do not accumulate; needs_review clears."""
    H, W = 100, 120
    ys = np.arange(H, dtype=np.float64)[:, None]
    true_y = np.linspace(90.0, 20.0, W)[None, :]
    col_p = np.exp(-0.5 * ((ys - true_y) / 1.5) ** 2) + 1e-5
    col_p /= col_p.sum(axis=0, keepdims=True)
    exist_p = np.ones(W, dtype=np.float64)

    dec_surv = decode_monotonic_step_curve(col_p, exist_p, curve_type="survival")
    calib = AxisCalibration(
        x_slope=0.25, x_intercept=0.0, y_slope=-0.01, y_intercept=1.0,
        x_residual_px=0.0, y_residual_px=0.0, y_scale="proportion", x_inliers=4, y_inliers=4,
    )
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A",
        steps_px=list(dec_surv.steps_px),
        times=np.array([p[0] * 0.25 for p in dec_surv.steps_px]),
        values=np.array([1.0 - 0.01 * p[1] for p in dec_surv.steps_px]),
        censor_times=np.array([5.0, 10.0, 15.0, 20.0]),
        censor_scores=np.ones(4),
        stage3_raw={"col_y_prob": col_p.astype(np.float32), "exist_prob": exist_p.astype(np.float32), "drop_prob": np.zeros(W, np.float32)},
    )
    state = DigitizationState(
        source_path=None, source_kind="raster_ml",
        image=Image.new("RGB", (W, H), (255, 255, 255)),
        calibration=calib, curve_type="survival",
        extracted_arms=[arm0], needs_review=True,
    )
    pipe = KMDigitizePipeline()

    # Repeated recompute with missing N must NOT duplicate Stage 4 skipped-IPD warnings
    for _ in range(3):
        pipe.recompute_from_edits(state)
    skip_warns = [w for w in state.warnings if "Skipped IPD" in w]
    assert len(skip_warns) == 1
    assert state.needs_review is True

    # Switching survival -> cuminc must re-decode stage3_raw into the rising curve!
    rt = ParsedRiskTable(timepoints=[0.0, 15.0, 30.0], row_labels=["Drug A"], n_risk_matrix=[[100, 60, 20]])
    pipe.recompute_from_edits(state, curve_type="cuminc", risk_table=rt, arm_to_risk_row={0: 0}, use_censoring_ticks=False)
    assert state.curve_type == "cuminc"
    assert state.use_censoring_ticks is False
    assert state.extracted_arms[0].values[-1] > state.extracted_arms[0].values[0] + 0.5
    assert state.needs_review is False
    assert not any("Skipped IPD" in w for w in state.warnings)


def test_risk_table_aux_kind_censored_vs_events_vs_ambiguous() -> None:
    """P1 fix: parenthetical '(Censored)' counts must never be treated as cumulative events."""
    def _make_tokens(header: str) -> list[OCRToken]:
        return [
            OCRToken(text=header, box=BBox(x1=10, y1=10, x2=200, y2=25), confidence=0.99),
            OCRToken(text="Drug A", box=BBox(x1=10, y1=35, x2=65, y2=50), confidence=0.99),
            OCRToken(text="100 (0)", box=BBox(x1=100, y1=35, x2=145, y2=50), confidence=0.99),
            OCRToken(text="80 (15)", box=BBox(x1=200, y1=35, x2=245, y2=50), confidence=0.99),
            OCRToken(text="50 (40)", box=BBox(x1=300, y1=35, x2=345, y2=50), confidence=0.99),
        ]

    rt_cens = parse_risk_table_tokens(_make_tokens("No. at Risk (Censored)"), [122.5, 222.5, 322.5], [0.0, 10.0, 20.0], 90.0)
    assert rt_cens.aux_kind == "cumcensor"

    rt_ev = parse_risk_table_tokens(_make_tokens("No. at Risk (Cumulative Events)"), [122.5, 222.5, 322.5], [0.0, 10.0, 20.0], 90.0)
    assert rt_ev.aux_kind == "cumevents"

    rt_amb = parse_risk_table_tokens(_make_tokens("No. at Risk"), [122.5, 222.5, 322.5], [0.0, 10.0, 20.0], 90.0)
    assert rt_amb.aux_kind is None
    assert any("unspecified header" in w for w in rt_amb.warnings)

    # End-to-end Stage 4 check on S=0.90 curve with (40) censored in parentheses
    calib = AxisCalibration(0.1, -12.25, -0.01, 1.0, 0.0, 0.0, "proportion", 3, 3)
    arm0 = ExtractedArm(
        arm_id=0, label="Drug A",
        steps_px=[(122.5, 0.0), (222.5, 5.0), (322.5, 10.0)],
        times=np.array([0.0, 10.0, 20.0]),
        values=np.array([1.0, 0.95, 0.90]),
    )
    state = DigitizationState(
        source_path=None, source_kind="raster_ml",
        image=Image.new("RGB", (400, 150), (255, 255, 255)),
        calibration=calib, risk_table=rt_cens, extracted_arms=[arm0],
    )
    KMDigitizePipeline().recompute_from_edits(state, risk_table=rt_cens)
    res = state.arm_results_constrained[0]
    assert res.km_mae < 0.015
    assert 5 <= res.n_events <= 12


def test_ensemble_nr_median_unbiased_landmarks_pairwise_hr_and_exports(tmp_path: Path) -> None:
    """P1 fix: NR median draws stay +inf (no finite conditioning bias), landmarks & ensemble HRs export cleanly."""
    calib = AxisCalibration(0.1, 0.0, -0.01, 1.0, 0.0, 0.0, "proportion", 3, 3)
    t = np.linspace(0.0, 36.0, 37)
    s0 = np.linspace(1.0, 0.5015, 37)  # Point median NR; >50% of jittered draws stay NR
    s1 = np.linspace(1.0, 0.30, 37)    # Clearly reaches median
    arm0 = ExtractedArm(0, "Drug A", [(0.0, 0.0), (360.0, 49.85)], t, s0)
    arm1 = ExtractedArm(1, "Control", [(0.0, 0.0), (360.0, 70.0)], t, s1)
    rt = ParsedRiskTable([0.0, 12.0, 24.0, 36.0], ["Drug A", "Control"], [[200, 160, 120, 80], [200, 140, 90, 50]])
    state = DigitizationState(
        source_path=Path("ens_test.png"), source_kind="raster_ml",
        image=Image.new("RGB", (400, 150), (255, 255, 255)),
        calibration=calib, risk_table=rt, extracted_arms=[arm0, arm1],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(state, risk_table=rt, run_ensemble=True, ensemble_samples=30, landmark_times=None)

    ens0 = state.ensemble_results[0]
    assert ens0.median_p50 is None and ens0.median_p95 is None
    assert sorted(ens0.landmark_intervals.keys()) == sorted(state.arm_summaries[0].landmarks.keys())
    assert len(state.ensemble_pairwise_hrs) == 1
    assert np.isfinite(state.ensemble_pairwise_hrs[0].hr_p50)

    # Fast recompute_summaries_only updates landmarks & ensemble HRs without regenerating IPD
    ipd_id_before = id(state.ipd_constrained)
    pipe.recompute_summaries_only(state, landmark_times=[12.0, 24.0], ref_arm_id=1)
    assert id(state.ipd_constrained) == ipd_id_before
    assert sorted(state.arm_summaries[0].landmarks.keys()) == [12.0, 24.0]
    assert sorted(state.ensemble_results[0].landmark_intervals.keys()) == [12.0, 24.0]
    assert state.ensemble_pairwise_hrs[0].ref_arm_label == "Control"

    # Exports contain landmarks + ensemble pairwise HRs
    export_outputs(state, tmp_path)
    df_arms = pd.read_csv(tmp_path / "summary_arms.csv")
    assert "landmark_S_12" in df_arms.columns and "landmark_S_24_ci_upper" in df_arms.columns
    df_pw = pd.read_csv(tmp_path / "summary_pairwise.csv")
    assert "ens_hr_p50" in df_pw.columns
    js = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert "landmarks" in js["arm_summaries"][0]
    assert "ens_landmark_intervals" in js["arm_summaries"][0]
    assert len(js["ensemble_pairwise_hrs"]) == 1


def test_vectorized_stats_and_step_decoder_exactness_and_speed() -> None:
    """Verify O(N log N) log-rank & Cox PH match exact reference on tied data and run fast at N=10,000."""
    rng = np.random.default_rng(123)
    # Small dataset with heavy ties to stress Efron & Breslow handling
    t_r = np.round(rng.exponential(10.0, size=120), 1)
    e_r = (rng.random(120) < 0.7).astype(np.int32)
    t_c = np.round(rng.exponential(14.0, size=120), 1)
    e_c = (rng.random(120) < 0.7).astype(np.int32)

    # Reference O(E*N) log-rank
    ev_ts = np.unique(np.concatenate([t_r[e_r == 1], t_c[e_c == 1]]))
    o_e, v1 = 0.0, 0.0
    for tv in ev_ts:
        n1, n2 = float(np.sum(t_r >= tv)), float(np.sum(t_c >= tv))
        n = n1 + n2
        if n <= 1.0:
            continue
        d1 = float(np.sum((t_r == tv) & (e_r == 1)))
        d2 = float(np.sum((t_c == tv) & (e_c == 1)))
        d = d1 + d2
        o_e += d1 - d * (n1 / n)
        v1 += (n1 * n2 * d * (n - d)) / (n * n * (n - 1.0))
    ref_chi2 = (o_e ** 2) / v1
    got_chi2, _ = logrank_test_two_arms(t_r, e_r, t_c, e_c)
    assert abs(got_chi2 - ref_chi2) < 1e-10

    # Check both Efron and Breslow Cox PH produce sensible, finite, consistent HRs < 1
    hr_ef, lo_ef, hi_ef, _ = cox_ph_two_arms(t_r, e_r, t_c, e_c, ties="efron")
    hr_br, lo_br, hi_br, _ = cox_ph_two_arms(t_r, e_r, t_c, e_c, ties="breslow")
    assert 0.4 < hr_ef < 1.0 and lo_ef < hr_ef < hi_ef
    assert abs(hr_ef - hr_br) < 0.05

    # Speed check at N=10,000 (must run in < 0.25s instead of multiple seconds!)
    t_big_r = rng.exponential(20.0, size=5000)
    e_big_r = (rng.random(5000) < 0.6).astype(np.int32)
    t_big_c = rng.exponential(25.0, size=5000)
    e_big_c = (rng.random(5000) < 0.6).astype(np.int32)
    t0 = time.perf_counter()
    logrank_test_two_arms(t_big_r, e_big_r, t_big_c, e_big_c)
    cox_ph_two_arms(t_big_r, e_big_r, t_big_c, e_big_c)
    assert (time.perf_counter() - t0) < 0.25

    # Vectorized step decoder sanity for both survival & cuminc
    H, W = 60, 80
    ys = np.arange(H, dtype=np.float64)[:, None]
    for ct, y_start, y_end in (("survival", 10.0, 48.0), ("cuminc", 50.0, 12.0)):
        ty = np.linspace(y_start, y_end, W)[None, :]
        cp = np.exp(-0.5 * ((ys - ty) / 1.5) ** 2) + 1e-5
        cp /= cp.sum(axis=0, keepdims=True)
        dec = decode_monotonic_step_curve(cp, np.ones(W), curve_type=ct)  # type: ignore[arg-type]
        act = dec.y_per_col[dec.active_cols]
        if ct == "survival":
            assert np.all(np.diff(act) >= -1e-6) and act[-1] > act[0] + 25.0
        else:
            assert np.all(np.diff(act) <= 1e-6) and act[-1] < act[0] - 25.0


def test_phase2_ui_payloads_cuminc_display_and_apptest() -> None:
    """Phase 2 UI checks: compact PNG+SVG calibration/QC payloads, cuminc F(t) display, and Click-to-Add-Tick bar."""
    from streamlit.testing.v1 import AppTest

    img = Image.new("RGB", (320, 220), (255, 255, 255))
    calib = AxisCalibration(0.15, -3.0, -0.005, 1.1, 0.1, 0.1, "proportion", 2, 2)
    arm0 = ExtractedArm(0, "Vaccine", [(20.0, 220.0), (140.0, 210.0), (260.0, 196.0)], np.array([0.0, 18.0, 36.0]), np.array([0.0, 0.05, 0.12]))
    arm1 = ExtractedArm(1, "Placebo", [(20.0, 220.0), (140.0, 196.0), (260.0, 170.0)], np.array([0.0, 18.0, 36.0]), np.array([0.0, 0.12, 0.25]))
    rt = ParsedRiskTable([0.0, 18.0, 36.0], ["Vaccine", "Placebo"], [[200, 185, 160], [200, 170, 130]])
    state = DigitizationState(
        source_path=Path("cuminc_trial.png"), source_kind="raster_ml",
        image=img, calibration=calib, curve_type="cuminc",
        spine=SpineGeometry(x_spine_y=218.0, y_spine_x=22.0, x_spine_conf=0.95, y_spine_conf=0.95),
        x_ticks_obs=[TickObservation(20.0, "0", 0.0), TickObservation(260.0, "36", 36.0)],
        y_ticks_obs=[TickObservation(220.0, "0", 0.0), TickObservation(20.0, "1.0", 1.0)],
        risk_table=rt, extracted_arms=[arm0, arm1],
    )
    pipe = KMDigitizePipeline()
    pipe.recompute_from_edits(state, risk_table=rt, run_ensemble=True, ensemble_samples=10)

    # Compact payloads include calib metadata, MAE, and reuse img_uri
    qc_p = build_qc_viewer_payload(state, state_rev=1)
    assert qc_p["calib"]["curve_type"] == "cuminc"
    assert "mae" in qc_p["reconstructed"][0]
    cal_p = build_calibration_viewer_payload(state, state_rev=1, cached_img_uri=qc_p["img_uri"])
    assert cal_p["img_uri"] == qc_p["img_uri"]
    assert len(cal_p["x_ticks"]) == 2 and len(cal_p["y_ticks"]) == 2
    assert len(json.dumps(cal_p)) < 200_000  # Orders of magnitude smaller than 21 MB Plotly go.Image!

    # Reference arm switch also updates ensemble_pairwise_hrs
    update_pairwise_reference_arm(state, ref_arm_id=1)
    assert len(state.ensemble_pairwise_hrs) == 1
    assert state.ensemble_pairwise_hrs[0].ref_arm_label == "Placebo"

    # Headless AppTest renders cuminc mode, ensemble HR table, and Click-to-Add-Tick bar cleanly
    at = AppTest.from_file("app.py", default_timeout=25)
    at.session_state["km_state"] = state
    at.session_state["km_elapsed"] = 3.2
    at.session_state["km_opts"] = {"compare_guyot": False, "run_ensemble": True, "ensemble_samples": 10, "weights_dir": "weights"}
    at.session_state["km_cal_picked_tick"] = {"axis": "x", "px": 140.0}
    at.run()
    assert not at.exception, f"CumInc + Ensemble + Cal-Pick AppTest exception: {at.exception}"
    assert len(at.tabs) == 5
    assert any("Cumulative Incidence mode" in info.value for info in at.info)
    assert any("Add Tick & Recalibrate" in b.label for b in at.button)
