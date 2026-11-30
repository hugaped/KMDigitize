"""Comprehensive Wave 2 regression tests covering C3, C5, C6, H2-decoder, H3, H4, H5, H7, H8, and risk_table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from kmdigitize.data_gen.py_generator.render_km import generate_python_sample
from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.ml.decoding.step_decoder import (
    DecodedArmCurve,
    decode_monotonic_step_curve,
    extract_and_snap_censoring_peaks,
    refine_plateaus_fullres,
)
from kmdigitize.ml.onnx_runners import Stage1LayoutResult
from kmdigitize.ml.stage2_ocr.calibration import TickObservation, calibrate_axes
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, parse_risk_table_tokens
from kmdigitize.ml.stage2_ocr.spine_refiner import detect_axis_spines, refine_tick_positions
from kmdigitize.ml.stage3_curves.dataset import build_column_targets_from_steps, render_censor_targets
from kmdigitize.pipeline import (
    KMDigitizePipeline,
    export_outputs,
    extract_n_from_label,
)
from kmdigitize.reconstruction.constrained_ipd import (
    reconstruct_ipd_constrained,
    reconstruct_ipd_ensemble,
)
from kmdigitize.reconstruction.guyot import reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import compute_arm_summary
from kmdigitize.schema import BBox
from kmdigitize.vector_pdf.extractor import TextSpan, VectorSegment, extract_km_from_primitives


def test_c3_refine_plateaus_fullres_scales_y_coordinates() -> None:
    """C3: refine_plateaus_fullres must scale y by orig_h / dec_h when orig_h != dec_h."""
    orig_h, orig_w = 650, 900
    dec_h, dec_w = 512, 1024
    panel = np.full((orig_h, orig_w, 3), 255, dtype=np.uint8)
    # Draw crisp horizontal blue curve at exact y = 130.0 across x in [50, 800]
    panel[129:132, 50:800] = (20, 70, 200)

    # In 1024x512 decoder coordinates, y=130 maps to 130 * 512 / 650 = 102.4
    y_dec = 130.0 * (dec_h / orig_h)
    x0_dec = 50.0 * (dec_w / orig_w)
    x1_dec = 800.0 * (dec_w / orig_w)
    y_per_col = np.full(dec_w, y_dec, dtype=np.float64)
    active = np.zeros(dec_w, dtype=bool)
    active[int(x0_dec) : int(x1_dec) + 1] = True

    dec = DecodedArmCurve(
        steps_px=[(x0_dec, y_dec), (x1_dec, y_dec)],
        y_per_col=y_per_col,
        active_cols=active,
        censor_px=[],
        dec_h=dec_h,
    )
    refined = refine_plateaus_fullres(dec, panel, arm_rgb_hint=(20, 70, 200), curve_type="survival")
    assert len(refined) == 2
    assert abs(refined[0][1] - 130.0) < 0.6, f"Expected y~130.0, got {refined[0][1]:.2f}"


def test_h2_decoder_dominant_span_and_censor_density_multiplicity() -> None:
    """Verify dominant contiguous active span discards stray FPs and censor_dens recovers cluster multiplicity."""
    H, W = 128, 256
    y_grid = np.arange(H, dtype=np.float64)[:, None]
    col_y_prob = np.exp(-0.5 * ((y_grid - 40.0) / 1.5) ** 2) * np.ones((1, W))
    col_y_prob /= col_y_prob.sum(axis=0, keepdims=True)

    exist_prob = np.zeros(W, dtype=np.float64)
    exist_prob[10:180] = 0.95
    exist_prob[250:252] = 0.90  # Isolated stray false-positive near right edge!

    dec = decode_monotonic_step_curve(col_y_prob, exist_prob, curve_type="survival")
    assert dec.dec_h == H
    assert dec.active_cols[10] and dec.active_cols[179]
    assert not dec.active_cols[250], "Stray right-edge false positive should not stretch active span"

    # Two censoring peaks: x=60 (multiplicity 3) and x=120 (multiplicity 1)
    hm, dens = render_censor_targets([(60.0, 40.0, 3), (120.0, 40.0, 1)], out_w=W, out_h=H, sigma=2.0)
    snapped = extract_and_snap_censoring_peaks(hm, dec, peak_thresh=0.35, censor_dens=dens)
    assert len(snapped) == 2
    assert dec.censor_counts == [3, 1], f"Expected cluster counts [3, 1], got {dec.censor_counts}"


def test_h3_calibrate_axes_inlier_y_scale_and_broken_y_axis() -> None:
    """H3: Rejected OCR outlier '10' must not flip y_scale to 'percent'; broken y-axis must be flagged."""
    x_obs = [
        TickObservation(px=100.0, raw_text="0"),
        TickObservation(px=300.0, raw_text="12"),
        TickObservation(px=500.0, raw_text="24"),
    ]
    # Clean [0..1] proportion axis where top tick '1.0' was OCR-corrupted to '10'
    y_obs = [
        TickObservation(px=500.0, raw_text="0.0"),
        TickObservation(px=400.0, raw_text="0.25"),
        TickObservation(px=300.0, raw_text="0.50"),
        TickObservation(px=200.0, raw_text="0.75"),
        TickObservation(px=100.0, raw_text="10"),  # Outlier!
    ]
    cal = calibrate_axes(x_obs, y_obs)
    assert cal.y_inliers == 4
    assert cal.y_scale == "proportion", f"Rejected outlier flipped y_scale to {cal.y_scale}"

    # Broken y-axis: 0 // 50, 60, 70, 80, 90, 100
    y_broken = [
        TickObservation(px=460.0, raw_text="0"),    # Compressed below break!
        TickObservation(px=350.0, raw_text="50"),
        TickObservation(px=300.0, raw_text="60"),
        TickObservation(px=250.0, raw_text="70"),
        TickObservation(px=200.0, raw_text="80"),
        TickObservation(px=150.0, raw_text="90"),
        TickObservation(px=100.0, raw_text="100"),
    ]
    cal_b = calibrate_axes(x_obs, y_broken)
    assert cal_b.y_inliers == 6
    assert cal_b.y_scale == "percent"
    assert any("Broken y-axis" in w for w in cal_b.warnings)


def test_h4_ensemble_pava_is_unbiased_around_point_rmst() -> None:
    """H4: PAVA isotonic jitter must keep point RMST centered inside [p05, p95] (no downward drift)."""
    rng = np.random.default_rng(77)
    n = 120
    ev_t = rng.weibull(1.4, size=n) * 32.0
    cen_t = rng.uniform(10.0, 48.0, size=n)
    obs_t = np.minimum(ev_t, cen_t)
    status = (ev_t <= cen_t).astype(np.int32)
    km = fit_kaplan_meier(obs_t, status)
    rt = [0.0, 12.0, 24.0, 36.0]
    nr = [int(np.sum(obs_t >= r)) for r in rt]

    ens = reconstruct_ipd_ensemble(
        times=km["times"],
        survival=km["survival"],
        risk_times=rt,
        n_risk=nr,
        n_samples=25,
        surv_jitter_sd=0.004,
        rmst_tau=36.0,
        seed=123,
    )
    pt_rmst = compute_arm_summary(ens.point_estimate.ipd, rmst_tau=36.0).rmst
    assert ens.rmst_p05 - 0.05 <= pt_rmst <= ens.rmst_p95 + 0.05, (
        f"Point RMST {pt_rmst:.3f} fell outside ensemble [{ens.rmst_p05:.3f}, {ens.rmst_p95:.3f}]"
    )
    assert abs(pt_rmst - ens.rmst_p50) < 0.015 * pt_rmst


def test_h5_spine_refiner_on_real_generated_plots() -> None:
    """H5: Panel-bounded spine & tick refiner must substantially reduce ±3px jitter on real generated plots."""
    rng_j = np.random.default_rng(42)
    x_before, x_after, y_before, y_after = [], [], [], []
    for i in range(8):
        img, meta, _, _, _ = generate_python_sample(
            f"sr_{i:02d}", rng=np.random.default_rng(500 + i), out_dir=None, hard_case=False, try_pdf_roundtrip=False
        )
        if abs(meta.degradation.rotation_deg) > 0.1:
            continue
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        spine = detect_axis_spines(arr, meta.layout.plot_panel)
        if meta.x_ticks:
            true_x = [t.tick_px_x for t in meta.x_ticks]
            jit_x = [tx + float(rng_j.uniform(-3.0, 3.0)) for tx in true_x]
            ref_x = refine_tick_positions(arr, spine, jit_x, axis="x", panel_box=meta.layout.plot_panel)
            x_before.extend(abs(j - t) for j, t in zip(jit_x, true_x))
            x_after.extend(abs(r.refined_px - t) for r, t in zip(ref_x, true_x))
        if meta.y_ticks:
            true_y = [t.tick_px_y for t in meta.y_ticks]
            jit_y = [ty + float(rng_j.uniform(-3.0, 3.0)) for ty in true_y]
            ref_y = refine_tick_positions(arr, spine, jit_y, axis="y", panel_box=meta.layout.plot_panel)
            y_before.extend(abs(j - t) for j, t in zip(jit_y, true_y))
            y_after.extend(abs(r.refined_px - t) for r, t in zip(ref_y, true_y))

    assert x_after and y_after
    assert float(np.mean(x_after)) < 0.6 * float(np.mean(x_before))
    assert float(np.mean(y_after)) < 0.6 * float(np.mean(y_before))


def test_h7_vector_pdf_cuminc_contract_and_upward_ticks() -> None:
    """H7: Vector PDF rising curve must emit curve_type='cuminc' (not 'cumulative_incidence') and detect upward ticks."""
    black = (0.0, 0.0, 0.0)
    blue = (0.1, 0.3, 0.8)
    segs = [
        VectorSegment(100, 300, 400, 300, black, 1.0, "solid"),  # x spine
        VectorSegment(100, 100, 100, 300, black, 1.0, "solid"),  # y spine
        # Rising cumulative incidence: y=300 (0.0) -> y=260 (0.2) -> y=200 (0.5)
        VectorSegment(100, 300, 200, 300, blue, 1.8, "solid"),
        VectorSegment(200, 300, 200, 260, blue, 1.8, "solid"),
        VectorSegment(200, 260, 300, 260, blue, 1.8, "solid"),
        VectorSegment(300, 260, 300, 200, blue, 1.8, "solid"),
        VectorSegment(300, 200, 400, 200, blue, 1.8, "solid"),
        # Upward censoring tick sitting ON top of y=260 plateau (260 -> 254)
        VectorSegment(250, 260, 250, 254, blue, 1.8, "solid"),
        # Thinner outlined CI boundary (same colour, thinner stroke 0.8pt) that must NOT corrupt primary curve
        VectorSegment(100, 285, 400, 285, blue, 0.8, "solid"),
    ]
    spans = [
        TextSpan("0", 96, 308, 104, 318),
        TextSpan("12", 244, 308, 256, 318),
        TextSpan("24", 394, 308, 406, 318),
        TextSpan("0.0", 72, 295, 92, 305),
        TextSpan("0.5", 72, 195, 92, 205),
        TextSpan("1.0", 72, 95, 92, 105),
    ]
    ext = extract_km_from_primitives(segs, spans, 500.0, 400.0)
    assert ext.is_vector_km
    assert ext.curve_type == "cuminc"
    assert len(ext.arms) == 1
    assert len(ext.arms[0].censoring_times) == 1
    assert abs(ext.arms[0].censoring_times[0] - 12.0) < 0.2
    # Must NOT have jumped to the thinner CI line (y=285 -> 0.075)
    assert float(np.max(ext.arms[0].survivals)) > 0.45


def test_h8_nonzero_start_time_landmark_axis() -> None:
    """H8: Landmark / age-axis curve starting at t=20 must NOT fabricate [0, 20] plateau or inflate RMST."""
    times = np.array([20.0, 30.0, 40.0, 50.0, 60.0])
    surv = np.array([1.0, 0.80, 0.60, 0.40, 0.25])
    rt = [20.0, 40.0, 60.0]
    nr = [100, 60, 25]

    c_res = reconstruct_ipd_constrained(times, surv, risk_times=rt, n_risk=nr, start_time=20.0)
    g_res = reconstruct_ipd_guyot(times, surv, risk_times=rt, n_risk=nr, start_time=20.0)
    assert float(c_res.ipd["time"].min()) >= 20.0
    assert float(g_res.ipd["time"].min()) >= 20.0

    st = compute_arm_summary(c_res.ipd, rmst_tau=60.0, start_time=20.0)
    # Integral of S(t) over [20, 60] (width 40) must be strictly < 40 (NOT inflated by +20!)
    assert 15.0 < st.rmst < 35.0, f"RMST over [20, 60] looks inflated: {st.rmst:.2f}"


def test_risk_table_stacked_events_wrapped_labels_and_split_parens() -> None:
    """Medium risk_table fixes: stop before 'No. of Events', merge wrapped labels, attach OCR-split '(14)'."""
    tick_xs = [200.0, 350.0, 500.0]
    tick_vals = [0.0, 12.0, 24.0]
    tokens = [
        OCRToken("Number at risk", BBox(x1=50, y1=10, x2=160, y2=24)),
        # Wrapped 2-line arm label for Row 1 + OCR-split '(14)' next to '120'
        OCRToken("Pembrolizumab", BBox(x1=40, y1=40, x2=145, y2=54)),
        OCRToken("120", BBox(x1=188, y1=40, x2=212, y2=54)),
        OCRToken("(0)", BBox(x1=215, y1=40, x2=232, y2=54)),
        OCRToken("95", BBox(x1=340, y1=40, x2=360, y2=54)),
        OCRToken("(14)", BBox(x1=363, y1=40, x2=385, y2=54)),
        OCRToken("60", BBox(x1=490, y1=40, x2=510, y2=54)),
        OCRToken("+ Chemo", BBox(x1=40, y1=56, x2=110, y2=70)),
        # Stacked "No. of Events" sub-table that MUST NOT become fake arm rows!
        OCRToken("No. of Events", BBox(x1=40, y1=95, x2=150, y2=109)),
        OCRToken("Arm 1", BBox(x1=40, y1=120, x2=90, y2=134)),
        OCRToken("0", BBox(x1=194, y1=120, x2=206, y2=134)),
        OCRToken("14", BBox(x1=342, y1=120, x2=358, y2=134)),
        OCRToken("38", BBox(x1=492, y1=120, x2=508, y2=134)),
    ]
    parsed = parse_risk_table_tokens(tokens, tick_xs, tick_vals, panel_left_x=185.0)
    assert len(parsed.n_risk_matrix) == 1, f"Stacked events table leaked rows: {parsed.n_risk_matrix}"
    assert parsed.row_labels == ["Pembrolizumab + Chemo"]
    assert parsed.aux_matrix == [[0, 14, None]]
    assert any("stacked sub-table" in w for w in parsed.warnings)
    assert extract_n_from_label("Drug A (n = 1,240)") == 1240


def test_c6_end_to_end_offline_pipeline_and_edits(tmp_path: Path) -> None:
    """C6: Exercise full KMDigitizePipeline (Stages 1->2->3->4, missing-N skip, edits, Pass-1, and exports)."""
    # Generate a clean unrotated 2-arm KM figure with risk table
    img = meta = arm_masks = None
    for seed in range(2000, 2030):
        c_img, c_meta, c_am, _, _ = generate_python_sample(
            f"e2e_{seed}", rng=np.random.default_rng(seed), out_dir=None, hard_case=False, try_pdf_roundtrip=False
        )
        if abs(c_meta.degradation.rotation_deg) < 0.05 and len(c_meta.arms) == 2 and c_meta.risk_table.present:
            img, meta, arm_masks = c_img, c_meta, c_am
            break
    assert img is not None and meta is not None and arm_masks is not None

    img_path = tmp_path / "trial_km.png"
    img.save(img_path)

    # Lightweight oracle-backed stubs for ONNX & OCR backends to verify full orchestrator wiring locally
    class _StubStage1:
        def __init__(self, include_swatches: bool = True, include_risk: bool = True) -> None:
            self.include_swatches = include_swatches
            self.include_risk = include_risk

        def detect(self, _im: Image.Image) -> Stage1LayoutResult:
            return Stage1LayoutResult(
                plot_panel=meta.layout.plot_panel,
                x_axis_region=meta.layout.x_axis_region,
                y_axis_region=meta.layout.y_axis_region,
                legend_box=meta.layout.legend_box,
                legend_swatches=[a.legend_swatch_box for a in meta.arms if a.legend_swatch_box is not None]
                if self.include_swatches
                else [],
                risk_table_box=meta.layout.risk_table_box if self.include_risk else None,
                x_tick_spines=[(t.tick_px_x, t.tick_px_y) for t in meta.x_ticks],
                y_tick_spines=[(t.tick_px_x, t.tick_px_y) for t in meta.y_ticks],
            )

    class _StubOCR:
        def read_crop(self, _im: Image.Image, crop_box: Optional[BBox] = None) -> list[OCRToken]:
            toks: list[OCRToken] = []
            for t in meta.x_ticks + meta.y_ticks:
                if t.label_box is not None:
                    toks.append(OCRToken(t.label, t.label_box))
            for a in meta.arms:
                if a.legend_text_box is not None:
                    toks.append(OCRToken(a.label, a.legend_text_box))
            for row in meta.risk_table.rows:
                if row.label_box is not None:
                    toks.append(OCRToken(row.label, row.label_box))
                for txt, cb in zip(row.cell_texts, row.cell_boxes):
                    if cb is not None:
                        toks.append(OCRToken(txt, cb))
            if crop_box is None:
                return toks
            return [
                tk for tk in toks
                if crop_box.x1 - 15 <= tk.cx <= crop_box.x2 + 15 and crop_box.y1 - 15 <= tk.cy <= crop_box.y2 + 15
            ]

    class _StubStage3:
        img_width = 256
        img_height = 128

        def __init__(self) -> None:
            self.call_idx = 0

        def run(
            self,
            panel_rgb: np.ndarray,
            swatch_rgb: Optional[np.ndarray] = None,
            seed_xy: Optional[tuple[float, float]] = None,
        ) -> dict[str, np.ndarray]:
            H, W = self.img_height, self.img_width
            p = meta.layout.plot_panel
            x0 = max(0, int(np.floor(p.x1 - 6.0)))
            y0 = max(0, int(np.floor(p.y1 - 6.0)))
            orig_h, orig_w = panel_rgb.shape[:2]
            sx = float(W) / float(orig_w)
            sy = float(H) / float(orig_h)

            # Pass-1 discovery call: emit all_curves_prob + distinct 8-D orthogonal embeddings per arm
            if swatch_rgb is None and seed_xy is None:
                all_c = np.zeros((H, W), dtype=np.float32)
                emb = np.zeros((8, H, W), dtype=np.float32)
                for k, arm in enumerate(meta.arms):
                    steps_p = [((px - x0) * sx, (py - y0) * sy) for px, py in arm.steps_px]
                    yc, ex, _ = build_column_targets_from_steps(steps_p, W, H)
                    for c in range(W):
                        if ex[c] > 0.5:
                            iy = int(np.clip(round(yc[c]), 0, H - 1))
                            all_c[max(0, iy - 1) : min(H, iy + 2), c] = 0.95
                            emb[k, max(0, iy - 1) : min(H, iy + 2), c] = 1.0
                return {
                    "col_y_prob": np.full((H, W), 1.0 / H, dtype=np.float32),
                    "y_hat_col": np.zeros(W, dtype=np.float32),
                    "exist_prob": np.zeros(W, dtype=np.float32),
                    "drop_prob": np.zeros(W, dtype=np.float32),
                    "censor_hm_prob": np.zeros((H, W), dtype=np.float32),
                    "censor_dens": np.zeros((H, W), dtype=np.float32),
                    "all_curves_prob": all_c,
                    "nuisance_prob": np.zeros((H, W), dtype=np.float32),
                    "inst_embed": emb,
                }

            # Pass-2: pick arm matching seed_xy (or call index for swatch calls)
            if seed_xy is not None:
                best_k, best_d = 0, float("inf")
                for k, arm in enumerate(meta.arms):
                    steps_p = [((px - x0) * sx, (py - y0) * sy) for px, py in arm.steps_px]
                    yc, ex, _ = build_column_targets_from_steps(steps_p, W, H)
                    sc = int(np.clip(round(seed_xy[0]), 0, W - 1))
                    if ex[sc] > 0.5:
                        d = abs(yc[sc] - seed_xy[1])
                        if d < best_d:
                            best_d, best_k = d, k
                arm = meta.arms[best_k]
            else:
                arm = meta.arms[self.call_idx % len(meta.arms)]
                self.call_idx += 1

            steps_p = [((px - x0) * sx, (py - y0) * sy) for px, py in arm.steps_px]
            yc, ex, dc = build_column_targets_from_steps(steps_p, W, H)
            y_grid = np.arange(H, dtype=np.float32)[:, None]
            col_p = np.exp(-0.5 * ((y_grid - yc[None, :]) / 1.4) ** 2).astype(np.float32)
            col_p /= np.maximum(col_p.sum(axis=0, keepdims=True), 1e-8)
            cens_p = [((cp.px_x - x0) * sx, (cp.px_y - y0) * sy, cp.n_censor) for cp in arm.censoring]
            chm, cdens = render_censor_targets(cens_p, W, H, sigma=1.8)
            return {
                "col_y_prob": col_p,
                "y_hat_col": yc,
                "exist_prob": ex,
                "drop_prob": dc,
                "censor_hm_prob": chm,
                "censor_dens": cdens,
                "all_curves_prob": np.zeros((H, W), dtype=np.float32),
                "nuisance_prob": np.zeros((H, W), dtype=np.float32),
                "inst_embed": np.zeros((8, H, W), dtype=np.float32),
            }

    # 1. Full swatch-guided pipeline + Guyot comparison + export bundle
    pipe = KMDigitizePipeline(
        stage1_detector=_StubStage1(include_swatches=True, include_risk=True),
        stage3_extractor=_StubStage3(),
        ocr=_StubOCR(),  # type: ignore[arg-type]
    )
    state = pipe.digitize(img_path, compare_guyot=True, run_ensemble=True, ensemble_samples=5)
    assert state.source_kind == "raster_ml"
    assert len(state.extracted_arms) == 2
    assert state.ipd_constrained is not None and len(state.ipd_constrained) > 20
    assert state.ipd_guyot is not None
    assert len(state.arm_summaries) == 2
    assert len(state.pairwise_comparisons) == 1

    out_dir = tmp_path / "exported"
    written = export_outputs(state, out_dir)
    for key in ("curves_csv", "ipd_csv", "ipd_guyot_csv", "summary_arms_csv", "summary_pairwise_csv", "summary_json", "qc_overlay_png"):
        assert key in written and written[key].exists()
    summary_data = json.loads(written["summary_json"].read_text(encoding="utf-8"))
    assert len(summary_data["arm_summaries"]) == 2

    # 2. Missing risk table & no N -> skips IPD cleanly, computes direct summaries, then recompute_from_edits adds IPD!
    pipe_no_rt = KMDigitizePipeline(
        stage1_detector=_StubStage1(include_swatches=False, include_risk=False),
        stage3_extractor=_StubStage3(),
        ocr=_StubOCR(),  # type: ignore[arg-type]
    )
    state_no_rt = pipe_no_rt.digitize(img_path)
    assert len(state_no_rt.extracted_arms) == 2  # Discovered via Pass-1 swatch-free seeding!
    assert state_no_rt.ipd_constrained is None   # Never fabricated fake N=100!
    assert len(state_no_rt.direct_curve_summaries) == 2
    assert any("Skipped IPD reconstruction" in w for w in state_no_rt.warnings)

    # Supplying N via fast recompute_from_edits immediately unlocks Stage 4 IPD!
    pipe_no_rt.recompute_from_edits(state_no_rt, n_init_overrides={0: 100, 1: 100})
    assert state_no_rt.ipd_constrained is not None
    assert len(state_no_rt.ipd_constrained) == 200


def test_pass1_deduplication_and_legend_color_matching() -> None:
    """Verify duplicate Pass-1 traces are merged cleanly and distinct curve colours inherit legend labels + (n=...)."""
    from kmdigitize.pipeline import ExtractedArm, _deduplicate_extracted_arms, _match_traced_arms_to_legend

    W = 100
    act = np.zeros(W, dtype=bool)
    act[10:90] = True
    y_arm0 = np.full(W, 30.0)
    y_arm0_dup = np.full(W, 31.5)  # Within 4 px -> duplicate of arm 0!
    y_arm1 = np.full(W, 70.0)

    arms = [
        ExtractedArm(
            arm_id=0, label="Arm 1", steps_px=[(10.0, 30.0), (89.0, 30.0)],
            times=np.array([0.0, 24.0]), values=np.array([0.9, 0.7]),
            color_rgb=(20, 70, 210), prompt_source="pass1_seed", uncertainty_fraction=0.05,
            decoded=DecodedArmCurve([(10.0, 30.0)], y_arm0, act, [], dec_h=100),
        ),
        ExtractedArm(
            arm_id=1, label="Arm 2", steps_px=[(10.0, 31.5), (89.0, 31.5)],
            times=np.array([0.0, 24.0]), values=np.array([0.88, 0.68]),
            color_rgb=(20, 70, 210), prompt_source="pass1_seed", uncertainty_fraction=0.22,
            decoded=DecodedArmCurve([(10.0, 31.5)], y_arm0_dup, act, [], dec_h=100),
        ),
        ExtractedArm(
            arm_id=2, label="Arm 3", steps_px=[(10.0, 70.0), (89.0, 70.0)],
            times=np.array([0.0, 24.0]), values=np.array([0.6, 0.3]),
            color_rgb=(210, 40, 40), prompt_source="pass1_seed", uncertainty_fraction=0.04,
            decoded=DecodedArmCurve([(10.0, 70.0)], y_arm1, act, [], dec_h=100),
        ),
    ]
    deduped, n_dropped = _deduplicate_extracted_arms(arms)
    assert n_dropped == 1
    assert len(deduped) == 2

    # Build a tiny legend image with a blue swatch and red swatch
    canvas = np.full((80, 260, 3), 255, dtype=np.uint8)
    canvas[15:25, 10:40] = (20, 70, 210)  # Blue swatch -> Treatment (n=150)
    canvas[45:55, 10:40] = (210, 40, 40)  # Red swatch  -> Control (n=145)
    im = Image.fromarray(canvas, mode="RGB")
    swatches = [BBox(x1=10, y1=15, x2=40, y2=25), BBox(x1=10, y1=45, x2=40, y2=55)]
    leg_toks = [
        OCRToken("Treatment (n=150)", BBox(x1=50, y1=13, x2=200, y2=27)),
        OCRToken("Control (n=145)", BBox(x1=50, y1=43, x2=180, y2=57)),
    ]
    _match_traced_arms_to_legend(deduped, im, swatches, leg_toks)
    lbls = {a.label: a.n_init_hint for a in deduped}
    assert lbls == {"Treatment (n=150)": 150, "Control (n=145)": 145}


def test_ocr_tick_punctuation_local_uncertainty_and_partial_dup() -> None:
    """Verify tick punctuation stripping, 512-bin local uncertainty, and partial-jump arm deduplication."""
    from kmdigitize.ml.stage2_ocr.calibration import parse_tick_number
    from kmdigitize.pipeline import ExtractedArm, _deduplicate_extracted_arms

    # 1. Tick-stroke OCR punctuation artifacts ('100 :', '50 -', '0.5 |') parse cleanly
    assert parse_tick_number("100 :") == (100.0, False)
    assert parse_tick_number("50 -") == (50.0, False)
    assert parse_tick_number("75% :") == (75.0, True)

    # 2. Sharp 512-bin softmax peak with tiny 0.1% uniform tail floor must NOT be flagged uncertain
    H, W = 512, 40
    y_grid = np.arange(H, dtype=np.float64)[:, None]
    col_p = np.repeat(np.exp(-0.5 * ((y_grid - 120.0) / 1.2) ** 2) + 1e-4, W, axis=1)
    col_p /= col_p.sum(axis=0, keepdims=True)
    # Make columns 20..24 genuinely bimodal (two equal peaks 50px apart)
    bimodal = np.exp(-0.5 * ((y_grid - 120.0) / 1.2) ** 2) + np.exp(-0.5 * ((y_grid - 170.0) / 1.2) ** 2)
    col_p[:, 20:25] = bimodal / bimodal.sum(axis=0, keepdims=True)
    dec = decode_monotonic_step_curve(col_p, exist_prob=np.ones(W), curve_type="survival")
    assert all(c in dec.uncertainty_cols for c in range(20, 25))
    assert len(dec.uncertainty_cols) == 5

    # 3. Partial-jump duplicate trace (>= 65% of shared columns within 4px, jumps at end) gets deduplicated
    act = np.ones(100, dtype=bool)
    y_clean = np.full(100, 40.0)
    y_jump = np.full(100, 40.5)
    y_jump[80:] = 200.0  # Jumps wildly at tail -> large global MAE, yet 80% identical!
    arms = [
        ExtractedArm(
            arm_id=0, label="Arm 1", steps_px=[(0.0, 40.0), (99.0, 40.0)],
            times=np.array([0.0, 10.0]), values=np.array([0.9, 0.9]),
            prompt_source="pass1_seed", uncertainty_fraction=0.02,
            decoded=DecodedArmCurve([(0.0, 40.0)], y_clean, act, [], dec_h=256),
        ),
        ExtractedArm(
            arm_id=1, label="Arm 2", steps_px=[(0.0, 40.5), (99.0, 200.0)],
            times=np.array([0.0, 10.0]), values=np.array([0.9, 0.2]),
            prompt_source="pass1_seed", uncertainty_fraction=0.35,
            decoded=DecodedArmCurve([(0.0, 40.5)], y_jump, act, [], dec_h=256),
        ),
    ]
    deduped, n_dropped = _deduplicate_extracted_arms(arms)
    assert n_dropped == 1 and len(deduped) == 1 and deduped[0].uncertainty_fraction == 0.02


def test_large_n_low_incidence_ipd_and_multipanel_stage1_scoping() -> None:
    """Verify normalized tick_prior on N=17,662 cuminc (0-0.01) vaccine trials and multi-panel Stage 1 scoping."""
    from kmdigitize.ml.onnx_runners import LayoutDetection, pack_stage1_detections

    # 1. Large-N low-incidence cumulative incidence (NEJM AZD1222 scale: N=17,662, 1% incidence, sparse fused ticks)
    times = np.linspace(15.0, 125.0, 25)
    cuminc = np.linspace(0.0, 0.010, 25)
    cens_ticks = np.linspace(18.0, 122.0, 40)
    res = reconstruct_ipd_constrained(
        times=times,
        survival=cuminc,
        risk_times=[15.0, 45.0, 75.0, 105.0],
        n_risk=[17662, 12210, 4545, 316],
        censor_times=cens_ticks,
        curve_type="cuminc",
        y_scale="proportion",
        start_time=15.0,
    )
    assert res.risk_table_mae == 0.0
    assert res.km_mae < 0.002, f"Unnormalized tick_prior distorted low-incidence KM curve: MAE={res.km_mae:.4f}"
    n_events = int(res.ipd["status"].sum())
    assert 60 <= n_events <= 220, f"Unexpected event count on 1% incidence N=17,662 cohort: {n_events}"

    # 2. Multi-panel Stage 1 scoping: Panel A (left) must NOT absorb Panel B's (right) risk table or ticks
    dets = [
        LayoutDetection(0, "plot_panel", BBox(x1=50, y1=40, x2=350, y2=300), 0.95),
        LayoutDetection(0, "plot_panel", BBox(x1=450, y1=40, x2=750, y2=300), 0.85),
        LayoutDetection(5, "risk_table_box", BBox(x1=50, y1=340, x2=350, y2=420), 0.80),
        LayoutDetection(5, "risk_table_box", BBox(x1=450, y1=340, x2=750, y2=420), 0.96),
        LayoutDetection(7, "x_tick_spine", BBox(x1=55, y1=296, x2=65, y2=304), 0.90),
        LayoutDetection(7, "x_tick_spine", BBox(x1=335, y1=296, x2=345, y2=304), 0.90),
        LayoutDetection(7, "x_tick_spine", BBox(x1=460, y1=296, x2=470, y2=304), 0.98),
        LayoutDetection(8, "y_tick_spine", BBox(x1=46, y1=60, x2=54, y2=70), 0.90),
        LayoutDetection(8, "y_tick_spine", BBox(x1=446, y1=60, x2=454, y2=70), 0.98),
    ]
    packed = pack_stage1_detections(dets, orig_w=800, orig_h=500)
    assert packed.plot_panel.x1 == 50.0
    assert packed.risk_table_box is not None and packed.risk_table_box.x1 == 50.0
    assert len(packed.x_tick_spines) == 2 and all(tx < 400.0 for tx, _ in packed.x_tick_spines)
    assert len(packed.y_tick_spines) == 1 and packed.y_tick_spines[0][0] < 100.0
