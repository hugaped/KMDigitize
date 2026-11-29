"""Comprehensive tests for Phase 4.5 upgrades:
- .tar WebDataset sharding + continuous randomization + LOPO filtering
- Stage 3 full-res plateau centroid refiner
- Stage 2 spine-projection tick refiner
- Vector PDF fast-path extractor (pure-Python geometry primitives)
- Hard-constraint Stage 4 IPD solver + admissible ensemble HR uncertainty
- 5-mode Oracle stage-decomposition benchmark + uncertainty calibration
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from kmdigitize.data_gen.py_generator.render_km import generate_python_sample
from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.data_gen.sharding import ShardedSampleIndex, write_sample_to_tar
from kmdigitize.ml.decoding.step_decoder import DecodedArmCurve, refine_plateaus_fullres
from kmdigitize.ml.eval.oracle_benchmark import (
    ArmCurveData,
    CasePrediction,
    OracleCase,
    evaluate_oracle_decomposition,
    evaluate_uncertainty_calibration,
)
from kmdigitize.ml.stage1_layout.dataset import export_yolo_dataset
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration
from kmdigitize.ml.stage2_ocr.spine_refiner import detect_axis_spines, refine_tick_positions
from kmdigitize.ml.stage3_curves.dataset import KMCurveDataset
from kmdigitize.reconstruction.constrained_ipd import (
    compute_ensemble_pairwise_hr,
    reconstruct_ipd_constrained,
    reconstruct_ipd_ensemble,
)
from kmdigitize.schema import BBox
from kmdigitize.vector_pdf.extractor import (
    TextSpan,
    VectorSegment,
    extract_km_from_primitives,
)


def test_tar_sharding_continuous_randomization_and_lopo(tmp_path: Path) -> None:
    """Verify .tar WebDataset round-trip into Stage 1 YOLO export & Stage 3 anisotropic dataset + LOPO."""
    tar_path = tmp_path / "shards" / "shard_0000.tar"
    tar_path.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "w") as tf:
        for i in range(4):
            rng = np.random.default_rng(900 + i)
            img, meta, arm_masks, censor_kps, nuis = generate_python_sample(
                f"tar_{i:06d}",
                rng=rng,
                out_dir=None,
                hard_case=(i % 2 == 1),
                continuous_prob=1.0 if i < 2 else 0.0,
                try_pdf_roundtrip=False,
            )
            write_sample_to_tar(tf, meta.sample_id, img, meta, arm_masks, censor_kps, nuis)

    idx = ShardedSampleIndex(tar_path.parent)
    assert len(idx) == 4
    engines = {idx.load(i)[1].engine for i in range(len(idx))}
    assert "py_continuous" in engines

    # LOPO exclusion should drop py_continuous cleanly
    idx_lopo = ShardedSampleIndex(tar_path.parent, exclude_engines={"py_continuous"})
    assert len(idx_lopo) == 2
    assert all(idx_lopo.load(i)[1].engine != "py_continuous" for i in range(len(idx_lopo)))

    # Stage 1 YOLO export directly from .tar shards
    yaml_path = export_yolo_dataset(tar_path.parent, tmp_path / "yolo_from_tar", val_fraction=0.25)
    assert yaml_path.exists()
    assert len(list((tmp_path / "yolo_from_tar" / "images" / "train").glob("*"))) == 3
    assert len(list((tmp_path / "yolo_from_tar" / "images" / "val").glob("*"))) == 1

    # Stage 3 anisotropic 1024x512 (scaled to 256x128 for fast test) directly from .tar shards
    ds = KMCurveDataset(idx, img_width=256, img_height=128, is_train=False)
    sample = ds[0]
    assert sample["panel_input"].shape == (4, 128, 256)
    assert sample["inst_map"].shape == (128, 256)


def test_spine_refiner_subpixel_accuracy_and_tickless_fallback() -> None:
    """Verify 1D spine projection + tick centroid refiner achieves <0.3 px error and preserves tickless plots."""
    H, W = 300, 400
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    # Crisp 1 px dark spines at y=250 (x-axis) and x=60 (y-axis)
    img[250, 60:361, :] = 10
    img[40:251, 60, :] = 10

    # Physical outward ticks (5 px long) at exact known coordinates
    true_x_ticks = [60.0, 135.0, 210.0, 285.0, 360.0]
    true_y_ticks = [40.0, 110.0, 180.0, 250.0]
    for xt in true_x_ticks:
        img[251:257, int(xt), :] = 10
    for yt in true_y_ticks:
        img[int(yt), 54:60, :] = 10

    # Pass slightly noisy plot_panel box (off by 3-4 px)
    coarse_panel = BBox(x1=63.0, y1=42.0, x2=358.0, y2=246.0)
    spine = detect_axis_spines(img, coarse_panel)
    assert abs(spine.x_spine_y - 250.0) < 0.3
    assert abs(spine.y_spine_x - 60.0) < 0.3

    coarse_x = [t + offset for t, offset in zip(true_x_ticks, [3.2, -2.8, 4.1, -3.5, 2.1])]
    refined_x = refine_tick_positions(img, spine, coarse_x, axis="x")
    assert all(r.refined for r in refined_x)
    max_x_err = max(abs(r.refined_px - t) for r, t in zip(refined_x, true_x_ticks))
    assert max_x_err < 0.35

    coarse_y = [t + offset for t, offset in zip(true_y_ticks, [2.7, -3.1, 2.9, -2.5])]
    refined_y = refine_tick_positions(img, spine, coarse_y, axis="y")
    assert all(r.refined for r in refined_y)
    max_y_err = max(abs(r.refined_px - t) for r, t in zip(refined_y, true_y_ticks))
    assert max_y_err < 0.35

    # Tickless white image should safely leave coarse positions untouched
    blank = np.full((H, W, 3), 255, dtype=np.uint8)
    spine_blank = detect_axis_spines(blank, coarse_panel)
    res_blank = refine_tick_positions(blank, spine_blank, coarse_x, axis="x")
    assert not any(r.refined for r in res_blank)
    assert all(abs(r.refined_px - c) < 1e-9 for r, c in zip(res_blank, coarse_x))


def test_fullres_hybrid_plateau_centroid_refiner() -> None:
    """Verify full-resolution pixel centroid refiner snaps perturbed plateaus to < 0.35 px."""
    H, W = 200, 300
    panel = np.full((H, W, 3), 255, dtype=np.uint8)
    # Draw crisp blue step curve at y=40 (x: 0..149) and y=110 (x: 150..299)
    blue = np.array([25, 90, 210], dtype=np.uint8)
    panel[39:42, 0:150, :] = blue
    panel[109:112, 150:300, :] = blue

    # Coarse model prediction off by +2.3 px and -2.1 px
    y_coarse = np.empty(W, dtype=np.float64)
    y_coarse[:150] = 42.3
    y_coarse[150:] = 107.9
    decoded = DecodedArmCurve(
        steps_px=[(0.0, 42.3), (150.0, 107.9), (299.0, 107.9)],
        y_per_col=y_coarse,
        active_cols=np.ones(W, dtype=bool),
        censor_px=[],
    )
    refined = refine_plateaus_fullres(decoded, panel, arm_rgb_hint=(25, 90, 210), curve_type="survival")
    assert len(refined) == 3
    assert abs(refined[0][1] - 40.0) < 0.35
    assert abs(refined[1][1] - 110.0) < 0.35


def test_vector_pdf_extractor_exact_recovery() -> None:
    """Verify pure-Python Vector PDF extractor recovers exact curves, censoring ticks & risk table."""
    # Canvas: 600 x 450; plot panel x: [100, 500] (t: 0..40), y: [50, 250] (S: 1.0..0.0)
    segs: list[VectorSegment] = [
        # Spines
        VectorSegment(100, 250, 500, 250, (0.0, 0.0, 0.0), 1.0),
        VectorSegment(100, 50, 100, 250, (0.0, 0.0, 0.0), 1.0),
        # Light gray gridlines (must be ignored!)
        VectorSegment(100, 150, 500, 150, (0.88, 0.88, 0.88), 0.5),
    ]
    # Physical ticks
    for tv, tx in [(0, 100), (10, 200), (20, 300), (30, 400), (40, 500)]:
        segs.append(VectorSegment(tx, 250, tx, 255, (0.0, 0.0, 0.0), 0.8))
    for sv, ty in [(0.0, 250), (0.5, 150), (1.0, 50)]:
        segs.append(VectorSegment(95, ty, 100, ty, (0.0, 0.0, 0.0), 0.8))

    # Arm 1 (blue): (t=0..15, S=1.0), drop to S=0.75 (t=15..30), drop to S=0.50 (t=30..40) + censor tick at t=22
    blue = (0.1, 0.3, 0.8)
    segs.extend([
        VectorSegment(100, 50, 250, 50, blue, 1.5),
        VectorSegment(250, 50, 250, 100, blue, 1.5),
        VectorSegment(250, 100, 400, 100, blue, 1.5),
        VectorSegment(400, 100, 400, 150, blue, 1.5),
        VectorSegment(400, 150, 500, 150, blue, 1.5),
        # Censoring tick centered on y=100 at x=320 (t=22)
        VectorSegment(320, 96, 320, 104, blue, 1.2),
    ])

    # Arm 2 (red): (t=0..10, S=1.0), drop to S=0.60 (t=10..25), drop to S=0.25 (t=25..40)
    red = (0.85, 0.15, 0.15)
    segs.extend([
        VectorSegment(100, 50, 200, 50, red, 1.5),
        VectorSegment(200, 50, 200, 130, red, 1.5),
        VectorSegment(200, 130, 350, 130, red, 1.5),
        VectorSegment(350, 130, 350, 200, red, 1.5),
        VectorSegment(350, 200, 500, 200, red, 1.5),
    ])

    spans = [
        # X-axis labels
        TextSpan("0", 96, 260, 104, 272),
        TextSpan("10", 192, 260, 208, 272),
        TextSpan("20", 292, 260, 308, 272),
        TextSpan("30", 392, 260, 408, 272),
        TextSpan("40", 492, 260, 508, 272),
        # Y-axis labels
        TextSpan("0.0", 65, 244, 88, 256),
        TextSpan("0.5", 65, 144, 88, 156),
        TextSpan("1.0", 65, 44, 88, 56),
        # Risk table rows
        TextSpan("100", 90, 310, 110, 322),
        TextSpan("80", 192, 310, 208, 322),
        TextSpan("60", 292, 310, 308, 322),
        TextSpan("40", 392, 310, 408, 322),
        TextSpan("20", 492, 310, 508, 322),
    ]

    ext = extract_km_from_primitives(segs, spans, page_width=600.0, page_height=450.0)
    assert ext.is_vector_km is True
    assert ext.confidence > 0.95
    assert ext.curve_type == "survival"
    assert len(ext.arms) == 2

    arm_blue = next(a for a in ext.arms if a.color_hex.startswith("#1a"))
    assert abs(float(arm_blue.survivals[-1]) - 0.50) < 1e-3
    assert len(arm_blue.censoring_times) == 1
    assert abs(float(arm_blue.censoring_times[0]) - 22.0) < 0.05
    assert ext.risk_table_rows == [[100, 80, 60, 40, 20]]


def _make_two_arm_ipd(seed: int, n_per_arm: int = 120, max_t: float = 48.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for aid, (lbl, scale) in enumerate([("Control", 24.0), ("Treatment", 38.0)]):
        ev_t = rng.weibull(1.3, size=n_per_arm) * scale
        cens_t = rng.uniform(0.35 * max_t, max_t * 1.15, size=n_per_arm)
        obs_t = np.minimum(np.minimum(ev_t, cens_t), max_t)
        status = ((ev_t <= cens_t) & (ev_t <= max_t)).astype(np.int32)
        rows.append(
            pd.DataFrame({"arm_id": aid, "arm_label": lbl, "time": obs_t, "status": status})
        )
    return pd.concat(rows, ignore_index=True)


def test_constrained_ipd_zero_risk_table_error_and_ensemble_hr() -> None:
    """Verify hard-constraint Stage 4 solver hits exact 0.0 risk-table MAE & tight ensemble HR."""
    ipd = _make_two_arm_ipd(seed=1234)
    max_t = float(ipd["time"].max())
    rt = [round(max_t * f, 2) for f in (0.0, 0.2, 0.4, 0.6, 0.8)]

    ensembles = []
    for aid in [0, 1]:
        sub = ipd[ipd["arm_id"] == aid]
        t_arr = sub["time"].to_numpy()
        e_arr = sub["status"].to_numpy()
        km = fit_kaplan_meier(t_arr, e_arr)
        nr = [int(np.sum(t_arr >= r)) for r in rt]
        cens_t = t_arr[e_arr == 0]

        res = reconstruct_ipd_constrained(
            times=km["times"],
            survival=km["survival"],
            risk_times=rt,
            n_risk=nr,
            censor_times=cens_t,
            arm_id=aid,
            arm_label=f"Arm {aid}",
        )
        assert res.risk_table_mae is not None and res.risk_table_mae == 0.0
        assert res.km_mae < 0.015

        ens = reconstruct_ipd_ensemble(
            times=km["times"],
            survival=km["survival"],
            risk_times=rt,
            n_risk=nr,
            censor_times=cens_t,
            arm_id=aid,
            arm_label=f"Arm {aid}",
            n_samples=12,
            seed=42 + aid,
        )
        assert ens.exact_risk_table_match is True
        assert ens.rmst_p05 <= ens.rmst_p50 <= ens.rmst_p95
        ensembles.append(ens)

    hr_ens = compute_ensemble_pairwise_hr(ensembles[0], ensembles[1])
    assert np.isfinite(hr_ens.hr_p50)
    assert hr_ens.hr_p05 <= hr_ens.hr_p50 <= hr_ens.hr_p95


def test_oracle_stage_decomposition_and_uncertainty_calibration() -> None:
    """Verify 5-mode Oracle benchmark isolates injected stage noise cleanly & calibrates uncertainty."""
    cases: list[OracleCase] = []
    preds: dict[str, CasePrediction] = {}

    for cid_idx in range(3):
        ipd = _make_two_arm_ipd(seed=2026 + cid_idx)
        max_t = float(ipd["time"].max())
        rt = [round(max_t * f, 2) for f in (0.0, 0.25, 0.50, 0.75)]

        # Simple exact pixel calibration: x_px in [100, 600], y_px in [50, 450]
        gt_calib = AxisCalibration(
            x_slope=max_t / 500.0,
            x_intercept=-100.0 * (max_t / 500.0),
            y_slope=-1.0 / 400.0,
            y_intercept=1.0 + 50.0 / 400.0,
            x_residual_px=0.0,
            y_residual_px=0.0,
            y_scale="proportion",
            x_inliers=5,
            y_inliers=5,
        )
        # Slightly biased predicted axis calibration (+5% time stretch)
        pred_calib = AxisCalibration(
            x_slope=gt_calib.x_slope * 1.06,
            x_intercept=gt_calib.x_intercept,
            y_slope=gt_calib.y_slope,
            y_intercept=gt_calib.y_intercept,
            x_residual_px=0.9,
            y_residual_px=0.2,
            y_scale="proportion",
            x_inliers=5,
            y_inliers=5,
        )

        gt_arms: list[ArmCurveData] = []
        pred_arms: list[ArmCurveData] = []
        for aid in [0, 1]:
            sub = ipd[ipd["arm_id"] == aid]
            t_arr = sub["time"].to_numpy()
            e_arr = sub["status"].to_numpy()
            km = fit_kaplan_meier(t_arr, e_arr)
            px_x, px_y = gt_calib.data_to_px(km["times"], km["survival"])
            c_px_x, _ = gt_calib.data_to_px(t_arr[e_arr == 0], np.zeros(int(np.sum(e_arr == 0))))
            nr = [int(np.sum(t_arr >= r)) for r in rt]
            gt_arms.append(ArmCurveData(aid, f"Arm {aid}", px_x, px_y, c_px_x, nr))
            # Perturb predicted curve vertically by 6 px (~0.015 S shift)
            pred_arms.append(ArmCurveData(aid, f"Arm {aid}", px_x, px_y + 6.0, c_px_x, nr))

        cid = f"case_{cid_idx}"
        cases.append(OracleCase(cid, ipd, gt_calib, gt_arms, rt))
        preds[cid] = CasePrediction(
            case_id=cid,
            pred_calibration=pred_calib,
            pred_arms=pred_arms,
            pred_risk_times=rt,
            pred_risk_counts=[a.risk_counts for a in gt_arms],
        )

    reports = evaluate_oracle_decomposition(cases, preds, solver="constrained")
    assert set(reports.keys()) == {
        "oracle_ceiling",
        "pred_axes_only",
        "pred_risk_only",
        "pred_curves_only",
        "end_to_end",
    }
    assert reports["oracle_ceiling"].risk_table_exact_match_rate == 1.0
    assert reports["oracle_ceiling"].rmst_rel_err_p50 < 0.02
    assert reports["pred_curves_only"].landmark_err_mean > reports["oracle_ceiling"].landmark_err_mean
    assert reports["end_to_end"].rmst_rel_err_p50 > reports["oracle_ceiling"].rmst_rel_err_p50

    # Uncertainty calibration: higher uncertainty flags higher error -> strictly lower error at lower coverage
    unc = evaluate_uncertainty_calibration(
        uncertainty_scores=[0.1, 0.2, 0.3, 0.6, 0.9, 1.2, 1.8, 2.5, 3.1, 4.0],
        true_errors=[0.01, 0.02, 0.02, 0.04, 0.06, 0.08, 0.11, 0.15, 0.20, 0.30],
    )
    assert unc.spearman_rho > 0.95
    assert unc.error_at_coverage[0.7] < unc.error_at_coverage[1.0]


def test_v16_risk_table_interleaved_events_redacted_and_decimal_rejection() -> None:
    """Verify v1.6 Stage 2 risk-table parser handles NEJM/Lancet interleaved (events), <10 cells, and decimal tables."""
    from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, parse_risk_table_tokens

    tick_xs = [200.0, 350.0, 500.0, 650.0]
    tick_vals = [0.0, 12.0, 24.0, 36.0]
    tokens = [
        OCRToken("Number at risk (events)", BBox(x1=50, y1=10, x2=180, y2=24)),
        # Row 1: NEJM/Stata interleaved parenthetical interval events between x-ticks + redacted '<10' cell
        OCRToken("CRT", BBox(x1=60, y1=40, x2=110, y2=54)),
        OCRToken("441", BBox(x1=188, y1=40, x2=212, y2=54)),
        OCRToken("(4)", BBox(x1=265, y1=40, x2=285, y2=54)),
        OCRToken("422", BBox(x1=338, y1=40, x2=362, y2=54)),
        OCRToken("(5)", BBox(x1=415, y1=40, x2=435, y2=54)),
        OCRToken("411", BBox(x1=488, y1=40, x2=512, y2=54)),
        OCRToken("(18)", BBox(x1=562, y1=40, x2=588, y2=54)),
        OCRToken("<10", BBox(x1=638, y1=40, x2=662, y2=54)),
        # Row 2: Decimal landmark percentage row (must be rejected cleanly!)
        OCRToken("NASH (%)", BBox(x1=60, y1=80, x2=130, y2=94)),
        OCRToken("27.3", BBox(x1=188, y1=80, x2=212, y2=94)),
        OCRToken("51.8", BBox(x1=338, y1=80, x2=362, y2=94)),
        OCRToken("57.8", BBox(x1=488, y1=80, x2=512, y2=94)),
        OCRToken("64.2", BBox(x1=638, y1=80, x2=662, y2=94)),
    ]
    parsed = parse_risk_table_tokens(tokens, tick_xs, tick_vals, panel_left_x=185.0)
    assert parsed.row_labels == ["CRT"]
    assert parsed.n_risk_matrix == [[441, 422, 411, None]]
    assert parsed.interval_events_matrix == [[4, 5, 18]]
    assert any("privacy-redacted" in w for w in parsed.warnings)
    assert any("decimal row" in w for w in parsed.warnings)


def test_wave1_deskew_ycol_pass1_modes_and_sharding_lru(tmp_path: Path) -> None:
    """Verify C1 rotated y_col deskew, C2 Pass-1/multi-mode eval, and ShardedSampleIndex LRU + mixed scan."""
    from kmdigitize.data_gen.degradations import _apply_rotation_sync

    # Create 3 separate .tar shards (one forcefully rotated by +3.8 deg) + 1 loose sample dir
    root = tmp_path / "mixed_data"
    root.mkdir(parents=True, exist_ok=True)
    for shard_i in range(3):
        tp = root / f"shard_{shard_i:02d}.tar"
        with tarfile.open(tp, "w") as tf:
            img, meta, am, ck, nu = generate_python_sample(
                f"w1_tar_{shard_i}",
                rng=np.random.default_rng(1100 + shard_i),
                out_dir=None,
                hard_case=False,
                try_pdf_roundtrip=False,
            )
            if shard_i == 0:
                # Guarantee a strong +3.8 deg rotation to test C1 deskew explicitly
                img, am, nu_opt, meta = _apply_rotation_sync(img, am, nu, meta, 3.8)
                nu = nu_opt if nu_opt is not None else np.zeros((img.height, img.width), dtype=np.uint8)
                meta.degradation.rotation_deg = round(float(meta.degradation.rotation_deg) + 3.8, 3)
            write_sample_to_tar(tf, meta.sample_id, img, meta, am, ck, nu)

    # Also add 1 loose directory sample so we verify mixed .tar + loose scanning (no silent skip!)
    generate_python_sample(
        "w1_loose_0",
        rng=np.random.default_rng(1200),
        out_dir=root / "loose" / "w1_loose_0",
        hard_case=False,
        try_pdf_roundtrip=False,
    )

    with ShardedSampleIndex(root, max_open_tars=2) as idx:
        assert len(idx) == 4  # 3 tar samples + 1 loose sample!
        # Touch all 3 tar samples; LRU cache must cap open raw handles at max_open_tars=2
        for i in range(3):
            idx.load(i)
        assert len(idx._raw_handles) <= 2

        # C1: Deskewed rotated sample (index 0) must keep y_col aligned to arm_mask (<1.0 px MAE)
        ds_sw = KMCurveDataset(idx, img_width=512, img_height=256, is_train=False, eval_mode="swatch_only")
        s0 = ds_sw[0]
        mask0 = s0["arm_mask"][0] > 0.5
        yc0, ex0, dc0 = s0["y_col"], s0["exist_col"] > 0.5, s0["drop_col"] > 0.25
        col_errs = []
        for x in range(512):
            if ex0[x] and not dc0[x]:
                ys = np.where(mask0[:, x])[0]
                if len(ys) > 0 and (ys.max() - ys.min()) < 8:
                    col_errs.append(abs(float(yc0[x]) - float(ys.mean())))
        assert col_errs, "Expected active non-drop columns on rotated sample"
        assert float(np.mean(col_errs)) < 1.0, f"Rotated deskew y_col MAE too high: {np.mean(col_errs):.3f}px"

        # C2: Validation eval modes (swatch_only must not leak seed when swatch exists; pass1 has zero prompt!)
        if s0["has_swatch"] > 0.5:
            assert float(s0["panel_input"][3].max()) == 0.0
        assert float(s0["is_pass1"]) == 0.0

        ds_sd = KMCurveDataset(idx, img_width=512, img_height=256, is_train=False, eval_mode="seed_only")
        sd0 = ds_sd[0]
        assert float(sd0["has_swatch"]) == 0.0
        assert float(sd0["panel_input"][3].max()) > 0.5
        assert float(sd0["is_pass1"]) == 0.0

        ds_p1 = KMCurveDataset(idx, img_width=512, img_height=256, is_train=False, eval_mode="pass1")
        p10 = ds_p1[0]
        assert float(p10["has_swatch"]) == 0.0
        assert float(p10["panel_input"][3].max()) == 0.0
        assert float(p10["is_pass1"]) == 1.0

        # C2: Training mode with pass1_prob=0.5 actually emits Pass-1 samples
        ds_tr = KMCurveDataset(idx, img_width=512, img_height=256, is_train=True, pass1_prob=0.5)
        ds_tr.rng = np.random.default_rng(7)
        saw_p1, saw_arm = False, False
        for k in range(16):
            st = ds_tr[k % len(idx)]
            if st["is_pass1"] > 0.5:
                assert float(st["has_swatch"]) == 0.0 and float(st["panel_input"][3].max()) == 0.0
                saw_p1 = True
            else:
                saw_arm = True
        assert saw_p1 and saw_arm
