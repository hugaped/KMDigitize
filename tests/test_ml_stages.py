"""Tests for Stage 1 YOLO export/deskew, Stage 2 RANSAC calibration & risk-table parsing, Stage 3 dataset, and Viterbi decoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kmdigitize.data_gen.py_generator.render_km import generate_python_sample
from kmdigitize.data_gen.sharding import ShardedSampleIndex
from kmdigitize.ml.decoding.step_decoder import decode_monotonic_step_curve, extract_and_snap_censoring_peaks
from kmdigitize.ml.stage1_layout.dataset import export_yolo_dataset
from kmdigitize.ml.stage1_layout.deskew import estimate_skew_angle
from kmdigitize.ml.stage2_ocr.calibration import TickObservation, calibrate_axes, parse_tick_number
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, parse_risk_cell, parse_risk_table_tokens
from kmdigitize.ml.stage3_curves.dataset import KMCurveDataset
from kmdigitize.schema import BBox


def test_tick_number_parsing_quirks() -> None:
    """Verify European decimal commas, SPSS .00, percentages, and OCR O/l typos."""
    assert parse_tick_number("0,25") == (0.25, False)
    assert parse_tick_number("1,0") == (1.0, False)
    assert parse_tick_number(".00") == (0.0, False)
    assert parse_tick_number("80%") == (80.0, True)
    assert parse_tick_number("1OO%") == (100.0, True)
    assert parse_tick_number("Months")[0] is None


def test_ransac_axis_calibration_rejects_ocr_outliers() -> None:
    """Verify RANSAC + Huber calibration recovers exact linear mapping despite an OCR outlier."""
    # True x: time = (px - 100) / 10  (0..60 across px 100..700)
    # True y: surv = (500 - px) / 400 (0.0..1.0 across px 500..100)
    x_obs = [
        TickObservation(px=100.0, raw_text="0"),
        TickObservation(px=220.0, raw_text="12"),
        TickObservation(px=340.0, raw_text="24"),
        TickObservation(px=460.0, raw_text="360"),  # Injected 10x OCR misread!
        TickObservation(px=580.0, raw_text="48"),
        TickObservation(px=700.0, raw_text="60"),
    ]
    y_obs = [
        TickObservation(px=500.0, raw_text="0,00"),
        TickObservation(px=400.0, raw_text="0,25"),
        TickObservation(px=300.0, raw_text="0,50"),
        TickObservation(px=200.0, raw_text="0,75"),
        TickObservation(px=100.0, raw_text="1,00"),
    ]
    cal = calibrate_axes(x_obs, y_obs)
    assert cal.x_inliers == 5
    assert cal.y_inliers == 5
    assert cal.x_residual_px < 0.2
    assert cal.y_residual_px < 0.2
    t, s = cal.px_to_data(460.0, 200.0)
    assert abs(float(t) - 36.0) < 0.05
    assert abs(float(s) - 0.75) < 0.002


def test_risk_table_parser_commas_parens_and_monotonic_warning() -> None:
    """Verify comma thousands, parenthetical counts, and non-monotonic OCR anomaly flagging."""
    assert parse_risk_cell("17,662") == (17662, None)
    assert parse_risk_cell("120 (14)") == (120, 14)

    tick_xs = [200.0, 350.0, 500.0]
    tick_vals = [0.0, 12.0, 24.0]
    tokens = [
        OCRToken("No. at Risk", BBox(x1=50, y1=10, x2=150, y2=24)),
        OCRToken("Arm A", BBox(x1=50, y1=40, x2=120, y2=54)),
        OCRToken("1,200 (0)", BBox(x1=180, y1=40, x2=220, y2=54)),
        OCRToken("850 (42)", BBox(x1=330, y1=40, x2=370, y2=54)),
        OCRToken("910 (55)", BBox(x1=480, y1=40, x2=520, y2=54)),  # Non-monotonic OCR glitch!
    ]
    parsed = parse_risk_table_tokens(tokens, tick_xs, tick_vals, panel_left_x=185.0)
    assert parsed.row_labels == ["Arm A"]
    assert parsed.n_risk_matrix == [[1200, 850, 910]]
    assert parsed.aux_matrix == [[0, 42, 55]]
    assert any("increased" in w for w in parsed.warnings)


def test_viterbi_step_decoder_survival_and_cuminc() -> None:
    """Verify Viterbi DP decoder recovers exact monotonic step curves & snapped censoring ticks."""
    H, W = 200, 120
    y_grid = np.arange(H, dtype=np.float64)[:, None]

    for curve_type in ("survival", "cuminc"):
        # Piecewise-constant ground truth trajectory
        if curve_type == "survival":
            y_true = np.full(W, 20.4)
            y_true[30:70] = 65.7
            y_true[70:] = 132.2
        else:
            y_true = np.full(W, 180.3)
            y_true[30:70] = 120.6
            y_true[70:] = 45.2

        # Synthesize noisy column probability distribution + sharp drop probabilities
        rng = np.random.default_rng(7)
        jitter = rng.normal(0.0, 0.8, size=W)
        # Inject an isolated 12px nuisance spike at col 50 (e.g., text/CI clutter) -> DP must ignore!
        y_noisy = y_true + jitter
        y_noisy[50] += 18.0 if curve_type == "survival" else -18.0

        logits = -0.5 * ((y_grid - y_noisy[None, :]) / 1.8) ** 2
        probs = np.exp(logits - np.max(logits, axis=0, keepdims=True))
        probs /= np.sum(probs, axis=0, keepdims=True)

        exist = np.ones(W, dtype=np.float64)
        drops = np.zeros(W, dtype=np.float64)
        drops[[30, 70]] = 0.95

        decoded = decode_monotonic_step_curve(probs, exist, drops, curve_type=curve_type)
        mae_px = float(np.mean(np.abs(decoded.y_per_col - y_true)))
        assert mae_px < 0.8, f"{curve_type} Viterbi MAE too high: {mae_px:.3f} px"

        # Verify strict monotonicity
        diffs = np.diff(decoded.y_per_col)
        if curve_type == "survival":
            assert float(np.min(diffs)) >= -1e-6
        else:
            assert float(np.max(diffs)) <= 1e-6

        # Verify censoring peak snapper snaps onto curve & rejects off-curve false positive
        hm = np.zeros((H, W), dtype=np.float64)
        hm[int(round(y_true[45])), 45] = 0.92
        hm[int(round(y_true[85])), 85] = 0.88
        hm[10, 85] = 0.90 if curve_type == "cuminc" else 0.0  # Off-curve false positive
        snapped = extract_and_snap_censoring_peaks(hm, decoded, peak_thresh=0.4)
        assert len(snapped) == 2
        assert abs(snapped[0][0] - 45.0) <= 1.0
        assert abs(snapped[1][0] - 85.0) <= 1.0


def test_stage1_yolo_export_and_stage3_dataset_pipeline(tmp_path: Path) -> None:
    """End-to-end smoke test: v1.5 generation -> Stage 1 YOLO export -> Stage 3 Dataset targets."""
    gen_dir = tmp_path / "synth"
    for i in range(4):
        rng = np.random.default_rng(500 + i)
        generate_python_sample(f"py_{i:06d}", rng=rng, out_dir=gen_dir, hard_case=(i % 2 == 1), try_pdf_roundtrip=False)

    yolo_yaml = export_yolo_dataset(gen_dir, tmp_path / "yolo", val_fraction=0.25, symlink_images=False)
    assert yolo_yaml.exists()

    index = ShardedSampleIndex(gen_dir)
    assert len(index) == 4
    ds = KMCurveDataset(index, img_width=256, img_height=128, is_train=True)
    item = ds[0]
    assert item["panel_input"].shape == (4, 128, 256)
    assert item["swatch_rgb"].shape == (3, 32, 64)
    assert item["y_col"].shape == (256,)
    assert item["inst_map"].shape == (128, 256)
    assert float(item["exist_col"].sum()) > 10.0

    # Smoke-test deskewer returns a finite small angle on an upright generated plot
    from PIL import Image
    sdirs = sorted(p.parent for p in gen_dir.rglob("meta.json"))
    ang = estimate_skew_angle(Image.open(sdirs[0] / "image.jpg"))
    assert -6.5 <= ang <= 6.5
