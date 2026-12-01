"""Regression tests for Phase 3 upgrades: wrapped risk tables, floating curve labels, PDF scanner dedup, Stage 1 multi-label, PMC miner, CLI parity, and blind validation harness."""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from kmdigitize.cli import _parse_crop_arg, _parse_landmarks_arg, main as cli_main
from kmdigitize.eval_benchmark import (
    evaluate_summary_payload,
    run_benchmark,
    write_manifest_template,
)
from kmdigitize.ml.onnx_runners import Stage1OnnxDetector
from kmdigitize.ml.stage1_layout.dataset import LAYOUT_CLASSES
from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration, TickObservation
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken, ParsedRiskTable, parse_risk_table_tokens
from kmdigitize.pdf_scanner import prescreen_pdf_pages
from kmdigitize.pipeline import (
    ExtractedArm,
    _match_traced_arms_to_floating_labels,
    match_arms_to_risk_table,
)
from kmdigitize.schema import BBox
from kmdigitize.vector_pdf.extractor import VectorArmResult, VectorKMExtraction
from kmdigitize.vector_pdf.pmc_miner import _extraction_to_metadata


def test_wrapped_multiline_risk_table_5_lines_and_header_strip() -> None:
    """5-line wrapped labels beneath Row 1 and 3-line wrapped labels beneath Row 2 chain cleanly without leaking header."""
    tokens = [
        OCRToken(text="No. of patients", box=BBox(x1=5, y1=462, x2=110, y2=476)),
        # Row 1 numbers at y=490 + 5-line wrapped label below
        OCRToken(text="Revision from", box=BBox(x1=5, y1=483, x2=95, y2=497)),
        OCRToken(text="30", box=BBox(x1=130, y1=483, x2=150, y2=497)),
        OCRToken(text="24", box=BBox(x1=230, y1=483, x2=250, y2=497)),
        OCRToken(text="12", box=BBox(x1=330, y1=483, x2=350, y2=497)),
        OCRToken(text="primary anatomic", box=BBox(x1=5, y1=499, x2=105, y2=513)),
        OCRToken(text="shoulder", box=BBox(x1=5, y1=515, x2=70, y2=529)),
        OCRToken(text="arthroplasty to", box=BBox(x1=5, y1=531, x2=95, y2=545)),
        OCRToken(text="RTSA", box=BBox(x1=5, y1=547, x2=45, y2=561)),
        # Row 2 numbers at y=576 + 3-line wrapped label below
        OCRToken(text="Revision from", box=BBox(x1=5, y1=569, x2=95, y2=583)),
        OCRToken(text="15", box=BBox(x1=130, y1=569, x2=150, y2=583)),
        OCRToken(text="10", box=BBox(x1=230, y1=569, x2=250, y2=583)),
        OCRToken(text="4", box=BBox(x1=330, y1=569, x2=350, y2=583)),
        OCRToken(text="primary RTSA to", box=BBox(x1=5, y1=585, x2=98, y2=599)),
        OCRToken(text="RTSA", box=BBox(x1=5, y1=601, x2=45, y2=615)),
    ]
    rt = parse_risk_table_tokens(tokens, [140.0, 240.0, 340.0], [0.0, 5.0, 10.0], panel_left_x=125.0)
    assert len(rt.n_risk_matrix) == 2
    assert rt.n_risk_matrix == [[30, 24, 12], [15, 10, 4]]
    assert rt.row_labels[0] == "Revision from primary anatomic shoulder arthroplasty to RTSA"
    assert rt.row_labels[1] == "Revision from primary RTSA to RTSA"


def test_floating_direct_curve_label_matching_with_duplicates_and_callouts() -> None:
    """Floating direct labels (including stacked lines & right-margin duplicates) attach to generic arms and clear needs_review."""
    class _StubOCR:
        def read_crop(self, img, box):
            return [
                OCRToken(text="76.1", box=BBox(x1=495, y1=80, x2=535, y2=94)),
                OCRToken(text="HR = 0.63 (p=0.005)", box=BBox(x1=380, y1=290, x2=520, y2=306)),
                OCRToken(text="Nivolumab plus", box=BBox(x1=825, y1=136, x2=955, y2=152)),
                OCRToken(text="chemotherapy", box=BBox(x1=830, y1=156, x2=950, y2=172)),
                OCRToken(text="Nivolumab plus", box=BBox(x1=1010, y1=178, x2=1140, y2=194)),
                OCRToken(text="Chemotherapy", box=BBox(x1=1015, y1=198, x2=1145, y2=214)),
                OCRToken(text="Chemotherapy alone", box=BBox(x1=780, y1=252, x2=945, y2=268)),
                OCRToken(text="Chemotherapy", box=BBox(x1=1010, y1=236, x2=1130, y2=252)),
                OCRToken(text="Alone", box=BBox(x1=1015, y1=256, x2=1075, y2=272)),
            ]

    arm0 = ExtractedArm(
        arm_id=0, label="Arm 1",
        steps_px=[(340.0, 20.0), (650.0, 120.0), (980.0, 195.0)],
        times=np.array([0.0, 21.0, 42.0]), values=np.array([100.0, 68.0, 50.0]),
    )
    arm1 = ExtractedArm(
        arm_id=1, label="Arm 2",
        steps_px=[(340.0, 20.0), (650.0, 195.0), (980.0, 245.0)],
        times=np.array([0.0, 21.0, 42.0]), values=np.array([100.0, 48.0, 38.0]),
    )
    rt = ParsedRiskTable(
        timepoints=[0.0, 21.0, 42.0],
        row_labels=["Nivolumab plus chemotherapy", "Chemotherapy alone"],
        n_risk_matrix=[[179, 87, 0], [179, 61, 0]],
    )
    panel = BBox(x1=335.0, y1=10.0, x2=1000.0, y2=375.0)
    _match_traced_arms_to_floating_labels(
        [arm0, arm1],
        Image.new("RGB", (1190, 550), (255, 255, 255)),
        panel=panel,
        ocr=_StubOCR(),  # type: ignore[arg-type]
        risk_table=rt,
    )
    assert "nivolumab" in arm0.label.lower()
    assert "alone" in arm1.label.lower()
    matches = match_arms_to_risk_table([arm0, arm1], rt, curve_type="survival", y_scale="percent")
    assert all(not m.needs_review for m in matches)
    assert matches[0].risk_row_idx == 0 and matches[1].risk_row_idx == 1


def test_pdf_scanner_recurring_logo_dedup_and_monochrome_vector_steps() -> None:
    """Repeating header logo xrefs across >=20% of pages are ignored; monochrome single-segment vector KM plots are caught."""
    import pymupdf

    doc = pymupdf.open()
    # Create one shared 260x160 logo image embedded on ALL 6 pages (identical xref!)
    logo_buf = io.BytesIO()
    Image.new("RGB", (260, 160), (235, 240, 248)).save(logo_buf, format="PNG")
    logo_bytes = logo_buf.getvalue()

    # Unique raster figure on page 4
    fig_buf = io.BytesIO()
    Image.new("RGB", (340, 220), (200, 220, 240)).save(fig_buf, format="PNG")
    fig_bytes = fig_buf.getvalue()

    logo_xref = 0
    for i in range(6):
        page = doc.new_page(width=595, height=842)
        if i == 0:
            logo_xref = page.insert_image(pymupdf.Rect(20, 10, 280, 170), stream=logo_bytes)
        else:
            page.insert_image(pymupdf.Rect(20, 10, 280, 170), xref=logo_xref)
        if i < 4:
            page.insert_text((72, 240), f"Clinical prose section {i + 1} without any curves.")
        elif i == 4:
            page.insert_image(pymupdf.Rect(80, 240, 480, 500), stream=fig_bytes)
        else:
            # Page 5: monochrome (black) single-segment drawings + 'PFS' text (like R pdf() / Stata)
            page.insert_text((72, 220), "PFS by treatment arm (months)")
            for step_i in range(14):
                x0 = 100 + step_i * 22
                y0 = 280 + step_i * 10
                sh1 = page.new_shape()
                sh1.draw_line(pymupdf.Point(x0, y0), pymupdf.Point(x0 + 22, y0))
                sh1.finish(color=(0.0, 0.0, 0.0), width=1.2)
                sh1.commit()
                sh2 = page.new_shape()
                sh2.draw_line(pymupdf.Point(x0 + 22, y0), pymupdf.Point(x0 + 22, y0 + 10))
                sh2.finish(color=(0.0, 0.0, 0.0), width=1.2)
                sh2.commit()

    pdf_bytes = doc.tobytes()
    doc.close()

    n_tot, shortlist = prescreen_pdf_pages(pdf_bytes)
    assert n_tot == 6
    assert [s[0] for s in shortlist] == [4, 5], f"Expected only pages [4, 5], got {shortlist}"
    assert shortlist[0][2] is False and shortlist[1][2] is True


def test_stage1_multilabel_thresholding_keeps_overlapping_classes() -> None:
    """Standard YOLOv8 multi-label thresholding preserves overlapping classes (e.g. legend_box + legend_swatch on one anchor)."""
    n_cls = len(LAYOUT_CLASSES)
    idx_panel = LAYOUT_CLASSES.index("plot_panel")
    idx_leg = LAYOUT_CLASSES.index("legend_box")
    idx_sw = LAYOUT_CLASSES.index("legend_swatch")

    # Build a synthetic (1, 4+C, 2) YOLO output tensor
    arr = np.zeros((1, 4 + n_cls, 2), dtype=np.float32)
    # Anchor 0: clean plot_panel
    arr[0, :4, 0] = [512.0, 400.0, 600.0, 400.0]
    arr[0, 4 + idx_panel, 0] = 0.92
    # Anchor 1: overlapping legend_box (0.88) AND legend_swatch (0.55) on same anchor!
    arr[0, :4, 1] = [620.0, 260.0, 90.0, 24.0]
    arr[0, 4 + idx_leg, 1] = 0.88
    arr[0, 4 + idx_sw, 1] = 0.55

    class _FakeSess:
        def run(self, _out, _feed):
            return [arr]

    det = Stage1OnnxDetector(Path("unused.onnx"), imgsz=1024, conf_thresh=0.25)
    det._sess = _FakeSess()
    det._input_name = "images"
    res = det.detect(Image.new("RGB", (1024, 1024), (255, 255, 255)))
    names = {d.cls_name for d in res.all_detections}
    assert {"plot_panel", "legend_box", "legend_swatch"}.issubset(names)


def test_pmc_miner_percent_scale_and_truncated_y_ticks() -> None:
    """pmc_miner scales steps_data to 0..100 when y_scale=='percent' and preserves extracted truncated y_ticks."""
    calib = AxisCalibration(0.1, -10.0, -0.3, 115.0, 0.0, 0.0, "percent", 3, 3)
    ext = VectorKMExtraction(
        is_vector_km=True,
        confidence=0.98,
        curve_type="survival",
        calibration=calib,
        plot_panel=BBox(x1=100.0, y1=50.0, x2=400.0, y2=250.0),
        x_ticks_obs=[TickObservation(100.0, "0", 0.0), TickObservation(400.0, "30", 30.0)],
        y_ticks_obs=[TickObservation(50.0, "100", 100.0), TickObservation(250.0, "40", 40.0)],
        arms=[
            VectorArmResult(
                arm_index=0, label="Arm A", color_hex="#1f77b4", dashes="solid",
                times=np.array([0.0, 15.0, 30.0]),
                survivals=np.array([1.0, 0.80, 0.65]),
                censoring_times=np.array([]),
                n_segments=8,
            )
        ],
    )
    meta = _extraction_to_metadata(ext, "trunc_pct", 600, 400, 1.0, 1.0, 0.0, 0.0)
    assert meta.arms[0].steps_data[0][1] == 100.0
    assert abs(meta.arms[0].steps_data[-1][1] - 65.0) < 1e-6
    y_vals = sorted(t.value for t in meta.y_ticks)
    assert y_vals == [40.0, 100.0]
    assert meta.y_limits == (40.0, 100.0)


def test_cli_parity_and_external_validation_harness(tmp_path: Path) -> None:
    """Verify CLI flags (--crop, --landmarks, --curve-type, --no-censoring-ticks) and kmdigitize-eval harness."""
    assert _parse_crop_arg("0.1,0.2,0.9,0.8") == (0.1, 0.2, 0.9, 0.8)
    assert _parse_landmarks_arg("12, 24; 36") == [12.0, 24.0, 36.0]

    # Create a clean synthetic vector KM PDF with steps strictly between landmark evaluation points (12, 24)
    pdf_path = tmp_path / "trial_vec.pdf"
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.step([0, 8, 18, 30, 36], [1.0, 0.85, 0.70, 0.55, 0.55], where="post", color="#1f77b4", lw=1.8)
    ax.step([0, 8, 18, 30, 36], [1.0, 0.70, 0.45, 0.25, 0.25], where="post", color="#d62728", lw=1.8)
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([0, 12, 24, 36])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)

    cli_out = tmp_path / "cli_out"
    cli_main(
        [
            str(pdf_path),
            "--out-dir", str(cli_out),
            "--curve-type", "survival",
            "--landmarks", "12,24",
            "--no-censoring-ticks",
        ]
    )
    summary_js = json.loads((cli_out / "summary.json").read_text(encoding="utf-8"))
    assert summary_js["source_kind"] == "vector_pdf"
    assert len(summary_js["direct_curve_summaries"]) == 2
    assert set(summary_js["direct_curve_summaries"][0]["landmarks"].keys()) == {"12", "24"}

    # Template writer + external validation harness (both auto & saved_pred modes)
    tpl_path = tmp_path / "template.json"
    write_manifest_template(tpl_path)
    assert "figures" in json.loads(tpl_path.read_text(encoding="utf-8"))

    manifest_path = tmp_path / "ground_truth.json"
    manifest_path.write_text(
        json.dumps(
            {
                "figures": [
                    {
                        "id": "trial_vec",
                        "image": "trial_vec.pdf",
                        "curve_type": "survival",
                        "n_arms": 2,
                        "arms": [
                            {"label": "Arm 1", "landmarks": {"12": 0.85, "24": 0.70}},
                            {"label": "Arm 2", "landmarks": {"12": 0.70, "24": 0.45}},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    eval_out = tmp_path / "eval_auto"
    rows, agg = run_benchmark(manifest_path, eval_out)
    assert len(rows) == 1 and rows[0].arm_count_exact is True
    assert rows[0].direct_landmark_mae is not None and rows[0].direct_landmark_mae < 0.01
    assert agg["arm_count_exact_rate"] == 1.0
    assert (eval_out / "benchmark_per_figure.csv").exists()
    assert (eval_out / "benchmark_summary.json").exists()
    assert (eval_out / "benchmark_report.md").exists()

    # Check HR orientation reversal in evaluate_summary_payload when ref_arm_label is the comparator
    m_hr = evaluate_summary_payload(
        fig_spec={"id": "hr_test", "n_arms": 2, "published_hr": 0.50, "ref_arm_label": "Placebo"},
        summary={
            "source_kind": "raster_ml",
            "direct_curve_summaries": [{"arm_label": "Drug"}, {"arm_label": "Placebo"}],
            "pairwise_comparisons": [
                {"ref_arm_label": "Drug", "comp_arm_label": "Placebo", "hazard_ratio": 2.0}
            ],
        },
    )
    assert m_hr.pred_hr is not None and abs(m_hr.pred_hr - 0.50) < 1e-6
    assert m_hr.hr_rel_err_pct is not None and m_hr.hr_rel_err_pct < 1e-4
