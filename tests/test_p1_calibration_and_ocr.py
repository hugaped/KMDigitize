"""Unit tests for P1 Stage 1-2 axis calibration, spine rescue, OCR pairing, and per-N y_scale fixes."""

from __future__ import annotations

import numpy as np

from kmdigitize.ml.onnx_runners import LayoutDetection, pack_stage1_detections
from kmdigitize.ml.stage2_ocr.calibration import (
    TickObservation,
    calibrate_axes,
    detect_y_scale_from_title,
    parse_tick_number,
    y_scale_divisor,
)
from kmdigitize.ml.stage2_ocr.risk_table import OCRToken
from kmdigitize.ml.stage2_ocr.spine_refiner import detect_axis_spines, detect_spine_ticks
from kmdigitize.pipeline import _pair_ticks_with_ocr
from kmdigitize.reconstruction.guyot import _prepare_curve
from kmdigitize.schema import BBox


def test_pack_stage1_rescues_collinear_ticks_from_oversized_panel_and_ignores_inset() -> None:
    """Oversized plot_panel swallowing risk table/Y-axis must not drop coherent YOLO ticks."""
    dets = [
        # Oversized plot_panel covering almost the whole 800x600 image (swallowed Y-axis & risk table!)
        LayoutDetection(cls_id=0, cls_name="plot_panel", box=BBox(x1=0.0, y1=20.0, x2=780.0, y2=590.0), confidence=0.95),
        # True main X-ticks along y=400 (more than 0.18 * 570 = 103 px above panel.y2=590!)
        *[
            LayoutDetection(cls_id=5, cls_name="x_tick_spine", box=BBox(x1=x - 4, y1=396.0, x2=x + 4, y2=404.0), confidence=0.85)
            for x in (120.0, 260.0, 400.0, 540.0, 680.0)
        ],
        # Spurious zoomed-inset X-ticks higher up at y=280 (smaller cluster, higher y)
        *[
            LayoutDetection(cls_id=5, cls_name="x_tick_spine", box=BBox(x1=x - 4, y1=276.0, x2=x + 4, y2=284.0), confidence=0.70)
            for x in (300.0, 450.0, 600.0)
        ],
        # True main Y-ticks along x=160 (> 0.18 * 780 = 140 px right of panel.x1=0!)
        *[
            LayoutDetection(cls_id=6, cls_name="y_tick_spine", box=BBox(x1=156.0, y1=y - 4, x2=164.0, y2=y + 4), confidence=0.85)
            for y in (80.0, 160.0, 240.0, 320.0, 400.0)
        ],
    ]
    res = pack_stage1_detections(dets, orig_w=800, orig_h=600)
    assert len(res.x_tick_spines) == 5
    assert len(res.y_tick_spines) == 5
    assert abs(res.plot_panel.y2 - 400.0) < 2.0
    assert abs(res.plot_panel.x1 - 160.0) < 2.0


def test_detect_axis_spines_interior_rescue_and_morph_ticks() -> None:
    """Inward interior L-junction search rescues spines inside oversized panel and detects tick notches."""
    img = np.full((500, 640, 3), 255, dtype=np.uint8)
    # Draw solid black L-shaped axes at y_spine_x=115, x_spine_y=340 spanning x=[115..595], y=[40..340]
    img[40:342, 114:117] = 0
    img[339:342, 114:596] = 0
    # Draw 5 outward X-ticks and 5 outward Y-ticks (5 px long, 2 px wide)
    true_xs = [115, 235, 355, 475, 595]
    true_ys = [40, 115, 190, 265, 340]
    for tx in true_xs:
        img[342:348, tx - 1 : tx + 1] = 0
    for ty in true_ys:
        img[ty - 1 : ty + 1, 108:114] = 0

    oversized_panel = BBox(x1=0.0, y1=25.0, x2=620.0, y2=490.0)
    spine = detect_axis_spines(img, oversized_panel)
    assert abs(spine.y_spine_x - 115.0) < 1.5
    assert abs(spine.x_spine_y - 340.0) < 1.5
    assert spine.x_spine_conf >= 0.40 and spine.y_spine_conf >= 0.40
    assert spine.panel_box is not None
    assert abs(spine.panel_box.x1 - 115.0) < 1.5
    assert abs(spine.panel_box.y2 - 340.0) < 1.5

    mx = detect_spine_ticks(img, spine, axis="x", panel_box=spine.panel_box)
    my = detect_spine_ticks(img, spine, axis="y", panel_box=spine.panel_box)
    assert len(mx) == 5 and max(abs(a - b) for a, b in zip(mx, true_xs)) < 1.5
    assert len(my) == 5 and max(abs(a - b) for a, b in zip(my, true_ys)) < 1.5


def test_pair_ticks_with_ocr_capped_cost_no_off_by_one_shift() -> None:
    """One unmatched end tick must not shift all valid interior OCR matches out of range."""
    ref_y = [144.3, 211.5, 278.6, 345.6]
    tokens = [
        OCRToken("100", BBox(x1=50, y1=6, x2=80, y2=18)),
        OCRToken("80", BBox(x1=50, y1=72, x2=80, y2=85)),
        OCRToken("60", BBox(x1=50, y1=140, x2=80, y2=152)),
        OCRToken("40", BBox(x1=50, y1=206, x2=80, y2=219)),
        OCRToken("20", BBox(x1=50, y1=274, x2=80, y2=286)),
    ]
    paired = _pair_ticks_with_ocr(ref_y, tokens, axis="y", max_pair_dist_px=45.0)
    assert len(paired) == 3
    assert [o.parsed_value for o in paired] == [60.0, 40.0, 20.0]


def test_middle_dot_parsing_and_per_n_y_scale_propagation() -> None:
    """Verify middle-dot tick artifacts and 'per 1,000' / 'per 100,000' Y-scale normalization."""
    assert parse_tick_number("60 ·") == (60.0, False)
    assert parse_tick_number("40 •") == (40.0, False)
    assert parse_tick_number("20 -") == (20.0, False)

    assert detect_y_scale_from_title("Cumulative Incidence of Fracture per 1,000 Women") == "per_1000"
    assert detect_y_scale_from_title("Cumulative Incidence per 1,o00 Women") == "per_1000"
    assert detect_y_scale_from_title("Events per l,oo0 person-years") == "per_1000"
    assert detect_y_scale_from_title("Events / 10000 person-years") == "per_10000"
    assert detect_y_scale_from_title("Incidence per 100,000 patients") == "per_100000"
    assert detect_y_scale_from_title("Percent with fracture (%)") is None

    assert y_scale_divisor("proportion") == 1.0
    assert y_scale_divisor("percent") == 100.0
    assert y_scale_divisor("per_1000") == 1000.0
    assert y_scale_divisor("per_100000") == 100000.0

    _, s_norm = _prepare_curve(
        np.array([0.0, 3.0, 6.0]),
        np.array([0.0, 50.0, 106.9]),
        curve_type="cuminc",
        y_scale="per_1000",
    )
    assert abs(float(s_norm[-1]) - (1.0 - 0.1069)) < 1e-6


def test_ransac_low_inlier_support_warning_and_span_tiebreak() -> None:
    """When only 2 of >=4 ticks agree, calibrate_axes must emit a low-inlier review warning."""
    x_obs = [
        TickObservation(px=100.0, raw_text="0", parsed_value=0.0),
        TickObservation(px=200.0, raw_text="99", parsed_value=99.0),  # non-collinear garbage
        TickObservation(px=300.0, raw_text="3", parsed_value=3.0),    # non-collinear garbage
        TickObservation(px=500.0, raw_text="24", parsed_value=24.0),  # widest valid pair (0..24)
    ]
    y_obs = [
        TickObservation(px=400.0, raw_text="0", parsed_value=0.0),
        TickObservation(px=250.0, raw_text="50", parsed_value=50.0),
        TickObservation(px=100.0, raw_text="100", parsed_value=100.0),
    ]
    cal = calibrate_axes(x_obs, y_obs)
    assert cal.x_inliers == 2
    assert any("Low x-axis RANSAC inlier support" in w for w in cal.warnings)
    # Wider span pair (100->0, 500->24) should win 2-inlier tie over narrow (100->0, 200->99)!
    t_mid, _ = cal.px_to_data(300.0, 250.0)
    assert abs(float(t_mid) - 12.0) < 0.2


def test_detect_axis_spines_ignores_bottom_border_flush_line() -> None:
    """When oversized plot_panel touches image bottom with a dark border line (<18 px from edge),
    interior L-junction rescue must still locate the true X-spine higher inside the panel.
    """
    img = np.full((500, 640, 3), 255, dtype=np.uint8)
    # True L-shaped axes at x=110, y=350
    img[40:352, 109:112] = 0
    img[349:352, 109:590] = 0
    # Dark bottom border/table rule right at bottom of image (y=490, only 10 px from h=500!)
    img[489:492, 40:600] = 0

    oversized_panel = BBox(x1=108.0, y1=30.0, x2=600.0, y2=498.0)
    spine = detect_axis_spines(img, oversized_panel)
    assert abs(spine.x_spine_y - 350.0) < 2.0
    assert spine.panel_box is not None and abs(spine.panel_box.y2 - 350.0) < 2.0


def test_prepare_cell_canvas_strips_top_edge_outward_tick_band() -> None:
    """OfflineOCR._prepare_cell_canvas(strip_edge_band='top') isolates the number band below a top-edge tick stroke."""
    from PIL import Image
    from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR

    arr = np.full((44, 60, 3), 255, dtype=np.uint8)
    # Top-edge outward tick stroke at y=0..8, x=28..32
    arr[0:9, 28:32] = 0
    # Clean number block below at y=22..35, x=18..42 (height=14 px)
    arr[22:36, 18:42] = 0

    ocr = OfflineOCR()
    canvas_stripped = ocr._prepare_cell_canvas(
        Image.fromarray(arr), BBox(x1=0, y1=0, x2=60, y2=44), target_text_h=28, strip_edge_band="top"
    )
    canvas_raw = ocr._prepare_cell_canvas(
        Image.fromarray(arr), BBox(x1=0, y1=0, x2=60, y2=44), target_text_h=28, strip_edge_band=None
    )
    assert canvas_stripped is not None and canvas_raw is not None
    # Stripped canvas upscaled pure 14px text band to ~28px -> wider aspect ratio than full 36px raw crop!
    ratio_stripped = canvas_stripped.shape[1] / float(canvas_stripped.shape[0])
    ratio_raw = canvas_raw.shape[1] / float(canvas_raw.shape[0])
    assert ratio_stripped > ratio_raw * 1.25


def test_prepare_cell_canvas_right_strip_preserves_digit_and_allows_long_titles() -> None:
    """Right-edge stripping must remove thin horizontal tick notches without clipping full-height rightmost digits,
    and long axis title lines must not be discarded as ultra-flat horizontal rules.
    """
    from PIL import Image
    from kmdigitize.ml.stage2_ocr.ocr_backend import OfflineOCR

    ocr = OfflineOCR()

    # Case 1: two full-height digits ('8' at x=10..22, '0' at x=28..40 touching right edge) -> MUST keep '0'!
    arr_digits = np.full((36, 42, 3), 255, dtype=np.uint8)
    arr_digits[8:26, 10:22] = 0
    arr_digits[8:26, 28:41] = 0
    c_digits = ocr._prepare_cell_canvas(
        Image.fromarray(arr_digits), BBox(x1=0, y1=0, x2=42, y2=36), target_text_h=36, strip_edge_band="right"
    )
    c_digits_raw = ocr._prepare_cell_canvas(
        Image.fromarray(arr_digits), BBox(x1=0, y1=0, x2=42, y2=36), target_text_h=36, strip_edge_band=None
    )
    assert c_digits is not None and c_digits_raw is not None
    assert abs(c_digits.shape[1] - c_digits_raw.shape[1]) <= 2

    # Case 2: thin 2px horizontal outward tick stroke at right edge (x=34..42, y=16..18) -> MUST strip!
    arr_tick = np.full((36, 42, 3), 255, dtype=np.uint8)
    arr_tick[8:26, 10:24] = 0
    arr_tick[16:18, 34:42] = 0
    c_tick_stripped = ocr._prepare_cell_canvas(
        Image.fromarray(arr_tick), BBox(x1=0, y1=0, x2=42, y2=36), target_text_h=36, strip_edge_band="right"
    )
    c_tick_raw = ocr._prepare_cell_canvas(
        Image.fromarray(arr_tick), BBox(x1=0, y1=0, x2=42, y2=36), target_text_h=36, strip_edge_band=None
    )
    assert c_tick_stripped is not None and c_tick_raw is not None
    assert c_tick_stripped.shape[1] < c_tick_raw.shape[1] - 8

    # Case 3: long 22px x 380px title sentence passes, while 2px x 380px flat rule is rejected
    arr_title = np.full((40, 420, 3), 255, dtype=np.uint8)
    arr_title[9:31, 20:400] = 0
    assert ocr._prepare_cell_canvas(
        Image.fromarray(arr_title), BBox(x1=0, y1=0, x2=420, y2=40), max_width=960
    ) is not None

    arr_rule = np.full((40, 420, 3), 255, dtype=np.uint8)
    arr_rule[19:21, 20:400] = 0
    assert ocr._prepare_cell_canvas(
        Image.fromarray(arr_rule), BBox(x1=0, y1=0, x2=420, y2=40), max_width=960
    ) is None


def test_detect_axis_spines_rescues_past_vertical_y_title_text() -> None:
    """Broken vertical Y-axis title letters (high density, short contiguous runs) near panel.x1
    must trigger inward rescue to the genuine solid Y-spine line inside the panel.
    """
    img = np.full((500, 640, 3), 255, dtype=np.uint8)
    # Broken vertical title characters at x=28..31 (4px tall dashes separated by 5px gaps -> ~44% density, run ~0.01!)
    for yy in range(80, 380, 9):
        img[yy : yy + 4, 28:32] = 0
    # True solid L-shaped axes at y_spine_x=110, x_spine_y=390
    img[40:392, 109:112] = 0
    img[389:392, 109:590] = 0

    oversized_panel = BBox(x1=20.0, y1=30.0, x2=600.0, y2=392.0)
    spine = detect_axis_spines(img, oversized_panel)
    assert abs(spine.y_spine_x - 110.0) < 2.0
    assert spine.panel_box is not None and abs(spine.panel_box.x1 - 110.0) < 2.0


def test_rare_event_percent_y_scale_above_1_05() -> None:
    """Rare-event cumulative incidence axes like 0.0..1.4% (without '%' suffix) must calibrate as 'percent'."""
    x_obs = [
        TickObservation(px=100.0, raw_text="0", parsed_value=0.0),
        TickObservation(px=300.0, raw_text="18", parsed_value=18.0),
        TickObservation(px=500.0, raw_text="36", parsed_value=36.0),
    ]
    y_obs = [
        TickObservation(px=400.0, raw_text="0.0", parsed_value=0.0),
        TickObservation(px=300.0, raw_text="0.5", parsed_value=0.5),
        TickObservation(px=200.0, raw_text="1.0", parsed_value=1.0),
        TickObservation(px=120.0, raw_text="1.4", parsed_value=1.4),
    ]
    cal = calibrate_axes(x_obs, y_obs)
    assert cal.y_scale == "percent"
    # True [0, 1.0] proportion axis must remain 'proportion'
    y_prop = [
        TickObservation(px=400.0, raw_text="0.0", parsed_value=0.0),
        TickObservation(px=250.0, raw_text="0.5", parsed_value=0.5),
        TickObservation(px=100.0, raw_text="1.0", parsed_value=1.0),
    ]
    assert calibrate_axes(x_obs, y_prop).y_scale == "proportion"


