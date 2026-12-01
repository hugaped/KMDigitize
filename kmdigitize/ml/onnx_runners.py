"""100% offline CPU ONNX Runtime inference wrappers for Stage 1 (YOLOv8m) and Stage 3 (ConvNeXt-FPN).

Zero PyTorch or cloud dependencies required at inference time — only NumPy, Pillow, and onnxruntime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, Sequence

import numpy as np
from PIL import Image

from kmdigitize.ml.export_onnx import STAGE3_OUTPUT_NAMES
from kmdigitize.ml.stage1_layout.dataset import LAYOUT_CLASSES
from kmdigitize.ml.stage3_curves.dataset import _anisotropic_crop, render_censor_targets
from kmdigitize.schema import BBox


@dataclass
class LayoutDetection:
    """Single Stage 1 YOLO bounding-box detection in full-image pixel coordinates."""

    cls_id: int
    cls_name: str
    box: BBox
    confidence: float


@dataclass
class Stage1LayoutResult:
    """Structured Stage 1 layout and tick-spine detections."""

    plot_panel: BBox
    x_axis_region: Optional[BBox] = None
    y_axis_region: Optional[BBox] = None
    legend_box: Optional[BBox] = None
    legend_swatches: list[BBox] = field(default_factory=list)
    risk_table_box: Optional[BBox] = None
    inset_boxes: list[BBox] = field(default_factory=list)
    x_tick_spines: list[tuple[float, float]] = field(default_factory=list)  # (cx, cy)
    y_tick_spines: list[tuple[float, float]] = field(default_factory=list)  # (cx, cy)
    all_detections: list[LayoutDetection] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class LayoutDetectorBackend(Protocol):
    """Protocol for Stage 1 layout detector (real ONNX runner or test stub)."""

    def detect(self, image: Image.Image) -> Stage1LayoutResult: ...


class CurveExtractorBackend(Protocol):
    """Protocol for Stage 3 curve & censoring extractor (real ONNX runner or test stub)."""

    img_width: int
    img_height: int

    def run(
        self,
        panel_rgb: np.ndarray,
        swatch_rgb: Optional[np.ndarray] = None,
        seed_xy: Optional[tuple[float, float]] = None,
    ) -> dict[str, np.ndarray]: ...


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-x_c))).astype(np.float32)


def _softmax_axis0(x: np.ndarray) -> np.ndarray:
    x_f = x.astype(np.float64)
    x_shift = x_f - np.max(x_f, axis=0, keepdims=True)
    ex = np.exp(x_shift)
    return (ex / np.maximum(np.sum(ex, axis=0, keepdims=True), 1e-12)).astype(np.float32)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Pure-NumPy greedy Non-Maximum Suppression on (N, 4) xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(areas[i] + areas[rest] - inter, 1e-8)
        iou = inter / union
        order = rest[iou <= iou_thresh]
    return keep


def _letterbox_image(img: Image.Image, target_size: int = 1024) -> tuple[np.ndarray, float, float, float]:
    """Ultralytics-compatible aspect-preserving letterbox resize to (target_size, target_size)."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = rgb.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)

    pad_x = (target_size - new_w) * 0.5
    pad_y = (target_size - new_h) * 0.5
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))

    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    canvas.paste(resized, (left, top))
    arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return arr[None], scale, float(left), float(top)


class Stage1OnnxDetector:
    """Offline ONNX Runtime CPU detector for Stage 1 YOLOv8m layout + tick-spine localization."""

    def __init__(
        self,
        onnx_path: Path,
        imgsz: int = 1024,
        conf_thresh: float = 0.25,
        tick_conf_thresh: float = 0.20,
        iou_thresh: float = 0.45,
        num_threads: Optional[int] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.tick_conf_thresh = float(tick_conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.num_threads = num_threads
        self._sess = None
        self._input_name: str = "images"

    def _lazy_init(self) -> None:
        if self._sess is not None:
            return
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Stage 1 ONNX model not found: {self.onnx_path}")
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for offline ML inference. Install with `pip install onnxruntime`."
            ) from exc

        opts = ort.SessionOptions()
        if self.num_threads is not None:
            opts.intra_op_num_threads = int(self.num_threads)
        self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        self._input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
            self.imgsz = int(inp.shape[2])

    def detect(self, image: Image.Image) -> Stage1LayoutResult:
        self._lazy_init()
        orig_w, orig_h = image.size
        inp_tensor, scale, pad_l, pad_t = _letterbox_image(image, target_size=self.imgsz)
        raw = self._sess.run(None, {self._input_name: inp_tensor})[0]  # type: ignore[union-attr]

        # Standard Ultralytics YOLOv8 ONNX output: (1, 4 + C, N) -> transpose to (N, 4 + C)
        pred = np.asarray(raw, dtype=np.float32)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] == 4 + len(LAYOUT_CLASSES) and pred.shape[1] != 4 + len(LAYOUT_CLASSES):
            pred = pred.T

        boxes_cxcywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        max_confs = np.max(cls_scores, axis=1)

        min_thr = min(self.conf_thresh, self.tick_conf_thresh)
        keep_mask = max_confs >= min_thr
        boxes_cxcywh = boxes_cxcywh[keep_mask]
        cls_scores = cls_scores[keep_mask]

        # Convert cx,cy,w,h (letterbox coords) -> x1,y1,x2,y2 (original image coords)
        x1 = (boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2] - pad_l) / scale
        y1 = (boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3] - pad_t) / scale
        x2 = (boxes_cxcywh[:, 0] + 0.5 * boxes_cxcywh[:, 2] - pad_l) / scale
        y2 = (boxes_cxcywh[:, 1] + 0.5 * boxes_cxcywh[:, 3] - pad_t) / scale
        boxes_xyxy = np.stack(
            [
                np.clip(x1, 0.0, float(orig_w)),
                np.clip(y1, 0.0, float(orig_h)),
                np.clip(x2, 0.0, float(orig_w)),
                np.clip(y2, 0.0, float(orig_h)),
            ],
            axis=1,
        )

        # Standard YOLOv8 multi-label thresholding per class (allows overlapping legend_swatch / legend_box, etc.)
        detections: list[LayoutDetection] = []
        for cid in range(len(LAYOUT_CLASSES)):
            cname = LAYOUT_CLASSES[cid]
            thr = self.tick_conf_thresh if cid in (7, 8) else self.conf_thresh
            c_all_scores = cls_scores[:, cid]
            cmask = c_all_scores >= thr
            if not np.any(cmask):
                continue
            c_boxes = boxes_xyxy[cmask]
            c_scores = c_all_scores[cmask]
            keep = _nms_xyxy(c_boxes, c_scores, iou_thresh=self.iou_thresh)
            for k in keep:
                b = c_boxes[k]
                detections.append(
                    LayoutDetection(
                        cls_id=cid,
                        cls_name=cname,
                        box=BBox(x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])),
                        confidence=float(c_scores[k]),
                    )
                )

        return pack_stage1_detections(detections, orig_w=orig_w, orig_h=orig_h)


def pack_stage1_detections(
    detections: list[LayoutDetection], orig_w: int, orig_h: int
) -> Stage1LayoutResult:
    """Organize flat Stage 1 detections into a panel-scoped ``Stage1LayoutResult``."""
    warnings: list[str] = []

    panels = [d for d in detections if d.cls_name == "plot_panel"]
    if len(panels) > 1:
        warnings.append(
            f"Detected {len(panels)} plot panels — digitizing the highest-confidence panel; "
            "pass crop_box_frac to select another panel."
        )
    if panels:
        panel = max(panels, key=lambda d: d.confidence).box
    else:
        warnings.append("Stage 1 did not detect plot_panel — using conservative central fallback box.")
        panel = BBox(x1=0.12 * orig_w, y1=0.08 * orig_h, x2=0.95 * orig_w, y2=0.72 * orig_h)

    pw = max(panel.width, 1.0)
    ph = max(panel.height, 1.0)
    multi_panel = len(panels) > 1

    def _x_overlap_frac(b: BBox) -> float:
        ov = max(0.0, min(b.x2, panel.x2) - max(b.x1, panel.x1))
        return ov / max(min(b.width, pw), 1.0)

    def _y_overlap_frac(b: BBox) -> float:
        ov = max(0.0, min(b.y2, panel.y2) - max(b.y1, panel.y1))
        return ov / max(min(b.height, ph), 1.0)

    def _best_for_panel(cls_name: str) -> Optional[BBox]:
        cands = [d for d in detections if d.cls_name == cls_name]
        if not cands:
            return None
        if not multi_panel and len(cands) == 1:
            return cands[0].box

        scored: list[tuple[float, LayoutDetection]] = []
        for d in cands:
            b = d.box
            bx = 0.5 * (b.x1 + b.x2)
            by = 0.5 * (b.y1 + b.y2)
            if cls_name == "x_axis_region":
                if _x_overlap_frac(b) < 0.25 or by < panel.y1 or by > panel.y2 + max(90.0, 0.45 * ph):
                    continue
                dist = abs(by - panel.y2) / ph
                scored.append((_x_overlap_frac(b) - 0.8 * dist + 0.3 * d.confidence, d))
            elif cls_name == "y_axis_region":
                if _y_overlap_frac(b) < 0.25 or bx > panel.x2 or bx < panel.x1 - max(140.0, 0.45 * pw):
                    continue
                dist = abs(bx - panel.x1) / pw
                scored.append((_y_overlap_frac(b) - 0.8 * dist + 0.3 * d.confidence, d))
            elif cls_name == "risk_table_box":
                if _x_overlap_frac(b) < 0.20 or b.y2 < panel.y1 + 0.4 * ph or b.y1 > panel.y2 + max(180.0, 0.85 * ph):
                    continue
                dist = max(0.0, b.y1 - panel.y2) / ph
                scored.append((_x_overlap_frac(b) - 0.7 * dist + 0.3 * d.confidence, d))
            elif cls_name == "legend_box":
                if bx < panel.x1 - 0.40 * pw or bx > panel.x2 + 0.65 * pw or by < panel.y1 - 0.45 * ph or by > panel.y2 + 0.45 * ph:
                    continue
                scored.append((d.confidence, d))
            else:
                scored.append((d.confidence, d))

        if scored:
            return max(scored, key=lambda pair: pair[0])[1].box
        if multi_panel:
            return None
        return max(cands, key=lambda d: d.confidence).box

    x_axis_box = _best_for_panel("x_axis_region")
    y_axis_box = _best_for_panel("y_axis_region")
    legend_box = _best_for_panel("legend_box")
    risk_table_box = _best_for_panel("risk_table_box")

    # Scope swatches, insets, and tick spines to the selected plot_panel
    swatches = [
        d.box
        for d in sorted((d for d in detections if d.cls_name == "legend_swatch"), key=lambda d: (d.box.y1, d.box.x1))
        if (
            not multi_panel
            or (
                panel.x1 - 0.40 * pw <= 0.5 * (d.box.x1 + d.box.x2) <= panel.x2 + 0.65 * pw
                and panel.y1 - 0.45 * ph <= 0.5 * (d.box.y1 + d.box.y2) <= panel.y2 + 0.45 * ph
            )
        )
    ]
    insets = [
        d.box
        for d in detections
        if d.cls_name == "inset_clutter"
        and (
            not multi_panel
            or (
                d.box.x2 >= panel.x1 - 10.0
                and d.box.x1 <= panel.x2 + 10.0
                and d.box.y2 >= panel.y1 - 10.0
                and d.box.y1 <= panel.y2 + 10.0
            )
        )
    ]

    x_tol_y = max(35.0, 0.18 * ph)
    y_tol_x = max(35.0, 0.18 * pw)
    x_ticks = sorted(
        [
            (0.5 * (d.box.x1 + d.box.x2), 0.5 * (d.box.y1 + d.box.y2))
            for d in detections
            if d.cls_name == "x_tick_spine"
            and (panel.x1 - 28.0 <= 0.5 * (d.box.x1 + d.box.x2) <= panel.x2 + 28.0)
            and abs(0.5 * (d.box.y1 + d.box.y2) - panel.y2) <= x_tol_y
        ],
        key=lambda p: p[0],
    )
    y_ticks = sorted(
        [
            (0.5 * (d.box.x1 + d.box.x2), 0.5 * (d.box.y1 + d.box.y2))
            for d in detections
            if d.cls_name == "y_tick_spine"
            and (panel.y1 - 28.0 <= 0.5 * (d.box.y1 + d.box.y2) <= panel.y2 + 28.0)
            and abs(0.5 * (d.box.x1 + d.box.x2) - panel.x1) <= y_tol_x
        ],
        key=lambda p: p[1],
    )

    # Rescue valid collinear YOLO tick detections when an oversized plot_panel swallowed
    # the risk table (panel.y2 too low) or left Y-axis margin (panel.x1 too far left).
    def _dominant_collinear_cluster(
        pts: list[tuple[float, float]],
        ortho_idx: int,
        axis_idx: int,
        band_tol: float,
        prefer_max_ortho: bool,
    ) -> list[tuple[float, float]]:
        if len(pts) < 2:
            return []
        best_cluster: list[tuple[float, float]] = []
        best_key: tuple[int, float, float] = (0, 0.0, 0.0)
        for p in pts:
            ref_o = p[ortho_idx]
            grp = [q for q in pts if abs(q[ortho_idx] - ref_o) <= band_tol]
            if len(grp) < 2:
                continue
            span = max(q[axis_idx] for q in grp) - min(q[axis_idx] for q in grp)
            if span < 12.0:
                continue
            med_o = float(np.median([q[ortho_idx] for q in grp]))
            # Prefer larger count, wider span, and main-panel position (bottommost X / leftmost Y vs zoomed insets)
            pos_pref = med_o if prefer_max_ortho else -med_o
            key = (len(grp), round(span / 40.0), pos_pref)
            if key > best_key:
                best_key = key
                best_cluster = grp
        return sorted(best_cluster, key=lambda q: q[axis_idx])

    if len(x_ticks) < 2:
        raw_x_cands = [
            (0.5 * (d.box.x1 + d.box.x2), 0.5 * (d.box.y1 + d.box.y2))
            for d in detections
            if d.cls_name == "x_tick_spine"
            and (panel.x1 - 35.0 <= 0.5 * (d.box.x1 + d.box.x2) <= panel.x2 + 35.0)
            and (panel.y1 + 0.30 * ph <= 0.5 * (d.box.y1 + d.box.y2) <= float(orig_h))
        ]
        rescued_x = _dominant_collinear_cluster(
            raw_x_cands,
            ortho_idx=1,
            axis_idx=0,
            band_tol=max(14.0, 0.03 * float(orig_h)),
            prefer_max_ortho=True,
        )
        if len(rescued_x) >= 2:
            x_ticks = rescued_x
            med_xy = float(np.median([p[1] for p in rescued_x]))
            if panel.y1 + 0.25 * ph <= med_xy < panel.y2 - 18.0:
                panel = BBox(x1=panel.x1, y1=panel.y1, x2=panel.x2, y2=med_xy)
                ph = max(panel.height, 1.0)
                warnings.append(
                    f"Tightened oversized plot_panel bottom edge to rescued x-tick line (y={med_xy:.1f})."
                )

    if len(y_ticks) < 2:
        raw_y_cands = [
            (0.5 * (d.box.x1 + d.box.x2), 0.5 * (d.box.y1 + d.box.y2))
            for d in detections
            if d.cls_name == "y_tick_spine"
            and (panel.y1 - 35.0 <= 0.5 * (d.box.y1 + d.box.y2) <= panel.y2 + 35.0)
            and (0.0 <= 0.5 * (d.box.x1 + d.box.x2) <= panel.x1 + 0.45 * pw)
        ]
        rescued_y = _dominant_collinear_cluster(
            raw_y_cands,
            ortho_idx=0,
            axis_idx=1,
            band_tol=max(14.0, 0.03 * float(orig_w)),
            prefer_max_ortho=False,
        )
        if len(rescued_y) >= 2:
            y_ticks = rescued_y
            med_yx = float(np.median([p[0] for p in rescued_y]))
            if panel.x1 + 18.0 < med_yx <= panel.x2 - 0.25 * pw:
                panel = BBox(x1=med_yx, y1=panel.y1, x2=panel.x2, y2=panel.y2)
                pw = max(panel.width, 1.0)
                warnings.append(
                    f"Tightened oversized plot_panel left edge to rescued y-tick line (x={med_yx:.1f})."
                )

    return Stage1LayoutResult(
        plot_panel=panel,
        x_axis_region=x_axis_box,
        y_axis_region=y_axis_box,
        legend_box=legend_box,
        legend_swatches=swatches,
        risk_table_box=risk_table_box,
        inset_boxes=insets,
        x_tick_spines=x_ticks,
        y_tick_spines=y_ticks,
        all_detections=detections,
        warnings=warnings,
    )


class Stage3OnnxExtractor:
    """Offline FP32 ONNX Runtime CPU runner for Stage 3 anisotropic 1024x512 curve & censoring extractor."""

    def __init__(
        self,
        onnx_path: Path,
        img_width: int = 1024,
        img_height: int = 512,
        swatch_size: tuple[int, int] = (32, 64),
        num_threads: Optional[int] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.swatch_h, self.swatch_w = swatch_size
        self.num_threads = num_threads
        self._sess = None

    def _lazy_init(self) -> None:
        if self._sess is not None:
            return
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Stage 3 ONNX model not found: {self.onnx_path}")
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for offline ML inference. Install with `pip install onnxruntime`."
            ) from exc

        opts = ort.SessionOptions()
        if self.num_threads is not None:
            opts.intra_op_num_threads = int(self.num_threads)
        self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self.img_height = int(inp.shape[2])
            self.img_width = int(inp.shape[3])

    def run(
        self,
        panel_rgb: np.ndarray,
        swatch_rgb: Optional[np.ndarray] = None,
        seed_xy: Optional[tuple[float, float]] = None,
    ) -> dict[str, np.ndarray]:
        """Run one forward pass (Pass-1 when both swatch_rgb & seed_xy are None; Pass-2 otherwise).

        Args:
            panel_rgb: Panel RGB array ``(H_p, W_p, 3)`` uint8/float (automatically resized to model HxW).
            swatch_rgb: Optional legend swatch RGB array ``(H_s, W_s, 3)``.
            seed_xy: Optional ``(x_dec, y_dec)`` spatial seed in model ``(img_width, img_height)`` space.
        """
        self._lazy_init()
        p_img = Image.fromarray(np.asarray(panel_rgb, dtype=np.uint8)).convert("RGB")
        if p_img.size != (self.img_width, self.img_height):
            p_img = p_img.resize((self.img_width, self.img_height), resample=Image.Resampling.BILINEAR)
        p_arr = np.asarray(p_img, dtype=np.float32).transpose(2, 0, 1) / 255.0

        seed_map = np.zeros((1, self.img_height, self.img_width), dtype=np.float32)
        if seed_xy is not None:
            sm, _ = render_censor_targets([(float(seed_xy[0]), float(seed_xy[1]), 1)], self.img_width, self.img_height, sigma=5.0)
            seed_map[0] = sm
        panel_input = np.concatenate([p_arr, seed_map], axis=0)[None]  # (1, 4, H, W)

        if swatch_rgb is not None:
            s_img = Image.fromarray(np.asarray(swatch_rgb, dtype=np.uint8)).convert("RGB")
            s_img = s_img.resize((self.swatch_w, self.swatch_h), resample=Image.Resampling.BILINEAR)
            sw_arr = (np.asarray(s_img, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None]
            has_sw = np.array([1.0], dtype=np.float32)
        else:
            sw_arr = np.zeros((1, 3, self.swatch_h, self.swatch_w), dtype=np.float32)
            has_sw = np.array([0.0], dtype=np.float32)

        raw_outs = self._sess.run(  # type: ignore[union-attr]
            STAGE3_OUTPUT_NAMES,
            {"panel_input": panel_input, "swatch_rgb": sw_arr, "has_swatch": has_sw},
        )
        raw_map = {name: np.asarray(arr[0], dtype=np.float32) for name, arr in zip(STAGE3_OUTPUT_NAMES, raw_outs)}

        # Compute ready-to-decode probability maps cleanly in float32
        aux_probs = _sigmoid(raw_map["aux_logits"])
        return {
            "col_y_prob": _softmax_axis0(raw_map["col_y_logits"]),         # (H, W)
            "y_hat_col": raw_map["y_hat_col"],                             # (W,)
            "exist_prob": _sigmoid(raw_map["exist_col_logits"]),           # (W,)
            "drop_prob": _sigmoid(raw_map["drop_col_logits"]),             # (W,)
            "censor_hm_prob": _sigmoid(raw_map["censor_hm_logits"][0]),    # (H, W)
            "censor_dens": np.maximum(raw_map["censor_dens"][0], 0.0),     # (H, W)
            "curve_prob": _sigmoid(raw_map["curve_logits"][0]),            # (H, W)
            "all_curves_prob": aux_probs[0],                               # (H, W)
            "nuisance_prob": aux_probs[1],                                 # (H, W)
            "inst_embed": raw_map["inst_embed"],                           # (D, H, W)
        }

    def run_batch(
        self,
        panel_rgb: np.ndarray,
        queries: Sequence[tuple[Optional[np.ndarray], Optional[tuple[float, float]]]],
        max_batch: int = 4,
    ) -> list[dict[str, np.ndarray]]:
        """Run multiple Pass-2 conditioning queries on the same panel in batched ONNX forward pass(es).

        Resizes the panel image only once and executes up to ``max_batch`` queries per ONNX Runtime call
        (~1.4-1.6x faster on CPU than sequential B=1 calls, with identical numerical outputs).
        """
        if not queries:
            return []
        if len(queries) == 1:
            sw, sxy = queries[0]
            return [self.run(panel_rgb, swatch_rgb=sw, seed_xy=sxy)]

        self._lazy_init()
        p_img = Image.fromarray(np.asarray(panel_rgb, dtype=np.uint8)).convert("RGB")
        if p_img.size != (self.img_width, self.img_height):
            p_img = p_img.resize((self.img_width, self.img_height), resample=Image.Resampling.BILINEAR)
        p_arr = np.asarray(p_img, dtype=np.float32).transpose(2, 0, 1) / 255.0

        results: list[dict[str, np.ndarray]] = []
        chunk_sz = max(1, int(max_batch))
        for start in range(0, len(queries), chunk_sz):
            chunk = queries[start : start + chunk_sz]
            bsz = len(chunk)
            panel_batch = np.empty((bsz, 4, self.img_height, self.img_width), dtype=np.float32)
            sw_batch = np.zeros((bsz, 3, self.swatch_h, self.swatch_w), dtype=np.float32)
            has_sw_batch = np.zeros((bsz,), dtype=np.float32)

            for b, (swatch_rgb, seed_xy) in enumerate(chunk):
                panel_batch[b, :3] = p_arr
                if seed_xy is not None:
                    sm, _ = render_censor_targets(
                        [(float(seed_xy[0]), float(seed_xy[1]), 1)],
                        self.img_width,
                        self.img_height,
                        sigma=5.0,
                    )
                    panel_batch[b, 3] = sm
                else:
                    panel_batch[b, 3].fill(0.0)

                if swatch_rgb is not None:
                    s_img = Image.fromarray(np.asarray(swatch_rgb, dtype=np.uint8)).convert("RGB")
                    s_img = s_img.resize((self.swatch_w, self.swatch_h), resample=Image.Resampling.BILINEAR)
                    sw_batch[b] = np.asarray(s_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
                    has_sw_batch[b] = 1.0

            raw_outs = self._sess.run(  # type: ignore[union-attr]
                STAGE3_OUTPUT_NAMES,
                {"panel_input": panel_batch, "swatch_rgb": sw_batch, "has_swatch": has_sw_batch},
            )
            for b in range(bsz):
                raw_map = {
                    name: np.asarray(arr[b], dtype=np.float32)
                    for name, arr in zip(STAGE3_OUTPUT_NAMES, raw_outs)
                }
                aux_probs = _sigmoid(raw_map["aux_logits"])
                results.append(
                    {
                        "col_y_prob": _softmax_axis0(raw_map["col_y_logits"]),
                        "y_hat_col": raw_map["y_hat_col"],
                        "exist_prob": _sigmoid(raw_map["exist_col_logits"]),
                        "drop_prob": _sigmoid(raw_map["drop_col_logits"]),
                        "censor_hm_prob": _sigmoid(raw_map["censor_hm_logits"][0]),
                        "censor_dens": np.maximum(raw_map["censor_dens"][0], 0.0),
                        "curve_prob": _sigmoid(raw_map["curve_logits"][0]),
                        "all_curves_prob": aux_probs[0],
                        "nuisance_prob": aux_probs[1],
                        "inst_embed": raw_map["inst_embed"],
                    }
                )
        return results


def crop_panel_for_stage3(
    img: Image.Image,
    plot_panel: BBox,
    pad_px: float = 6.0,
) -> tuple[np.ndarray, int, int]:
    """Crop full-resolution panel RGB array + top-left offset ``(crop_x0, crop_y0)`` in full image."""
    x0 = max(0, int(np.floor(plot_panel.x1 - pad_px)))
    y0 = max(0, int(np.floor(plot_panel.y1 - pad_px)))
    x1 = min(img.width, max(x0 + 4, int(np.ceil(plot_panel.x2 + pad_px))))
    y1 = min(img.height, max(y0 + 4, int(np.ceil(plot_panel.y2 + pad_px))))
    sub = img.convert("RGB").crop((x0, y0, x1, y1))
    return np.asarray(sub, dtype=np.uint8), x0, y0
