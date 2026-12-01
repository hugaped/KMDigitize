"""Offline OCR backend wrapper (RapidOCR ONNX Runtime / PaddleOCR) with zero cloud calls."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

from kmdigitize.ml.stage2_ocr.risk_table import OCRToken
from kmdigitize.schema import BBox


class OfflineOCR:
    """Pluggable 100% offline OCR wrapper preferring lightweight RapidOCR (ONNX Runtime)."""

    def __init__(self, backend: str = "auto") -> None:
        self.backend_name = backend
        self._engine = None

    def _lazy_init(self) -> None:
        if self._engine is not None:
            return
        if self.backend_name in ("auto", "rapidocr"):
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
                self._engine = RapidOCR()
                self.backend_name = "rapidocr"
                return
            except ImportError:
                if self.backend_name == "rapidocr":
                    raise
        if self.backend_name in ("auto", "paddleocr"):
            try:
                from paddleocr import PaddleOCR  # type: ignore[import-not-found]
                self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
                self.backend_name = "paddleocr"
                return
            except ImportError:
                pass
        raise RuntimeError(
            "No offline OCR backend installed. Install with `pip install -e .[ocr]` (rapidocr-onnxruntime or paddleocr)."
        )

    def read_crop(self, img: Image.Image, crop_box: Optional[BBox] = None) -> list[OCRToken]:
        """Run offline OCR on img (or crop_box) and return tokens in full-image pixel coordinates."""
        self._lazy_init()
        ox, oy = 0.0, 0.0
        if crop_box is not None:
            x1 = max(0, int(np.floor(crop_box.x1)))
            y1 = max(0, int(np.floor(crop_box.y1)))
            x2 = min(img.width, int(np.ceil(crop_box.x2)))
            y2 = min(img.height, int(np.ceil(crop_box.y2)))
            sub = img.crop((x1, y1, x2, y2))
            ox, oy = float(x1), float(y1)
        else:
            sub = img

        arr = np.asarray(sub.convert("RGB"))
        tokens: list[OCRToken] = []

        if self.backend_name == "rapidocr":
            result, _ = self._engine(arr)
            if result:
                for poly, text, score in result:
                    xs = [p[0] + ox for p in poly]
                    ys = [p[1] + oy for p in poly]
                    tokens.append(
                        OCRToken(
                            text=str(text),
                            box=BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
                            confidence=float(score),
                        )
                    )
        elif self.backend_name == "paddleocr":
            res = self._engine.ocr(arr, cls=True)
            if res and res[0]:
                for poly, (text, score) in res[0]:
                    xs = [p[0] + ox for p in poly]
                    ys = [p[1] + oy for p in poly]
                    tokens.append(
                        OCRToken(
                            text=str(text),
                            box=BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)),
                            confidence=float(score),
                        )
                    )
        return tokens

    def _prepare_cell_canvas(
        self,
        img: Image.Image,
        crop_box: BBox,
        target_text_h: int = 44,
        rotate_deg: float = 0.0,
        strip_edge_band: Optional[str] = None,
        max_width: int = 480,
    ) -> Optional[np.ndarray]:
        """Prepare a tightly cropped, height-normalized RGB canvas for CRNN cell recognition."""
        x1 = max(0, int(np.floor(crop_box.x1)))
        y1 = max(0, int(np.floor(crop_box.y1)))
        x2 = min(img.width, int(np.ceil(crop_box.x2)))
        y2 = min(img.height, int(np.ceil(crop_box.y2)))
        if x2 - x1 < 3 or y2 - y1 < 3:
            return None

        sub = img.crop((x1, y1, x2, y2)).convert("RGB")
        arr = np.asarray(sub, dtype=np.float32)
        bg = np.median(arr.reshape(-1, 3), axis=0)
        bg_rgb = tuple(int(np.clip(round(c), 0, 255)) for c in bg)

        if abs(rotate_deg) > 1e-3:
            sub = sub.rotate(float(rotate_deg), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_rgb)
            arr = np.asarray(sub, dtype=np.float32)

        dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
        ink = dist > 28.0
        if int(ink.sum()) < 4:
            return None

        def _contiguous_runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
            runs: list[tuple[int, int]] = []
            in_r = False
            s_i = 0
            for idx_r, v in enumerate(mask_1d):
                if v and not in_r:
                    s_i = idx_r
                    in_r = True
                elif not v and in_r:
                    runs.append((s_i, idx_r - 1))
                    in_r = False
            if in_r:
                runs.append((s_i, len(mask_1d) - 1))
            return runs

        # Isolate the clean text band when outward tick marks or adjacent title text enter the cell crop
        if strip_edge_band == "top" and abs(rotate_deg) < 1e-3:
            y_runs = _contiguous_runs(ink.sum(axis=1) > 0)
            if len(y_runs) >= 2:
                # Any band touching the very top crop edge (b0 <= 2) below the X-spine is an outward
                # tick stroke or spine artifact — discard it and keep the first clean text band below!
                kept_band: Optional[tuple[int, int]] = None
                for b0, b1 in y_runs:
                    bh = b1 - b0 + 1
                    if b0 <= 2:
                        continue
                    if bh >= 5:
                        kept_band = (b0, b1)
                        break
                if kept_band is None:
                    # Fallback if no non-edge band met bh>=5: pick the tallest band
                    kept_band = max(y_runs, key=lambda r: r[1] - r[0])
                new_ink = np.zeros_like(ink)
                new_ink[kept_band[0] : kept_band[1] + 1, :] = ink[kept_band[0] : kept_band[1] + 1, :]
                if int(new_ink.sum()) >= 4:
                    ink = new_ink
        elif strip_edge_band == "right" and abs(rotate_deg) < 1e-3:
            x_runs = _contiguous_runs(ink.sum(axis=0) > 0)
            if len(x_runs) >= 2:
                # Discard ONLY a thin horizontal outward Y-tick stroke (<= 5 px tall and < 40% of digit height)
                # touching the right edge — never a full-height rightmost digit like '0' in '80'!
                c0, c1 = x_runs[-1]
                b_ys = np.where(ink[:, c0 : c1 + 1].any(axis=1))[0]
                bh = int(b_ys.max() - b_ys.min() + 1) if len(b_ys) else 0
                other_ys = np.where(ink[:, :c0].any(axis=1))[0]
                text_h = int(other_ys.max() - other_ys.min() + 1) if len(other_ys) else 0
                if c1 >= sub.width - 3 and bh <= min(5, max(2, int(0.40 * text_h))):
                    new_ink = ink.copy()
                    new_ink[:, c0 : c1 + 1] = False
                    if int(new_ink.sum()) >= 4:
                        ink = new_ink

        ys, xs = np.where(ink)
        pad_in = 4
        tx1 = max(0, int(xs.min()) - pad_in)
        ty1 = max(0, int(ys.min()) - pad_in)
        tx2 = min(sub.width, int(xs.max()) + pad_in + 1)
        ty2 = min(sub.height, int(ys.max()) + pad_in + 1)
        tight = sub.crop((tx1, ty1, tx2, ty2))
        ink_h = int(ys.max() - ys.min() + 1)
        ink_w = int(xs.max() - xs.min() + 1)
        # Skip ultra-flat horizontal rules/borders (e.g. 2px x 600px) that explode CRNN sequence width,
        # while still permitting long horizontal or rotated axis title sentences (e.g. 22px x 420px).
        if ink_h < 4 or (ink_h <= 6 and ink_w > 12 * ink_h and ink_w > 80) or (ink_w > 35 * max(ink_h, 1) and ink_w > 120):
            return None

        # Upscale small single-digit/table text to ~44px height for crisp CRNN recognition, capping width cleanly
        cap_w = max(64, int(max_width))
        if tight.height > 0 and tight.height < target_text_h:
            sc = float(target_text_h) / float(tight.height)
            nw = min(cap_w, max(12, int(round(tight.width * sc))))
            tight = tight.resize((nw, target_text_h), resample=Image.Resampling.BICUBIC)
        elif tight.width > cap_w:
            sc = float(cap_w) / float(tight.width)
            nh = max(12, int(round(tight.height * sc)))
            tight = tight.resize((cap_w, nh), resample=Image.Resampling.BICUBIC)

        canvas = Image.new("RGB", (tight.width + 28, tight.height + 16), bg_rgb)
        canvas.paste(tight, (14, 8))
        return np.asarray(canvas, dtype=np.uint8)

    def read_cell(
        self,
        img: Image.Image,
        crop_box: BBox,
        target_text_h: int = 44,
        rotate_deg: float = 0.0,
        strip_edge_band: Optional[str] = None,
        max_width: int = 480,
    ) -> tuple[str, float]:
        """Recognize an isolated single tick label or risk-table cell without DBNet horizontal merging."""
        self._lazy_init()
        c_arr = self._prepare_cell_canvas(
            img,
            crop_box,
            target_text_h=target_text_h,
            rotate_deg=rotate_deg,
            strip_edge_band=strip_edge_band,
            max_width=max_width,
        )
        if c_arr is None:
            return "", 0.0

        if self.backend_name == "rapidocr" and hasattr(self._engine, "text_recognizer"):
            rec_res, _ = self._engine.text_recognizer([c_arr])
            if rec_res and len(rec_res[0]) >= 2:
                txt = str(rec_res[0][0]).strip()
                conf = float(rec_res[0][1])
                return txt, conf
            return "", 0.0

        toks = self.read_crop(Image.fromarray(c_arr), None)
        if not toks:
            return "", 0.0
        toks.sort(key=lambda t: t.cx)
        return " ".join(t.text.strip() for t in toks).strip(), float(np.mean([t.confidence for t in toks]))

    def read_cells_batch(
        self,
        img: Image.Image,
        crop_boxes: list[BBox],
        target_text_h: int = 44,
        rotate_deg: float = 0.0,
        strip_edge_band: Optional[str] = None,
        max_width: int = 480,
    ) -> list[tuple[str, float]]:
        """Batch-recognize multiple isolated tick/table cells in a single RapidOCR CRNN forward pass."""
        if not crop_boxes:
            return []
        self._lazy_init()
        if self.backend_name == "rapidocr" and hasattr(self._engine, "text_recognizer"):
            canvases: list[np.ndarray] = []
            valid_idx: list[int] = []
            for idx, box in enumerate(crop_boxes):
                c_arr = self._prepare_cell_canvas(
                    img,
                    box,
                    target_text_h=target_text_h,
                    rotate_deg=rotate_deg,
                    strip_edge_band=strip_edge_band,
                    max_width=max_width,
                )
                if c_arr is not None:
                    canvases.append(c_arr)
                    valid_idx.append(idx)
            out: list[tuple[str, float]] = [("", 0.0)] * len(crop_boxes)
            if canvases:
                rec_res, _ = self._engine.text_recognizer(canvases)
                if rec_res:
                    for out_i, item in zip(valid_idx, rec_res):
                        if item and len(item) >= 2:
                            out[out_i] = (str(item[0]).strip(), float(item[1]))
            return out

        return [
            self.read_cell(
                img,
                box,
                target_text_h=target_text_h,
                rotate_deg=rotate_deg,
                strip_edge_band=strip_edge_band,
                max_width=max_width,
            )
            for box in crop_boxes
        ]
