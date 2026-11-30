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

    def read_cell(
        self,
        img: Image.Image,
        crop_box: BBox,
        target_text_h: int = 44,
        rotate_deg: float = 0.0,
    ) -> tuple[str, float]:
        """Recognize an isolated single tick label or risk-table cell without DBNet horizontal merging.

        Trims uniform background margins around dark ink, optionally deskews rotated tick text
        (e.g. ``rotate_deg=-45.0`` for 45-degree tilted x-axis labels), normalizes text height,
        pads cleanly, and calls RapidOCR's CRNN ``text_recognizer`` directly.
        """
        self._lazy_init()
        x1 = max(0, int(np.floor(crop_box.x1)))
        y1 = max(0, int(np.floor(crop_box.y1)))
        x2 = min(img.width, int(np.ceil(crop_box.x2)))
        y2 = min(img.height, int(np.ceil(crop_box.y2)))
        if x2 - x1 < 3 or y2 - y1 < 3:
            return "", 0.0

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
            return "", 0.0

        ys, xs = np.where(ink)
        pad_in = 4
        tx1 = max(0, int(xs.min()) - pad_in)
        ty1 = max(0, int(ys.min()) - pad_in)
        tx2 = min(sub.width, int(xs.max()) + pad_in + 1)
        ty2 = min(sub.height, int(ys.max()) + pad_in + 1)
        tight = sub.crop((tx1, ty1, tx2, ty2))

        # Upscale small single-digit/table text to ~44px height for crisp CRNN recognition
        if tight.height > 0 and tight.height < target_text_h:
            sc = float(target_text_h) / float(tight.height)
            nw = max(12, int(round(tight.width * sc)))
            tight = tight.resize((nw, target_text_h), resample=Image.Resampling.BICUBIC)

        canvas = Image.new("RGB", (tight.width + 28, tight.height + 16), bg_rgb)
        canvas.paste(tight, (14, 8))
        c_arr = np.asarray(canvas, dtype=np.uint8)

        if self.backend_name == "rapidocr" and hasattr(self._engine, "text_recognizer"):
            rec_res, _ = self._engine.text_recognizer([c_arr])
            if rec_res and len(rec_res[0]) >= 2:
                txt = str(rec_res[0][0]).strip()
                conf = float(rec_res[0][1])
                return txt, conf
            return "", 0.0

        # Fallback to standard read_crop on padded canvas
        toks = self.read_crop(canvas, None)
        if not toks:
            return "", 0.0
        toks.sort(key=lambda t: t.cx)
        return " ".join(t.text.strip() for t in toks).strip(), float(np.mean([t.confidence for t in toks]))
