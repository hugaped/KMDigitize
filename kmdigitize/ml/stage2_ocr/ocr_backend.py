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
