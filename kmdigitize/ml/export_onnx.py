"""Export trained Stage 1 and Stage 3 checkpoints to FP32 ONNX weights for 100% offline CPU inference.

Note: Stage 3 is deliberately exported in FP32 (NOT INT8 quantized) to preserve sub-pixel y(x) precision.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export KMDigitize checkpoints to FP32 ONNX Runtime.")
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--stage3-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("weights"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage1_ckpt.exists():
        from ultralytics import YOLO  # type: ignore[import-not-found]
        yolo = YOLO(str(args.stage1_ckpt))
        exported = Path(yolo.export(format="onnx", simplify=True, opset=17))
        dst1 = args.out_dir / "stage1_layout.onnx"
        dst1.write_bytes(exported.read_bytes())
        print(f"Exported Stage 1 ONNX -> {dst1}", flush=True)

    if args.stage3_ckpt.exists():
        import torch
        from kmdigitize.ml.stage3_curves.model import KMCurveExtractorNet

        ckpt = torch.load(args.stage3_ckpt, map_location="cpu", weights_only=False)
        img_w = int(ckpt.get("img_width", 1024))
        img_h = int(ckpt.get("img_height", 512))
        backbone = str(ckpt.get("backbone", "convnext_small.fb_in22k"))
        model = KMCurveExtractorNet(backbone_name=backbone, pretrained=False)
        # Prefer EMA weights when present for smoother, higher-accuracy generalization!
        model.load_state_dict(ckpt.get("ema_model", ckpt["model"]))
        model.eval()

        dummy_panel = torch.randn(1, 4, img_h, img_w)
        dummy_swatch = torch.randn(1, 3, 32, 64)
        dummy_has = torch.ones(1)

        dst3 = args.out_dir / "stage3_curves.onnx"
        torch.onnx.export(
            model,
            (dummy_panel, dummy_swatch, dummy_has),
            str(dst3),
            opset_version=17,
            input_names=["panel_input", "swatch_rgb", "has_swatch"],
            output_names=[
                "curve_logits",
                "col_y_logits",
                "y_hat_col",
                "exist_col_logits",
                "drop_col_logits",
                "censor_hm_logits",
                "censor_dens",
                "aux_logits",
                "inst_embed",
            ],
            dynamic_axes={"panel_input": {0: "batch"}, "swatch_rgb": {0: "batch"}, "has_swatch": {0: "batch"}},
        )
        print(f"Exported Stage 3 FP32 ONNX ({img_w}x{img_h}, EMA) -> {dst3}", flush=True)


if __name__ == "__main__":
    main()
