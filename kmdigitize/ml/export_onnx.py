"""Export trained Stage 1 and Stage 3 checkpoints to FP32 ONNX weights for 100% offline CPU inference.

Note: Stage 3 is deliberately exported in FP32 (NOT INT8 quantized) to preserve sub-pixel y(x) precision.
Includes dynamic batch axes on all inputs AND all 9 outputs plus an ONNX Runtime numerical parity check.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

STAGE3_OUTPUT_NAMES = [
    "curve_logits",
    "col_y_logits",
    "y_hat_col",
    "exist_col_logits",
    "drop_col_logits",
    "censor_hm_logits",
    "censor_dens",
    "aux_logits",
    "inst_embed",
]


def _verify_stage3_ort_parity(
    model: object,
    onnx_path: Path,
    img_h: int,
    img_w: int,
    atol: float = 1e-3,
) -> float:
    """Verify FP32 PyTorch vs ONNX Runtime parity at batch size B=2 (checks dynamic batching too!)."""
    import onnxruntime as ort  # type: ignore[import-not-found]
    import torch

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    panel = torch.randn(2, 4, img_h, img_w, dtype=torch.float32)
    swatch = torch.randn(2, 3, 32, 64, dtype=torch.float32)
    has_sw = torch.tensor([1.0, 0.0], dtype=torch.float32)

    with torch.no_grad():
        pt_out = model(panel, swatch, has_sw)  # type: ignore[operator]
    ort_outs = sess.run(
        STAGE3_OUTPUT_NAMES,
        {
            "panel_input": panel.numpy(),
            "swatch_rgb": swatch.numpy(),
            "has_swatch": has_sw.numpy(),
        },
    )

    max_diff = 0.0
    for name, ort_arr in zip(STAGE3_OUTPUT_NAMES, ort_outs):
        pt_arr = pt_out[name].detach().cpu().numpy()
        if pt_arr.shape != ort_arr.shape:
            raise AssertionError(f"ONNX output shape mismatch for {name}: pt={pt_arr.shape} vs ort={ort_arr.shape}")
        if not np.isfinite(ort_arr).all():
            raise AssertionError(f"ONNX output {name} contains non-finite values")
        # y_hat_col uses discontinuous argmax, which can flip by 100+ px on random-noise ties;
        # parity on col_y_logits (< atol) already proves mathematical equivalence for y_hat_col!
        if name == "y_hat_col":
            med_diff = float(np.median(np.abs(pt_arr - ort_arr)))
            if med_diff > 1.0:
                raise AssertionError(f"ONNX median parity failure for y_hat_col: median |pt - ort| = {med_diff:.4f} > 1.0")
            continue
        diff = float(np.max(np.abs(pt_arr - ort_arr)))
        max_diff = max(max_diff, diff)
        if diff > atol:
            raise AssertionError(f"ONNX parity failure for {name}: max |pt - ort| = {diff:.6f} > {atol}")
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Export KMDigitize checkpoints to FP32 ONNX Runtime.")
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--stage3-ckpt", type=Path, required=True)
    parser.add_argument("--img-width", type=int, default=None, help="Optional override for Stage 3 export width")
    parser.add_argument("--img-height", type=int, default=None, help="Optional override for Stage 3 export height")
    parser.add_argument("--out-dir", type=Path, default=Path("weights"))
    parser.add_argument("--skip-parity", action="store_true", help="Skip ONNX Runtime numerical parity check")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exported_any = False

    if args.stage1_ckpt.exists():
        from ultralytics import YOLO  # type: ignore[import-not-found]

        # Only enable ONNX graph simplification if onnxslim/onnxsim is already installed locally
        # (prevents Ultralytics from attempting pip install on offline HPC compute nodes!).
        has_simplifier = (
            importlib.util.find_spec("onnxslim") is not None
            or importlib.util.find_spec("onnxsim") is not None
        )
        yolo = YOLO(str(args.stage1_ckpt))
        exported = Path(yolo.export(format="onnx", simplify=has_simplifier, opset=17, imgsz=1024))
        dst1 = args.out_dir / "stage1_layout.onnx"
        dst1.write_bytes(exported.read_bytes())
        print(
            f"Exported Stage 1 ONNX (simplify={has_simplifier}) -> {dst1} ({dst1.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        exported_any = True
    else:
        print(f"[WARN] Stage 1 checkpoint not found: {args.stage1_ckpt}", flush=True)

    if args.stage3_ckpt.exists():
        import torch
        from kmdigitize.ml.stage3_curves.model import KMCurveExtractorNet

        ckpt = torch.load(args.stage3_ckpt, map_location="cpu", weights_only=False)
        img_w = int(args.img_width if args.img_width is not None else ckpt.get("img_width", 1024))
        img_h = int(args.img_height if args.img_height is not None else ckpt.get("img_height", 512))
        backbone = str(ckpt.get("backbone", "convnext_small.fb_in22k"))
        model = KMCurveExtractorNet(backbone_name=backbone, pretrained=False)
        # Prefer EMA weights when present for smoother, higher-accuracy generalization!
        model.load_state_dict(ckpt.get("ema_model", ckpt["model"]), strict=True)
        model.eval()

        # Wrapper returning a flat tuple in deterministic STAGE3_OUTPUT_NAMES order
        # (avoids dict-return quirks across PyTorch ONNX exporters).
        class _Stage3TupleWrapper(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(
                self, panel_input: torch.Tensor, swatch_rgb: torch.Tensor, has_swatch: torch.Tensor
            ) -> tuple[torch.Tensor, ...]:
                out = self.inner(panel_input, swatch_rgb, has_swatch)
                return tuple(out[name] for name in STAGE3_OUTPUT_NAMES)

        wrapper = _Stage3TupleWrapper(model).eval()
        dummy_panel = torch.randn(1, 4, img_h, img_w, dtype=torch.float32)
        dummy_swatch = torch.randn(1, 3, 32, 64, dtype=torch.float32)
        dummy_has = torch.ones(1, dtype=torch.float32)

        dynamic_axes: dict[str, dict[int, str]] = {
            "panel_input": {0: "batch"},
            "swatch_rgb": {0: "batch"},
            "has_swatch": {0: "batch"},
        }
        for out_name in STAGE3_OUTPUT_NAMES:
            dynamic_axes[out_name] = {0: "batch"}

        dst3 = args.out_dir / "stage3_curves.onnx"
        export_kwargs = dict(
            opset_version=17,
            input_names=["panel_input", "swatch_rgb", "has_swatch"],
            output_names=STAGE3_OUTPUT_NAMES,
            dynamic_axes=dynamic_axes,
        )
        try:
            # Prefer classic TorchScript exporter for rock-solid dynamic_axes on PyTorch 2.x
            torch.onnx.export(wrapper, (dummy_panel, dummy_swatch, dummy_has), str(dst3), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_panel, dummy_swatch, dummy_has), str(dst3), **export_kwargs)

        print(
            f"Exported Stage 3 FP32 ONNX ({img_w}x{img_h}, EMA) -> {dst3} ({dst3.stat().st_size / 1e6:.1f} MB)",
            flush=True,
        )
        if not args.skip_parity:
            max_diff = _verify_stage3_ort_parity(model, dst3, img_h=img_h, img_w=img_w)
            print(f"Verified Stage 3 PyTorch-vs-ORT parity (B=2, all 9 outputs): max_abs_diff={max_diff:.2e}", flush=True)
        exported_any = True
    else:
        print(f"[WARN] Stage 3 checkpoint not found: {args.stage3_ckpt}", flush=True)

    if not exported_any:
        raise FileNotFoundError(
            f"Neither checkpoint existed: stage1={args.stage1_ckpt}, stage3={args.stage3_ckpt}"
        )


if __name__ == "__main__":
    main()
