"""Run ONCE on the BluePebble login node (which has internet) to pre-cache pretrained weights
into /user/work/$USER/cache so offline GPU compute nodes never fail trying to download weights.
"""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    cache_root = Path(os.environ.get("KMDIG_CACHE", f"/user/work/{os.environ.get('USER', 'user')}/cache"))
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(cache_root / "torch")
    os.environ["HF_HOME"] = str(cache_root / "hf")
    os.environ["TIMM_CACHE_DIR"] = str(cache_root / "timm")

    print(f"Pre-caching pretrained weights into {cache_root} ...")

    import timm  # type: ignore[import-not-found]
    print("1/2 Downloading Stage 3 backbone: convnext_small.fb_in22k ...")
    timm.create_model("convnext_small.fb_in22k", pretrained=True, in_chans=4, features_only=True)

    from ultralytics import YOLO  # type: ignore[import-not-found]
    print("2/2 Downloading Stage 1 weights: yolov8m.pt ...")
    weights_dir = Path("weights_pretrained")
    weights_dir.mkdir(exist_ok=True)
    YOLO(str(weights_dir / "yolov8m.pt"))

    print("All pretrained weights cached cleanly! Safe to submit offline GPU jobs.")


if __name__ == "__main__":
    main()
