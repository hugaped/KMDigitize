"""BluePebble training script for Stage 1 (Layout + Major Tick-Spine Detector via Ultralytics YOLO).

Features:
- Reads .tar WebDataset shards or loose directories directly into node-local --work-dir ($TMPDIR)
- Supports --resume auto (resumes checkpoints/stage1/run/weights/last.pt seamlessly)
- Supports --exclude-engine for Leave-One-Plotting-Engine-Out (LOPO) generalization checks
- Strictly disables geometry-breaking augmentations (fliplr/flipud/mosaic/mixup/copy_paste/shear)
- Handles SLURM SIGUSR1 gracefully at epoch boundary
"""

from __future__ import annotations

import argparse
import os
import signal
from pathlib import Path

from kmdigitize.ml.stage1_layout.dataset import export_yolo_dataset


def _patch_resume_data_yaml(ckpt_path: Path, yaml_path: Path, project_dir: Path, workers: int) -> None:
    """Update saved Ultralytics `train_args['data']` so resume works across ephemeral $TMPDIR jobs."""
    import torch  # type: ignore[import-not-found]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_args = ckpt.get("train_args")
    if isinstance(train_args, dict):
        old_data = train_args.get("data")
        new_data = str(yaml_path.resolve())
        if old_data != new_data or train_args.get("project") != str(project_dir):
            train_args["data"] = new_data
            train_args["project"] = str(project_dir)
            train_args["workers"] = int(workers)
            tmp_path = ckpt_path.with_suffix(".pt.tmp")
            torch.save(ckpt, tmp_path)
            os.replace(tmp_path, ckpt_path)
            print(f"Updated resume checkpoint data path: {old_data} -> {new_data}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 layout & tick-spine detector.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/stage1"))
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Fast local scratch dir (e.g. $TMPDIR/stage1_yolo) for unpacked YOLO dataset.",
    )
    parser.add_argument("--model", type=str, default="yolov8m.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or path to last.pt")
    parser.add_argument("--exclude-engine", action="append", default=None, help="Engine(s) to hold out for LOPO")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke runs")
    parser.add_argument("--lr0", type=float, default=None, help="Optional initial LR override (e.g. 2e-3 for warm-start fine-tuning)")
    parser.add_argument("--cos-lr", action="store_true", help="Enable cosine learning rate schedule")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    yolo_dir = args.work_dir if args.work_dir is not None else (args.out_dir / "yolo_dataset")
    yaml_path = export_yolo_dataset(
        data_root=args.data_root,
        yolo_out=yolo_dir,
        val_fraction=args.val_fraction,
        exclude_engines=args.exclude_engine,
        max_samples=args.max_samples,
    )
    print(f"Prepared Stage 1 YOLO dataset at {yaml_path}", flush=True)

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("Install ML extras (`pip install -e .[ml]`) to train Stage 1.") from exc

    # Resolve auto-resume checkpoint
    resume_flag = False
    weights_arg = args.model
    if args.resume.lower() == "auto":
        last_ckpt = args.out_dir / "run" / "weights" / "last.pt"
        if last_ckpt.exists():
            weights_arg = str(last_ckpt)
            resume_flag = True
            print(f"Auto-resuming Stage 1 from {last_ckpt}", flush=True)
    elif args.resume.lower() != "none":
        ckpt = Path(args.resume)
        if ckpt.exists():
            weights_arg = str(ckpt)
            resume_flag = True
            print(f"Resuming Stage 1 from {ckpt}", flush=True)

    stop_requested = {"flag": False}

    def _handle_sigusr1(signum: int, frame: object) -> None:
        print(f"Received signal {signum}; will stop cleanly at end of current epoch.", flush=True)
        stop_requested["flag"] = True

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handle_sigusr1)

    if resume_flag:
        _patch_resume_data_yaml(
            ckpt_path=Path(weights_arg),
            yaml_path=yaml_path,
            project_dir=args.out_dir.resolve(),
            workers=args.workers,
        )

    model = YOLO(weights_arg)

    def _on_epoch_end(trainer: object) -> None:
        if stop_requested["flag"]:
            print("SIGUSR1 stop flag set; terminating training cleanly (last.pt saved).", flush=True)
            setattr(trainer, "stop", True)

    model.add_callback("on_train_epoch_end", _on_epoch_end)

    train_kwargs: dict[str, object] = dict(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch_size,
        workers=args.workers,
        project=str(args.out_dir.resolve()),
        name="run",
        exist_ok=True,
        resume=resume_flag,
        degrees=0.0,      # Rotation already handled synchronously during synthetic generation
        fliplr=0.0,       # NEVER horizontally flip survival plots (time flows left -> right!)
        flipud=0.0,       # NEVER vertically flip survival plots!
        mosaic=0.0,       # Keep global plot geometry intact
        mixup=0.0,        # Never blend two survival plots
        copy_paste=0.0,   # Never copy-paste layout boxes across figures
        perspective=0.0,  # Preserve axis orthogonality
        shear=0.0,
    )
    if not resume_flag:
        if args.lr0 is not None:
            train_kwargs["lr0"] = float(args.lr0)
        if args.cos_lr:
            train_kwargs["cos_lr"] = True

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
