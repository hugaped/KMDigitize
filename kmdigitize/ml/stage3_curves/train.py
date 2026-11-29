"""BluePebble GPU trainer for Stage 3 (v3): anisotropic 1024x512, EMA, grad-accum, and SIGUSR1 checkpointing."""

from __future__ import annotations

import argparse
import copy
import random
import signal
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from kmdigitize.data_gen.sharding import ShardedSampleIndex
from kmdigitize.ml.stage3_curves.dataset import KMCurveDataset
from kmdigitize.ml.stage3_curves.losses import KMMultiTaskLoss
from kmdigitize.ml.stage3_curves.model import KMCurveExtractorNet


def _all_finite(module: torch.nn.Module) -> bool:
    with torch.no_grad():
        for p in module.parameters():
            if not torch.isfinite(p).all():
                return False
        for b in module.buffers():
            if b.is_floating_point() and not torch.isfinite(b).all():
                return False
    return True


def _restore_nonfinite_buffers(model: torch.nn.Module, reference: torch.nn.Module) -> int:
    """Restore any non-finite floating-point buffers (e.g. BatchNorm running stats) from reference."""
    restored = 0
    with torch.no_grad():
        for b, rb in zip(model.buffers(), reference.buffers()):
            if b.is_floating_point() and not torch.isfinite(b).all() and torch.isfinite(rb).all():
                b.copy_(rb)
                restored += 1
    return restored


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)
        float_bufs = [b for b in model.buffers() if b.is_floating_point()]
        bufs_ok = (not float_bufs) or bool(torch.stack([torch.isfinite(b).all() for b in float_bufs]).all())
        if bufs_ok:
            for eb, b in zip(ema_model.buffers(), model.buffers()):
                eb.copy_(b)
        else:
            healed = 0
            for eb, b in zip(ema_model.buffers(), model.buffers()):
                if not b.is_floating_point() or torch.isfinite(b).all():
                    eb.copy_(b)
                elif torch.isfinite(eb).all():
                    b.copy_(eb)
                    healed += 1
            print(f"[WARN] Healed {healed} non-finite model buffer(s) from EMA during _update_ema.", flush=True)


def _capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _has_native_bf16(device: torch.device) -> bool:
    """Return True only on GPUs with native hardware bf16 Tensor Cores (Ampere sm_80+)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _restore_rng_state(state: dict) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        t_state = state["torch"]
        if isinstance(t_state, torch.Tensor):
            t_state = t_state.detach().to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(t_state)
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            s.detach().to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in state["cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3 v3 KM curve & censoring extractor.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/stage3"))
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k")
    parser.add_argument("--img-width", type=int, default=1024)
    parser.add_argument("--img-height", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--amp", choices=["auto", "none", "fp16", "bf16"], default="auto")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--exclude-engine", action="append", default=[], help="Exclude engine(s) for LOPO test")
    parser.add_argument("--resume", type=str, default="auto")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = ShardedSampleIndex(args.data_root, exclude_engines=set(args.exclude_engine) if args.exclude_engine else None)
    if len(index) < 2:
        raise FileNotFoundError(f"Need >= 2 samples under {args.data_root}, found {len(index)}")

    n_val = max(1, int(round(0.05 * len(index))))
    all_idx = np.random.default_rng(42).permutation(len(index)).tolist()
    train_ds = KMCurveDataset(index, indices=all_idx[:-n_val], img_width=args.img_width, img_height=args.img_height, is_train=True)
    val_ds = KMCurveDataset(index, indices=all_idx[-n_val:], img_width=args.img_width, img_height=args.img_height, is_train=False)

    def _worker_init(worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        if info is not None and hasattr(info.dataset, "rng"):
            info.dataset.rng = np.random.default_rng(12345 + worker_id * 1009)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, worker_init_fn=_worker_init)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, worker_init_fn=_worker_init)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KMCurveExtractorNet(backbone_name=args.backbone, pretrained=True).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    criterion = KMMultiTaskLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_opt_steps = max(1, (len(train_loader) // max(args.grad_accum, 1)) * args.epochs)

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, total_opt_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    if args.amp == "auto":
        if _has_native_bf16(device):
            amp_mode = "bf16"
        elif device.type == "cuda":
            amp_mode = "fp16"
        else:
            amp_mode = "none"
    else:
        amp_mode = args.amp

    amp_dtype = torch.bfloat16 if amp_mode == "bf16" else (torch.float16 if amp_mode == "fp16" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_mode == "fp16" and device.type == "cuda"))
    print(f"Device={device} | amp={amp_mode} (requested={args.amp})", flush=True)

    start_epoch = 0
    global_step = 0
    best_val_mae = float("inf")
    last_ckpt = args.out_dir / "last.pt"

    if args.resume == "auto" and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        _restore_rng_state(ckpt.get("rng_state", {}))
        start_epoch = int(ckpt["epoch"]) + (0 if ckpt.get("mid_epoch", False) else 1)
        global_step = int(ckpt.get("global_step", 0))
        best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
        print(
            f"Resumed cleanly at epoch {start_epoch}, step {global_step} "
            f"(best_val_mae={best_val_mae:.3f}px, model_finite={_all_finite(model)}, ema_finite={_all_finite(ema_model)})",
            flush=True,
        )

    # Graceful SLURM wall-time signal handler (--signal=B:USR1@300)
    stop_requested = {"flag": False}

    def _handle_sigusr1(signum, _frame):
        print(f"[Signal {signum}] SLURM wall-time approaching — saving full checkpoint and exiting!", flush=True)
        stop_requested["flag"] = True

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handle_sigusr1)

    def _save_state(path: Path, ep: int, mid_epoch: bool = False) -> None:
        torch.save(
            {
                "epoch": ep,
                "mid_epoch": mid_epoch,
                "global_step": global_step,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_state": _capture_rng_state(),
                "best_val_mae": best_val_mae,
                "backbone": args.backbone,
                "img_width": args.img_width,
                "img_height": args.img_height,
            },
            path,
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        tr_loss, tr_mae, tr_yce, tr_inst, tr_cens, steps = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(batch["panel_input"], batch["swatch_rgb"], batch["has_swatch"])
            # Compute all losses strictly in FP32 to prevent fp16 underflow/overflow
            with torch.amp.autocast(device_type=device.type, enabled=False):
                loss, m = criterion(out, batch)

            if not torch.isfinite(loss):
                n_restored = _restore_nonfinite_buffers(model, ema_model)
                print(
                    f"[WARN] Non-finite loss at epoch {epoch+1} batch {b_idx}; skipping batch "
                    f"(restored {n_restored} BN buffer(s)).",
                    flush=True,
                )
                # Explicitly release the forward autograd graph before the next batch so
                # two forward graphs never coexist in VRAM on an 11 GB GPU!
                del out, loss, m, batch
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue

            scaled_loss = loss / float(args.grad_accum)
            scaler.scale(scaled_loss).backward()
            del out, loss, scaled_loss, batch

            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    did_step = scaler.get_scale() >= scale_before
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(grad_norm):
                        optimizer.step()
                        did_step = True
                    else:
                        print(f"[WARN] Non-finite grad_norm at epoch {epoch+1} batch {b_idx}; skipping step.", flush=True)
                        did_step = False
                optimizer.zero_grad(set_to_none=True)
                if did_step:
                    scheduler.step()
                    _update_ema(ema_model, model, decay=0.995)
                    global_step += 1

            tr_loss += m["loss"]
            tr_mae += m["y_mae_px"]
            tr_yce += m["l_y_ce"]
            tr_inst += m["l_inst"]
            tr_cens += m["l_cens"]
            steps += 1

            if (b_idx + 1) % 500 == 0:
                cur_lr = optimizer.param_groups[0]["lr"]
                cur_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
                print(
                    f"  [Ep {epoch+1:03d} | {b_idx+1}/{len(train_loader)}] "
                    f"loss={tr_loss/steps:.3f} yCE={tr_yce/steps:.2f} inst={tr_inst/steps:.2f} "
                    f"yMAE={tr_mae/steps:.2f}px lr={cur_lr:.2e} scale={cur_sc:.0f}",
                    flush=True,
                )

            if stop_requested["flag"]:
                if _all_finite(model) and _all_finite(ema_model):
                    _save_state(last_ckpt, epoch, mid_epoch=True)
                else:
                    print("[WARN] Non-finite weights/buffers at SIGUSR1; refusing to overwrite last.pt.", flush=True)
                sys.exit(0)

        # Evaluate EMA model strictly in FP32 to prevent fp16 activation overflow during val
        ema_model.eval()
        va_loss, va_mae, va_steps, va_nonfinite = 0.0, 0.0, 0, 0
        with torch.no_grad():
            for vb_idx, batch in enumerate(val_loader):
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    out = ema_model(batch["panel_input"].float(), batch["swatch_rgb"].float(), batch["has_swatch"].float())
                    _, m = criterion(out, batch)
                if not (np.isfinite(m["loss"]) and np.isfinite(m["y_mae_px"])):
                    va_nonfinite += 1
                    if va_nonfinite == 1:
                        print(
                            f"[WARN] Non-finite val batch {vb_idx} at epoch {epoch+1} "
                            f"(ema_finite={_all_finite(ema_model)}, model_finite={_all_finite(model)})",
                            flush=True,
                        )
                va_loss += m["loss"]
                va_mae += m["y_mae_px"]
                va_steps += 1

        va_mae /= max(va_steps, 1)
        n_st = max(steps, 1)
        print(
            f"Epoch {epoch+1:03d}/{args.epochs} | "
            f"loss={tr_loss/n_st:.3f} (yCE={tr_yce/n_st:.2f} inst={tr_inst/n_st:.2f} cens={tr_cens/n_st:.3f}) "
            f"train_yMAE={tr_mae/n_st:.2f}px | "
            f"ema_val_loss={va_loss/max(va_steps,1):.3f} ema_val_yMAE={va_mae:.2f}px",
            flush=True,
        )

        if np.isfinite(va_mae) and _all_finite(model) and _all_finite(ema_model):
            if va_mae < best_val_mae:
                best_val_mae = va_mae
                _save_state(args.out_dir / "best.pt", epoch, mid_epoch=False)
            _save_state(last_ckpt, epoch, mid_epoch=False)
        else:
            print(f"[WARN] Non-finite ema_val_yMAE or model state at epoch {epoch+1}; skipping checkpoint overwrite.", flush=True)


if __name__ == "__main__":
    main()
