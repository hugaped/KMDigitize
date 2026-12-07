"""BluePebble GPU trainer for Stage 3 (v3): anisotropic 1024x512, EMA, grad-accum, and SIGUSR1 checkpointing."""

from __future__ import annotations

import argparse
import copy
import os
import random
import signal
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from kmdigitize.data_gen.sharding import ShardedSampleIndex, _sample_id_hash_unit, split_indices_by_sample_id
from kmdigitize.ml.stage3_curves.dataset import KMCurveDataset
from kmdigitize.ml.stage3_curves.losses import KMMultiTaskLoss, censor_keypoint_prf1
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


def compute_stage3_selection_score(val_m: dict[str, float]) -> float:
    """Pre-specified composite Stage 3 validation selection score (lower is better).

    Combines Pass-2 pixel accuracy (`score_mae`) with the Pass-1 discovery, clutter-suppression
    (`p1_aux`), instance-embedding (`p1_inst`), and censoring keypoint (`1 - c_f1`) heads so
    Sprint C checkpoint selection tracks every head targeted by fine-tuning.
    """
    score_mae = 0.5 * (float(val_m["sw_mae"]) + float(val_m["sd_mae"]))
    p1_aux = float(val_m.get("p1_aux", 0.0))
    p1_inst = float(val_m.get("p1_inst", 0.0))
    c_f1 = float(val_m.get("c_f1", 0.0))
    return score_mae + 1.0 * p1_aux + 0.5 * p1_inst + 1.5 * (1.0 - c_f1)


def halve_scheduler_lr(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    factor: float = 0.5,
) -> float:
    """Persistently scale optimizer and LambdaLR base_lrs so subsequent scheduler.step() calls keep the reduction."""
    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [float(lr) * float(factor) for lr in scheduler.base_lrs]
    for pg in optimizer.param_groups:
        pg["lr"] = float(pg["lr"]) * float(factor)
    return float(optimizer.param_groups[0]["lr"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3 v3.1 KM curve & censoring extractor.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/stage3_v2"))
    parser.add_argument("--init-weights", type=Path, default=None, help="Optional checkpoint to warm-start model/EMA weights (fresh optimizer/schedule)")
    parser.add_argument("--backbone", type=str, default="convnext_small.fb_in22k")
    parser.add_argument("--img-width", type=int, default=1024)
    parser.add_argument("--img-height", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--pass1-prob", type=float, default=0.20, help="Fraction of train samples using Pass-1 (has_swatch=0, seed_map=0)")
    parser.add_argument("--val-aux-max", type=int, default=1000, help="Max val samples for seed-only & Pass-1 aux eval passes")
    parser.add_argument("--max-consec-nonfinite", type=int, default=40, help="Abort cleanly after N consecutive non-finite batches")
    parser.add_argument("--amp", choices=["auto", "none", "fp16", "bf16"], default="auto")
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--exclude-engine", action="append", default=[], help="Exclude engine(s) for LOPO test")
    parser.add_argument("--resume", type=str, default="auto")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = ShardedSampleIndex(args.data_root, exclude_engines=set(args.exclude_engine) if args.exclude_engine else None)
    if len(index) < 2:
        raise FileNotFoundError(f"Need >= 2 samples under {args.data_root}, found {len(index)}")

    train_indices, val_indices = split_indices_by_sample_id(index, val_fraction=0.05, salt="kmdigitize_stage3_v1")
    # Order val_indices by an independent sample_id hash so val_aux_indices (<= val_aux_max) is a balanced,
    # shard-stratified sample across ALL shards (both baseline py_shard_* and sprint_c_shard_*), never just early shards!
    val_indices_shuffled = sorted(
        val_indices,
        key=lambda i: _sample_id_hash_unit(index.sample_id_at(i), salt="kmdigitize_stage3_val_order"),
    )
    val_aux_indices = val_indices_shuffled[: min(len(val_indices_shuffled), max(1, args.val_aux_max))]
    # Identify baseline-distribution val subset when mixed baseline + Sprint C shards are present (M12 forgetting check)
    base_val_indices = [i for i in val_indices_shuffled if index.shard_name_at(i).startswith("py_shard_")]
    sc_val_indices = [i for i in val_indices_shuffled if index.shard_name_at(i).startswith("sprint_c_shard_")]
    has_mixed_val = bool(base_val_indices and sc_val_indices)
    print(
        f"Deterministic sample_id-hash split: train={len(train_indices)}, val={len(val_indices)}"
        + (
            f" (baseline_val={len(base_val_indices)}, sprint_c_val={len(sc_val_indices)})"
            if has_mixed_val
            else ""
        ),
        flush=True,
    )

    train_ds = KMCurveDataset(
        index, indices=train_indices, img_width=args.img_width, img_height=args.img_height,
        is_train=True, pass1_prob=args.pass1_prob,
    )
    val_swatch_ds = KMCurveDataset(
        index, indices=val_indices, img_width=args.img_width, img_height=args.img_height,
        is_train=False, eval_mode="swatch_only",
    )
    val_seed_ds = KMCurveDataset(
        index, indices=val_aux_indices, img_width=args.img_width, img_height=args.img_height,
        is_train=False, eval_mode="seed_only",
    )
    val_pass1_ds = KMCurveDataset(
        index, indices=val_aux_indices, img_width=args.img_width, img_height=args.img_height,
        is_train=False, eval_mode="pass1",
    )
    val_base_swatch_loader = (
        DataLoader(
            KMCurveDataset(
                index,
                indices=base_val_indices[: min(len(base_val_indices), max(1, args.val_aux_max))],
                img_width=args.img_width,
                img_height=args.img_height,
                is_train=False,
                eval_mode="swatch_only",
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        if has_mixed_val
        else None
    )

    def _worker_init(worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        if info is not None and hasattr(info.dataset, "rng"):
            # torch.initial_seed() varies cleanly across both workers AND epochs!
            seed = (int(torch.initial_seed()) + worker_id * 1009) % (2**32)
            info.dataset.rng = np.random.default_rng(seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, worker_init_fn=_worker_init)
    val_swatch_loader = DataLoader(val_swatch_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    val_seed_loader = DataLoader(val_seed_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    val_pass1_loader = DataLoader(val_pass1_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    last_ckpt = args.out_dir / "last.pt"
    will_resume = args.resume == "auto" and last_ckpt.exists()
    need_pretrained = (not will_resume) and (args.init_weights is None)
    model = KMCurveExtractorNet(backbone_name=args.backbone, pretrained=need_pretrained).to(device)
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
    print(f"Device={device} | amp={amp_mode} (requested={args.amp}) | pass1_prob={args.pass1_prob:.2f}", flush=True)

    start_epoch = 0
    resume_batch = 0
    global_step = 0
    best_val_mae = float("inf")
    best_val_score = float("inf")
    warm_started = False

    if will_resume:
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema_model" in ckpt:
            ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        _restore_rng_state(ckpt.get("rng_state", {}))
        is_mid = bool(ckpt.get("mid_epoch", False))
        start_epoch = int(ckpt["epoch"]) + (0 if is_mid else 1)
        resume_batch = int(ckpt.get("resume_batch", 0)) if is_mid else 0
        global_step = int(ckpt.get("global_step", 0))
        best_val_mae = float(ckpt.get("best_val_mae", float("inf")))
        best_val_score = float(ckpt.get("best_val_score", float("inf")))
        print(
            f"Resumed cleanly at epoch {start_epoch} (batch {resume_batch}), step {global_step} "
            f"(best_val_score={best_val_score:.3f}, best_val_mae={best_val_mae:.3f}px, "
            f"model_finite={_all_finite(model)}, ema_finite={_all_finite(ema_model)})",
            flush=True,
        )
    elif args.init_weights is not None:
        if not args.init_weights.exists():
            raise FileNotFoundError(f"--init-weights checkpoint not found: {args.init_weights}")
        init_ckpt = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        state = init_ckpt.get("ema_model", init_ckpt["model"])
        model.load_state_dict(state, strict=True)
        ema_model.load_state_dict(state, strict=True)
        warm_started = True
        print(
            f"Warm-started model & EMA weights from {args.init_weights} "
            f"(fresh optimizer/schedule; model_finite={_all_finite(model)})",
            flush=True,
        )

    # Graceful SLURM wall-time signal handler (--signal=B:USR1@300 forwarded via bash trap)
    stop_requested = {"flag": False}

    def _handle_sigusr1(signum, _frame):
        print(f"[Signal {signum}] SLURM wall-time approaching — saving full checkpoint and exiting!", flush=True)
        stop_requested["flag"] = True

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handle_sigusr1)

    def _save_state(path: Path, ep: int, mid_epoch: bool = False, next_batch: int = 0) -> None:
        tmp_path = path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": ep,
                "mid_epoch": mid_epoch,
                "resume_batch": int(next_batch) if mid_epoch else 0,
                "global_step": global_step,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_state": _capture_rng_state(),
                "best_val_mae": best_val_mae,
                "best_val_score": best_val_score,
                "backbone": args.backbone,
                "img_width": args.img_width,
                "img_height": args.img_height,
            },
            tmp_path,
        )
        os.replace(tmp_path, path)

    def _eval_ema(ep_label: int) -> dict[str, float]:
        ema_model.eval()
        va_sw_loss, va_sw_mae, va_sw_steps = 0.0, 0.0, 0
        with torch.no_grad():
            for vb_idx, batch in enumerate(val_swatch_loader):
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    out = ema_model(batch["panel_input"].float(), batch["swatch_rgb"].float(), batch["has_swatch"].float())
                    _, m = criterion(out, batch)
                if not (np.isfinite(m["loss"]) and np.isfinite(m["y_mae_px"])):
                    print(f"[WARN] Non-finite swatch val batch {vb_idx} at epoch {ep_label}", flush=True)
                va_sw_loss += m["loss"]
                va_sw_mae += m["y_mae_px"]
                va_sw_steps += 1
                del out, batch

        va_sd_mae, va_sd_steps = 0.0, 0
        c_tp, c_fp, c_fn = 0, 0, 0
        with torch.no_grad():
            for batch in val_seed_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    out = ema_model(batch["panel_input"].float(), batch["swatch_rgb"].float(), batch["has_swatch"].float())
                    _, m = criterion(out, batch)
                    tp, fp, fn = censor_keypoint_prf1(out["censor_hm_logits"], batch["censor_hm"])
                    c_tp += tp
                    c_fp += fp
                    c_fn += fn
                va_sd_mae += m["y_mae_px"]
                va_sd_steps += 1
                del out, batch

        va_p1_inst, va_p1_aux, va_p1_steps = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_pass1_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    out = ema_model(batch["panel_input"].float(), batch["swatch_rgb"].float(), batch["has_swatch"].float())
                    _, m = criterion(out, batch)
                va_p1_inst += m["l_inst"]
                va_p1_aux += m["l_aux"]
                va_p1_steps += 1
                del out, batch

        va_sw_loss /= max(va_sw_steps, 1)
        va_sw_mae /= max(va_sw_steps, 1)
        va_sd_mae /= max(va_sd_steps, 1)
        va_p1_inst /= max(va_p1_steps, 1)
        va_p1_aux /= max(va_p1_steps, 1)
        c_prec = c_tp / max(1, c_tp + c_fp)
        c_rec = c_tp / max(1, c_tp + c_fn)
        c_f1 = (2.0 * c_prec * c_rec) / max(1e-8, c_prec + c_rec)
        res = {
            "val_loss": va_sw_loss,
            "sw_mae": va_sw_mae,
            "sd_mae": va_sd_mae,
            "p1_inst": va_p1_inst,
            "p1_aux": va_p1_aux,
            "c_prec": c_prec,
            "c_rec": c_rec,
            "c_f1": c_f1,
        }
        res["composite"] = compute_stage3_selection_score(res)
        if val_base_swatch_loader is not None:
            b_loss, b_mae, b_steps = 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_base_swatch_loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        out = ema_model(batch["panel_input"].float(), batch["swatch_rgb"].float(), batch["has_swatch"].float())
                        _, m = criterion(out, batch)
                    b_loss += m["loss"]
                    b_mae += m["y_mae_px"]
                    b_steps += 1
                    del out, batch
            res["base_val_loss"] = b_loss / max(b_steps, 1)
            res["base_sw_mae"] = b_mae / max(b_steps, 1)
        return res

    try:
        if warm_started and start_epoch == 0:
            base_m = _eval_ema(0)
            base_tag = (
                f" | baseline_val_loss={base_m['base_val_loss']:.3f} baseline_sw_yMAE={base_m['base_sw_mae']:.2f}px"
                if "base_sw_mae" in base_m
                else ""
            )
            print(
                f"Epoch 000/{args.epochs} [warm-start baseline] | "
                f"ema_val_loss={base_m['val_loss']:.3f} val_composite={base_m['composite']:.3f} "
                f"val_swatch_yMAE={base_m['sw_mae']:.2f}px val_seed_yMAE={base_m['sd_mae']:.2f}px "
                f"val_cens_F1={base_m['c_f1']:.3f} (P={base_m['c_prec']:.2f} R={base_m['c_rec']:.2f}) "
                f"val_p1_inst={base_m['p1_inst']:.3f} val_p1_aux={base_m['p1_aux']:.3f}{base_tag}",
                flush=True,
            )

        consec_nonfinite = 0
        ema_rollbacks = 0
        for epoch in range(start_epoch, args.epochs):
            model.train()
            tr_loss, tr_mae, tr_yce, tr_inst, tr_cens = 0.0, 0.0, 0.0, 0.0, 0.0
            steps, arm_steps = 0, 0
            optimizer.zero_grad(set_to_none=True)

            skip_until = resume_batch if epoch == start_epoch else 0
            for b_idx, batch in enumerate(train_loader):
                if b_idx < skip_until:
                    continue
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    out = model(batch["panel_input"], batch["swatch_rgb"], batch["has_swatch"])
                # Compute all losses strictly in FP32 to prevent fp16 underflow/overflow
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    loss, m = criterion(out, batch)

                if not torch.isfinite(loss):
                    consec_nonfinite += 1
                    n_restored = _restore_nonfinite_buffers(model, ema_model)
                    print(
                        f"[WARN] Non-finite loss at epoch {epoch+1} batch {b_idx} "
                        f"(consec={consec_nonfinite}/{args.max_consec_nonfinite}, restored {n_restored} BN buffer(s)).",
                        flush=True,
                    )
                    del out, loss, m, batch
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    # Circuit breaker: try rolling weights back from clean EMA once at halfway, then abort cleanly
                    # rather than burning GPU hours skipping thousands of batches!
                    if consec_nonfinite == max(5, args.max_consec_nonfinite // 2) and ema_rollbacks < 2 and _all_finite(ema_model):
                        model.load_state_dict(ema_model.state_dict())
                        new_lr = halve_scheduler_lr(optimizer, scheduler, factor=0.5)
                        ema_rollbacks += 1
                        print(
                            f"[WARN] Rolled model back to clean EMA weights and persistently halved LR "
                            f"(rollback #{ema_rollbacks}, lr={new_lr:.2e}).",
                            flush=True,
                        )
                    elif consec_nonfinite >= args.max_consec_nonfinite:
                        raise RuntimeError(
                            f"Aborting cleanly after {consec_nonfinite} consecutive non-finite batches "
                            "(clean best.pt / last.pt preserved; switch to bf16/fp32 or lower --lr)."
                        )
                    continue

                consec_nonfinite = 0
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
                tr_inst += m["l_inst"]
                steps += 1
                if m.get("has_arm_samples", 1.0) > 0.5 and np.isfinite(m["y_mae_px"]):
                    tr_mae += m["y_mae_px"]
                    tr_yce += m["l_y_ce"]
                    tr_cens += m["l_cens"]
                    arm_steps += 1

                if (b_idx + 1) % 500 == 0:
                    cur_lr = optimizer.param_groups[0]["lr"]
                    cur_sc = scaler.get_scale() if scaler.is_enabled() else 1.0
                    a_st = max(arm_steps, 1)
                    print(
                        f"  [Ep {epoch+1:03d} | {b_idx+1}/{len(train_loader)}] "
                        f"loss={tr_loss/max(steps,1):.3f} yCE={tr_yce/a_st:.2f} inst={tr_inst/max(steps,1):.2f} "
                        f"cens={tr_cens/a_st:.2f} yMAE={tr_mae/a_st:.2f}px lr={cur_lr:.2e} scale={cur_sc:.0f}",
                        flush=True,
                    )

                if stop_requested["flag"]:
                    if _all_finite(model) and _all_finite(ema_model):
                        _save_state(last_ckpt, epoch, mid_epoch=True, next_batch=b_idx + 1)
                    else:
                        print("[WARN] Non-finite weights/buffers at SIGUSR1; refusing to overwrite last.pt.", flush=True)
                    sys.exit(0)

            # Evaluate EMA model strictly in FP32 across ALL 3 real inference modes:
            # (1) swatch-only, (2) seed-only (+ unbiased seed-guided censoring F1!), (3) Pass-1 (0, 0) discovery
            val_m = _eval_ema(epoch + 1)
            va_sw_mae = val_m["sw_mae"]
            va_sd_mae = val_m["sd_mae"]

            n_st = max(steps, 1)
            a_st = max(arm_steps, 1)
            score_mae = 0.5 * (va_sw_mae + va_sd_mae)
            val_composite = float(val_m["composite"])
            base_tag = (
                f" | baseline_val_loss={val_m['base_val_loss']:.3f} baseline_sw_yMAE={val_m['base_sw_mae']:.2f}px"
                if "base_sw_mae" in val_m
                else ""
            )
            print(
                f"Epoch {epoch+1:03d}/{args.epochs} | "
                f"loss={tr_loss/n_st:.3f} (yCE={tr_yce/a_st:.2f} inst={tr_inst/n_st:.2f} cens={tr_cens/a_st:.2f}) "
                f"train_yMAE={tr_mae/a_st:.2f}px | "
                f"ema_val_loss={val_m['val_loss']:.3f} val_composite={val_composite:.3f} "
                f"val_swatch_yMAE={va_sw_mae:.2f}px val_seed_yMAE={va_sd_mae:.2f}px "
                f"val_cens_F1={val_m['c_f1']:.3f} (P={val_m['c_prec']:.2f} R={val_m['c_rec']:.2f}) "
                f"val_p1_inst={val_m['p1_inst']:.3f} val_p1_aux={val_m['p1_aux']:.3f}{base_tag}",
                flush=True,
            )

            if np.isfinite(val_composite) and np.isfinite(score_mae) and _all_finite(model) and _all_finite(ema_model):
                if score_mae < best_val_mae:
                    best_val_mae = score_mae
                if val_composite < best_val_score:
                    best_val_score = val_composite
                    _save_state(args.out_dir / "best.pt", epoch, mid_epoch=False)
                _save_state(last_ckpt, epoch, mid_epoch=False)
            else:
                print(f"[WARN] Non-finite val metric or model state at epoch {epoch+1}; skipping checkpoint overwrite.", flush=True)
    finally:
        index.close()


if __name__ == "__main__":
    main()
