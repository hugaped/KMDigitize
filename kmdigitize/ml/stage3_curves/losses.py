"""Physics- and topology-aware Stage 3 losses (v3): Gaussian-bin CE, clDice, discriminative arm embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_skel(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    img1 = _soft_dilate(_soft_erode(img))
    skel = F.relu(img - img1)
    for _ in range(iters - 1):
        img = _soft_erode(img)
        img1 = _soft_dilate(_soft_erode(img))
        skel = skel + F.relu(img - img1) * (1.0 - skel)
    return skel


def soft_cldice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits.float())
    targets = targets.float()
    skel_pred = _soft_skel(probs, iters=3)
    skel_true = _soft_skel(targets, iters=3)
    tprec = ((skel_pred * targets).sum(dim=(1, 2, 3)) + eps) / (skel_pred.sum(dim=(1, 2, 3)) + eps)
    tsens = ((skel_true * probs).sum(dim=(1, 2, 3)) + eps) / (skel_true.sum(dim=(1, 2, 3)) + eps)
    return (1.0 - (2.0 * tprec * tsens) / (tprec + tsens + eps)).mean()


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    pt = torch.exp(-bce)
    w = alpha * targets_f + (1.0 - alpha) * (1.0 - targets_f)
    return (w * ((1.0 - pt) ** gamma) * bce).mean()


def centernet_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Penalty-reduced CenterNet focal loss normalized by positive peak count (NOT H*W).

    Eliminates gradient starvation on ultra-sparse 2D censoring keypoints (<0.05% positives).
    """
    logits_f = logits.float().clamp(-20.0, 20.0)
    targets_f = targets.float().clamp(0.0, 1.0)
    probs = torch.sigmoid(logits_f).clamp(eps, 1.0 - eps)

    pos_mask = targets_f >= 0.99
    neg_mask = ~pos_mask

    log_p = -F.softplus(-logits_f)
    log_1mp = -F.softplus(logits_f)

    pos_loss = -((1.0 - probs) ** alpha) * log_p * pos_mask.float()
    neg_weights = (1.0 - targets_f).clamp_min(0.0) ** beta
    neg_loss = -(probs ** alpha) * neg_weights * log_1mp * neg_mask.float()

    num_pos = pos_mask.float().sum()
    if float(num_pos.item()) < 1.0:
        return neg_loss.sum() / float(max(1, logits_f.shape[0]) * 10.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos.clamp_min(1.0)


def censor_keypoint_prf1(
    censor_hm_logits: torch.Tensor,
    censor_hm_target: torch.Tensor,
    thresh: float = 0.35,
    nms_kernel: int = 5,
    match_radius_px: float = 5.0,
) -> tuple[int, int, int]:
    """Compute greedy-matched (TP, FP, FN) for 2D censoring keypoint peaks within match_radius_px."""
    with torch.no_grad():
        probs = torch.sigmoid(censor_hm_logits.float())
        pad = nms_kernel // 2
        pred_max = F.max_pool2d(probs, kernel_size=nms_kernel, stride=1, padding=pad)
        pred_peaks = (probs == pred_max) & (probs >= thresh)

        tgt = censor_hm_target.float()
        tgt_max = F.max_pool2d(tgt, kernel_size=nms_kernel, stride=1, padding=pad)
        gt_peaks = (tgt == tgt_max) & (tgt >= 0.99)

        tp_tot, fp_tot, fn_tot = 0, 0, 0
        r2 = float(match_radius_px) ** 2
        bsz = probs.shape[0]
        for b in range(bsz):
            py, px = torch.where(pred_peaks[b, 0])
            gy, gx = torch.where(gt_peaks[b, 0])
            n_p = int(px.numel())
            n_g = int(gx.numel())
            if n_p == 0:
                fn_tot += n_g
                continue
            if n_g == 0:
                fp_tot += n_p
                continue

            # Sort predicted peaks by descending confidence; cap matching work at top 512 peaks
            scores = probs[b, 0, py, px]
            order = torch.argsort(scores, descending=True)
            n_eval = min(n_p, 512)
            order = order[:n_eval]
            px_l = px[order].float().cpu().numpy()
            py_l = py[order].float().cpu().numpy()
            gx_l = gx.float().cpu().numpy()
            gy_l = gy.float().cpu().numpy()

            matched_gt = [False] * n_g
            tp = 0
            for i in range(n_eval):
                best_j = -1
                best_d2 = r2 + 1.0
                for j in range(n_g):
                    if matched_gt[j]:
                        continue
                    d2 = float((px_l[i] - gx_l[j]) ** 2 + (py_l[i] - gy_l[j]) ** 2)
                    if d2 <= r2 and d2 < best_d2:
                        best_d2 = d2
                        best_j = j
                if best_j >= 0:
                    matched_gt[best_j] = True
                    tp += 1
            tp_tot += tp
            fp_tot += n_p - tp
            fn_tot += n_g - tp
        return tp_tot, fp_tot, fn_tot


def gaussian_bin_ce_loss(
    col_y_logits: torch.Tensor,
    y_col: torch.Tensor,
    exist_col: torch.Tensor,
    sigma_px: float = 1.5,
) -> torch.Tensor:
    """Unbiased Cross-Entropy over Gaussian-smoothed y-bins (eliminates bimodal midpoint bias!)."""
    logits_f = col_y_logits.float()
    _, H, _ = logits_f.shape
    y_grid = torch.arange(H, device=logits_f.device, dtype=torch.float32).view(1, H, 1)
    target_dist = torch.exp(-0.5 * ((y_grid - y_col.float().unsqueeze(1)) / sigma_px) ** 2)
    target_dist = target_dist / target_dist.sum(dim=1, keepdim=True).clamp_min(1e-6)
    log_p = F.log_softmax(logits_f, dim=1)
    ce_col = -(target_dist * log_p).sum(dim=1)  # (B, W)
    exist_f = exist_col.float()
    return (ce_col * exist_f).sum() / exist_f.sum().clamp_min(1.0)


def discriminative_instance_loss(
    inst_embed: torch.Tensor,
    inst_map: torch.Tensor,
    delta_var: float = 0.25,
    delta_dist: float = 1.1,
) -> torch.Tensor:
    """De Brabandere pull-push loss separating distinct arms in L2-normalized 8-D embedding space."""
    inst_f = inst_embed.float()
    B, D, _, _ = inst_f.shape
    total_loss = inst_f.new_tensor(0.0)
    valid_b = 0

    for b in range(B):
        emb = inst_f[b].view(D, -1)   # (D, HW)
        lbl = inst_map[b].view(-1)    # (HW,)
        arm_ids = [int(a) for a in torch.unique(lbl).tolist() if a > 0]
        if not arm_ids:
            continue

        means = []
        l_var = emb.new_tensor(0.0)
        for aid in arm_ids:
            pts = emb[:, lbl == aid]
            if pts.shape[1] < 4:
                continue
            mu = F.normalize(pts.mean(dim=1, keepdim=True), p=2, dim=0, eps=1e-6)
            means.append(mu.squeeze(1))
            # Safe squared-L2 norm avoids sqrt(0) gradient NaN when pts == mu!
            sq_dists = ((pts - mu) ** 2).sum(dim=0)
            dists = torch.sqrt(sq_dists.clamp_min(1e-8))
            l_var = l_var + (F.relu(dists - delta_var) ** 2).mean()

        if not means:
            continue
        l_var = l_var / len(means)

        l_dist = emb.new_tensor(0.0)
        if len(means) >= 2:
            M = torch.stack(means, dim=0)  # (K, D)
            diff = M.unsqueeze(1) - M.unsqueeze(0)
            pdist = torch.sqrt((diff ** 2).sum(dim=-1).clamp_min(1e-8))
            eye_mask = ~torch.eye(len(means), dtype=torch.bool, device=emb.device)
            l_dist = (F.relu(delta_dist - pdist[eye_mask]) ** 2).mean()

        total_loss = total_loss + l_var + l_dist
        valid_b += 1

    return total_loss / max(valid_b, 1)


class KMMultiTaskLoss(nn.Module):
    """Combined v3.1 Stage 3 loss: Gaussian-bin CE + clDice + CenterNet censoring + Pass-1 masking."""

    def __init__(self, y_bin_sigma_px: float = 1.5) -> None:
        super().__init__()
        self.y_bin_sigma_px = y_bin_sigma_px

    def forward(
        self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        H = out["curve_logits"].shape[2]
        bsz = out["curve_logits"].shape[0]
        zero = out["curve_logits"].float().sum() * 0.0

        is_pass1 = batch.get("is_pass1")
        if is_pass1 is None:
            arm_valid = torch.ones(bsz, dtype=torch.bool, device=out["curve_logits"].device)
        else:
            arm_valid = is_pass1.view(-1) < 0.5
        n_arm = int(arm_valid.sum().item())

        if n_arm > 0:
            curve_logits = out["curve_logits"][arm_valid]
            col_y_logits = out["col_y_logits"][arm_valid]
            y_hat_col = out["y_hat_col"][arm_valid]
            exist_col_logits = out["exist_col_logits"][arm_valid]
            drop_col_logits = out["drop_col_logits"][arm_valid]
            censor_hm_logits = out["censor_hm_logits"][arm_valid]
            censor_dens = out["censor_dens"][arm_valid]

            arm_mask = batch["arm_mask"][arm_valid]
            y_col = batch["y_col"][arm_valid]
            exist = batch["exist_col"][arm_valid]
            drop_col = batch["drop_col"][arm_valid]
            is_cuminc = batch["is_cuminc"][arm_valid].view(-1, 1)
            censor_hm_tgt = batch["censor_hm"][arm_valid]
            censor_dens_tgt = batch["censor_dens"][arm_valid]

            denom = exist.sum().clamp_min(1.0)

            # 1. Topology-preserving curve mask loss
            l_mask = focal_bce_loss(curve_logits, arm_mask) + 0.5 * soft_cldice_loss(curve_logits, arm_mask)

            # 2. Unbiased Gaussian-smoothed y-bin Cross-Entropy
            l_y_ce = gaussian_bin_ce_loss(col_y_logits, y_col, exist, sigma_px=self.y_bin_sigma_px)

            # 3. Differentiable monotonicity regularizer on local-window expectation
            dy = y_hat_col[:, 1:] - y_hat_col[:, :-1]
            both_exist = exist[:, 1:] * exist[:, :-1]
            viol = torch.where(is_cuminc > 0.5, F.relu(dy), F.relu(-dy))
            l_mono = ((viol / H) * both_exist).sum() / both_exist.sum().clamp_min(1.0)

            # 4. Presence & explicit step-drop heads
            l_exist = F.binary_cross_entropy_with_logits(exist_col_logits.float(), exist.float())
            l_drop = focal_bce_loss(drop_col_logits, drop_col, alpha=0.85, gamma=2.0)

            # 5. Dual censoring: CenterNet positive-normalized focal loss + global & 32x32 local tile count loss
            l_cens_hm = centernet_focal_loss(censor_hm_logits, censor_hm_tgt, alpha=2.0, beta=4.0)
            pred_dens_f = censor_dens.float()
            true_dens_f = censor_dens_tgt.float()
            pred_cnt = pred_dens_f.sum(dim=(1, 2, 3))
            true_cnt = true_dens_f.sum(dim=(1, 2, 3))
            l_global_cnt = F.smooth_l1_loss(torch.log1p(pred_cnt), torch.log1p(true_cnt), beta=0.5)
            # Local 32x32 tile integral counts teach fused-cluster multiplicity
            tile_k = min(32, pred_dens_f.shape[2], pred_dens_f.shape[3])
            pred_tile = F.avg_pool2d(pred_dens_f, kernel_size=tile_k, stride=tile_k) * float(tile_k * tile_k)
            true_tile = F.avg_pool2d(true_dens_f, kernel_size=tile_k, stride=tile_k) * float(tile_k * tile_k)
            l_tile = F.smooth_l1_loss(torch.log1p(pred_tile), torch.log1p(true_tile), beta=0.25, reduction="none")
            active_tiles = (true_tile > 0.05).float()
            l_local_cnt = (l_tile * (1.0 + 15.0 * active_tiles)).mean()
            l_cens_cnt = l_global_cnt + l_local_cnt

            y_mae_px = float(((torch.abs(y_hat_col.float() - y_col.float()) * exist.float()).sum() / denom).detach().item())
        else:
            l_mask = l_y_ce = l_mono = l_exist = l_drop = l_cens_hm = l_cens_cnt = zero
            y_mae_px = float("nan")

        # 6. Auxiliary clutter suppression + Pass-1 discriminative arm embeddings (supervised on ALL samples, incl. Pass-1!)
        aux_target = torch.cat([batch["all_curves"].float(), batch["nuisance_mask"].float()], dim=1)
        l_aux = focal_bce_loss(out["aux_logits"], aux_target, alpha=0.70, gamma=2.0)
        l_inst = discriminative_instance_loss(out["inst_embed"].float(), batch["inst_map"])

        total = (
            1.0 * l_mask
            + 1.5 * l_y_ce
            + 3.0 * l_mono
            + 0.5 * l_exist
            + 1.0 * l_drop
            + 0.5 * l_cens_hm
            + 0.5 * l_cens_cnt
            + 0.5 * l_aux
            + 1.0 * l_inst
        )

        metrics = {
            "loss": float(total.detach().item()),
            "y_mae_px": y_mae_px,
            "has_arm_samples": float(n_arm),
            "l_y_ce": float(l_y_ce.detach().item()),
            "l_inst": float(l_inst.detach().item()),
            "l_cens": float(l_cens_hm.detach().item()),
            "l_cens_cnt": float(l_cens_cnt.detach().item()),
            "l_aux": float(l_aux.detach().item()),
        }
        return total, metrics
