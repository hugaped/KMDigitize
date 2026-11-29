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
    """Combined v3 Stage 3 loss: Gaussian-bin CE + clDice + monotonicity + Pass-1 instance loss."""

    def __init__(self, y_bin_sigma_px: float = 1.5) -> None:
        super().__init__()
        self.y_bin_sigma_px = y_bin_sigma_px

    def forward(
        self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        H = out["curve_logits"].shape[2]
        exist = batch["exist_col"]
        denom = exist.sum().clamp_min(1.0)

        # 1. Topology-preserving curve mask loss
        l_mask = focal_bce_loss(out["curve_logits"], batch["arm_mask"]) + 0.5 * soft_cldice_loss(
            out["curve_logits"], batch["arm_mask"]
        )

        # 2. Unbiased Gaussian-smoothed y-bin Cross-Entropy (replaces biased global soft-argmax Huber!)
        l_y_ce = gaussian_bin_ce_loss(out["col_y_logits"], batch["y_col"], exist, sigma_px=self.y_bin_sigma_px)

        # 3. Differentiable monotonicity regularizer on local-window expectation
        dy = out["y_hat_col"][:, 1:] - out["y_hat_col"][:, :-1]
        both_exist = exist[:, 1:] * exist[:, :-1]
        is_cuminc = batch["is_cuminc"].view(-1, 1)
        viol = torch.where(is_cuminc > 0.5, F.relu(dy), F.relu(-dy))
        l_mono = ((viol / H) * both_exist).sum() / both_exist.sum().clamp_min(1.0)

        # 4. Presence & explicit step-drop heads
        l_exist = F.binary_cross_entropy_with_logits(out["exist_col_logits"].float(), exist.float())
        l_drop = focal_bce_loss(out["drop_col_logits"], batch["drop_col"], alpha=0.85, gamma=2.0)

        # 5. Dual censoring (keypoint heatmap + scale-balanced integral count density)
        l_cens_hm = focal_bce_loss(out["censor_hm_logits"], batch["censor_hm"], alpha=0.90, gamma=2.0)
        pred_dens_f = out["censor_dens"].float()
        true_dens_f = batch["censor_dens"].float()
        pred_cnt = pred_dens_f.sum(dim=(1, 2, 3))
        true_cnt = true_dens_f.sum(dim=(1, 2, 3))
        l_cens_cnt = (
            F.smooth_l1_loss(torch.log1p(pred_cnt), torch.log1p(true_cnt), beta=0.5)
            + F.mse_loss(pred_dens_f, true_dens_f) * 100.0
        )

        # 6. Auxiliary clutter suppression + Pass-1 discriminative arm embeddings
        aux_target = torch.cat([batch["all_curves"].float(), batch["nuisance_mask"].float()], dim=1)
        l_aux = focal_bce_loss(out["aux_logits"], aux_target, alpha=0.70, gamma=2.0)
        l_inst = discriminative_instance_loss(out["inst_embed"].float(), batch["inst_map"])

        total = (
            1.0 * l_mask
            + 1.5 * l_y_ce
            + 3.0 * l_mono
            + 0.5 * l_exist
            + 1.0 * l_drop
            + 1.5 * l_cens_hm
            + 0.5 * l_cens_cnt
            + 0.4 * l_aux
            + 0.8 * l_inst
        )

        y_mae_px = (torch.abs(out["y_hat_col"] - batch["y_col"]) * exist).sum() / denom
        metrics = {
            "loss": float(total.detach().item()),
            "y_mae_px": float(y_mae_px.detach().item()),
            "l_y_ce": float(l_y_ce.detach().item()),
            "l_inst": float(l_inst.detach().item()),
            "l_cens": float(l_cens_hm.detach().item()),
        }
        return total, metrics
