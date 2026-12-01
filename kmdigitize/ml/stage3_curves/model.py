"""Dual-mode Stage 3 Network (v3): Anisotropic FPN-UNet + Pass-1 Discriminative Arm Discovery + FiLM Conditioning."""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None     # type: ignore[assignment]
    F = None      # type: ignore[assignment]


def propose_arm_seeds_from_pass1(
    all_curves_prob: np.ndarray,
    inst_embed: np.ndarray,
    n_arms_hint: Optional[int] = None,
    prob_thresh: float = 0.45,
    min_cluster_pixels: int = 35,
    merge_cos_thresh: float = 0.72,
) -> list[tuple[float, float]]:
    """Automatic swatch-free Pass-1 seed proposal from `all_curves_prob` (H, W) and `inst_embed` (D, H, W).

    Clusters foreground curve pixels in L2-normalized discriminative embedding space (using greedy
    farthest-point / k-means clustering informed by optional `n_arms_hint` from risk-table rows),
    then selects one high-confidence, well-separated canonical seed pixel `(x_k, y_k)` per arm!
    """
    H, W = all_curves_prob.shape
    ys, xs = np.where(all_curves_prob >= prob_thresh)
    if len(xs) < min_cluster_pixels:
        return []

    # Sample up to 4,000 curve pixels evenly across the panel for fast O(N*K) clustering
    step = max(1, len(xs) // 4000)
    xs_s = xs[::step]
    ys_s = ys[::step]
    embs = inst_embed[:, ys_s, xs_s].T.astype(np.float64)  # (N, D)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs /= np.maximum(norms, 1e-8)

    # Focus initial centers in right 70% of panel where arms are best separated (post-initial overlap!)
    sep_mask = xs_s >= int(W * 0.25)
    pool_idx = np.where(sep_mask)[0] if int(np.sum(sep_mask)) >= 20 else np.arange(len(xs_s))

    # Greedy farthest-point seeding in cosine embedding space.
    # Start at the median-y foreground pixel (not pool_idx[0], which is the topmost pixel in the panel
    # and often sits on a top-margin table border or legend swatch!), and over-cluster slightly when
    # n_arms_hint is known so small non-curve outlier blobs cannot steal a seed slot from a real arm.
    max_k = n_arms_hint if n_arms_hint is not None else 6
    search_k = min(6, max_k + 2) if n_arms_hint is not None else max_k
    init_idx = int(pool_idx[len(pool_idx) // 2])
    centers: list[np.ndarray] = [embs[init_idx]]
    for _ in range(1, search_k):
        sims = np.max(embs[pool_idx] @ np.stack(centers, axis=1), axis=1)
        farthest_local = int(np.argmin(sims))
        if n_arms_hint is None and float(sims[farthest_local]) > merge_cos_thresh:
            break
        if n_arms_hint is not None and len(centers) >= n_arms_hint and float(sims[farthest_local]) > merge_cos_thresh:
            break
        centers.append(embs[pool_idx[farthest_local]])

    C = np.stack(centers, axis=0)  # (K, D)
    # 8 iterations of spherical k-means refinement
    labels = np.zeros(len(embs), dtype=np.int32)
    for _ in range(8):
        sims = embs @ C.T
        labels = np.argmax(sims, axis=1)
        for k in range(len(C)):
            m = labels == k
            if int(np.sum(m)) >= 5:
                v = np.mean(embs[m], axis=0)
                v /= max(float(np.linalg.norm(v)), 1e-8)
                C[k] = v

    # Pick one canonical seed pixel per valid cluster: rank by cluster pixel mass when over-clustered
    # so large real KM curves always beat tiny unmasked legend swatches or table-border lines!
    scored_seeds: list[tuple[int, float, float]] = []
    sims_all = embs @ C.T
    for k in range(len(C)):
        m = np.where(labels == k)[0]
        if len(m) < max(8, min_cluster_pixels // step):
            continue
        if len(C) > 1:
            other_max = np.max(np.delete(sims_all[m], k, axis=1), axis=1)
            margins = sims_all[m, k] - other_max
        else:
            margins = sims_all[m, k]
        # Slight preference for x in [0.35W, 0.85W] to stay clear of t=0 overlap and noisy tail ends
        x_bonus = 0.15 * np.exp(-0.5 * (((xs_s[m] / max(W, 1)) - 0.60) / 0.25) ** 2)
        best_i = m[int(np.argmax(margins + x_bonus))]
        scored_seeds.append((int(len(m)), float(xs_s[best_i]), float(ys_s[best_i])))

    if n_arms_hint is not None and len(scored_seeds) > n_arms_hint:
        scored_seeds.sort(key=lambda t: t[0], reverse=True)
        scored_seeds = scored_seeds[:n_arms_hint]

    seeds: list[tuple[float, float]] = [(sx, sy) for _, sx, sy in scored_seeds]
    # Sort seeds top-to-bottom by y for deterministic ordering
    seeds.sort(key=lambda pt: pt[1])
    return seeds


if nn is not None:

    class ConvBNAct(nn.Module):
        def __init__(self, in_c: int, out_c: int, k: int = 3, stride: int = 1) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=k, stride=stride, padding=k // 2, bias=False),
                nn.BatchNorm2d(out_c),
                nn.GELU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)


    class SwatchConditioner(nn.Module):
        def __init__(self, embed_dim: int = 128) -> None:
            super().__init__()
            self.net = nn.Sequential(
                ConvBNAct(3, 32, stride=2),
                ConvBNAct(32, 64, stride=2),
                ConvBNAct(64, 128, stride=2),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, embed_dim),
                nn.GELU(),
            )
            self.null_embed = nn.Parameter(torch.zeros(1, embed_dim))

        def forward(self, swatch_rgb: torch.Tensor, has_swatch: torch.Tensor) -> torch.Tensor:
            emb = self.net(swatch_rgb)
            gate = has_swatch.view(-1, 1)
            return gate * emb + (1.0 - gate) * self.null_embed.expand_as(emb)


    class FiLMBlock(nn.Module):
        def __init__(self, channels: int, cond_dim: int = 128) -> None:
            super().__init__()
            self.proj = nn.Linear(cond_dim, channels * 2)
            # Zero-init so FiLM starts strictly at identity (1*feat + 0) on step 1
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

        def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            gamma, beta = self.proj(cond).chunk(2, dim=-1)
            return feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


    class KMCurveExtractorNet(nn.Module):
        """Anisotropic FPN-UNet with FiLM conditioning, Pass-1 8-D instance embeddings, and sub-pixel heads."""

        def __init__(
            self,
            backbone_name: str = "convnext_small.fb_in22k",
            pretrained: bool = True,
            dec_dim: int = 128,
            cond_dim: int = 128,
            inst_dim: int = 8,
        ) -> None:
            super().__init__()
            self.cond_enc = SwatchConditioner(embed_dim=cond_dim)

            import timm  # type: ignore[import-not-found]
            self.encoder = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                in_chans=4,
                features_only=True,
                out_indices=(0, 1, 2, 3),
            )
            chs = self.encoder.feature_info.channels()

            self.lat = nn.ModuleList([nn.Conv2d(c, dec_dim, kernel_size=1) for c in chs])
            self.films = nn.ModuleList([FiLMBlock(dec_dim, cond_dim) for _ in chs])
            self.smooth = nn.ModuleList([ConvBNAct(dec_dim, dec_dim) for _ in chs])

            self.fuse = nn.Sequential(
                ConvBNAct(dec_dim * 4, dec_dim),
                ConvBNAct(dec_dim, dec_dim),
            )

            # Lightweight stride-1 / stride-2 high-resolution skip branch so ConvNeXt's
            # stride-4 patchify stem never blurs 1-px curves, close arms, or small censoring ticks!
            hi_dim = 32
            self.hi_stem = nn.Sequential(
                ConvBNAct(4, 16, k=3),
                nn.Conv2d(16, hi_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(hi_dim),
                nn.GELU(),
            )
            self.hi_proj = nn.Conv2d(dec_dim, hi_dim, kernel_size=1, bias=False)
            self.hi_film = FiLMBlock(hi_dim, cond_dim)
            self.hi_refine = ConvBNAct(hi_dim * 2, hi_dim, k=3)

            self.curve_head = nn.Conv2d(hi_dim, 1, kernel_size=1)
            self.col_y_head = nn.Conv2d(hi_dim, 1, kernel_size=1)
            self.censor_hm_head = nn.Conv2d(hi_dim, 1, kernel_size=1)
            self.censor_dens_head = nn.Conv2d(hi_dim, 1, kernel_size=1)
            self.aux_head = nn.Conv2d(hi_dim, 2, kernel_size=1)         # [all_curves, nuisance]
            self.inst_head = nn.Conv2d(hi_dim, inst_dim, kernel_size=1) # Pass-1 arm discovery embeddings!

            # Sparse foreground prior bias init (prevents giant initial focal/density-sum loss spikes!)
            nn.init.constant_(self.curve_head.bias, -4.0)
            nn.init.constant_(self.censor_hm_head.bias, -4.5)
            nn.init.constant_(self.censor_dens_head.bias, -8.5)
            nn.init.constant_(self.aux_head.bias, -3.5)

            self.col_1d = nn.Sequential(
                nn.Conv1d(hi_dim, hi_dim, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(hi_dim, 2, kernel_size=3, padding=1),         # [exist_col, drop_col]
            )

        def forward(
            self,
            panel_input: torch.Tensor,
            swatch_rgb: torch.Tensor,
            has_swatch: torch.Tensor,
        ) -> dict[str, torch.Tensor]:
            _, _, H, W = panel_input.shape
            cond = self.cond_enc(swatch_rgb, has_swatch)
            feats = self.encoder(panel_input)

            ps = [self.films[i](self.lat[i](f), cond) for i, f in enumerate(feats)]
            for i in range(len(ps) - 2, -1, -1):
                ps[i] = ps[i] + F.interpolate(ps[i + 1], size=ps[i].shape[-2:], mode="bilinear", align_corners=False)
            ps = [self.smooth[i](p) for i, p in enumerate(ps)]

            target_sz = ps[0].shape[-2:]
            up = [F.interpolate(p, size=target_sz, mode="bilinear", align_corners=False) for p in ps]
            fused = self.fuse(torch.cat(up, dim=1))

            # Fuse semantic 1/4-res FPN with crisp 1/2-res pixel skip branch (32 ch -> ~33 MB VRAM!)
            hi_skip = self.hi_stem(panel_input)  # (B, 32, H/2, W/2)
            fused_half = F.interpolate(
                self.hi_proj(fused), size=hi_skip.shape[-2:], mode="bilinear", align_corners=False
            )
            dec_half = self.hi_film(self.hi_refine(torch.cat([fused_half, hi_skip], dim=1)), cond)

            # Apply 1x1 heads at sharp 1/2 resolution (256x512) and upsample lightweight outputs 2x to (512x1024)
            # Cast lightweight outputs to FP32 before softmax / softplus / L2-norm to prevent fp16 overflow/underflow!
            curve_logits = F.interpolate(self.curve_head(dec_half), size=(H, W), mode="bilinear", align_corners=False)
            col_y_half = self.col_y_head(dec_half).float()  # (B, 1, H/2, W/2)
            col_y_logits = F.interpolate(col_y_half, size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
            col_y_prob = F.softmax(col_y_logits, dim=1)

            # Local-window argmax + soft-argmax readout (unbiased even on bimodal crossing columns!)
            peak_y = col_y_prob.argmax(dim=1, keepdim=True)  # (B, 1, W)
            y_grid = torch.arange(H, device=dec_half.device, dtype=torch.float32).view(1, H, 1)
            local_win = (torch.abs(y_grid - peak_y.float()) <= 3.0).float()
            local_p = col_y_prob * local_win
            local_p = local_p / local_p.sum(dim=1, keepdim=True).clamp_min(1e-6)
            y_hat_col = (local_p * y_grid).sum(dim=1)  # (B, W)

            censor_hm_logits = F.interpolate(
                self.censor_hm_head(dec_half), size=(H, W), mode="bilinear", align_corners=False
            )
            censor_dens = F.softplus(
                F.interpolate(self.censor_dens_head(dec_half).float(), size=(H, W), mode="bilinear", align_corners=False).clamp(-20.0, 20.0)
            )
            aux_logits = F.interpolate(self.aux_head(dec_half), size=(H, W), mode="bilinear", align_corners=False)
            inst_embed = F.normalize(
                F.interpolate(self.inst_head(dec_half).float(), size=(H, W), mode="bilinear", align_corners=False),
                p=2,
                dim=1,
                eps=1e-6,
            )

            # Pool column features at 1/2 resolution via einsum (~16 MB), then upsample to width W
            col_y_prob_half = F.softmax(col_y_half.squeeze(1), dim=1)  # (B, H/2, W/2)
            col_feat_half = torch.einsum("bchw,bhw->bcw", dec_half.float(), col_y_prob_half)
            col_feat = F.interpolate(col_feat_half, size=W, mode="linear", align_corners=False)
            col_1d_out = self.col_1d(col_feat.to(dec_half.dtype))

            return {
                "curve_logits": curve_logits,
                "col_y_logits": col_y_logits,
                "y_hat_col": y_hat_col,
                "exist_col_logits": col_1d_out[:, 0, :],
                "drop_col_logits": col_1d_out[:, 1, :],
                "censor_hm_logits": censor_hm_logits,
                "censor_dens": censor_dens,
                "aux_logits": aux_logits,
                "inst_embed": inst_embed,
            }
