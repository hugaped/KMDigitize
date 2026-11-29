"""Stage 3 Dataset (v3): anisotropic 1024x512 full-fill panel crops, .tar shards, and Pass-1 instance maps."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from kmdigitize.data_gen.sharding import ShardedSampleIndex


def _anisotropic_crop(
    img: Image.Image,
    crop_box: tuple[float, float, float, float],
    out_w: int,
    out_h: int,
    resample: Image.Resampling,
) -> tuple[Image.Image, float, float, int, int]:
    """Crop plot panel and stretch anisotropically to fill (out_w, out_h) with ZERO wasted padding.

    Returns (resized_img, scale_x, scale_y, crop_x0, crop_y0).
    """
    x1, y1, x2, y2 = crop_box
    x0 = max(0, int(np.floor(x1)))
    y0 = max(0, int(np.floor(y1)))
    x1_i = min(img.width, max(x0 + 4, int(np.ceil(x2))))
    y1_i = min(img.height, max(y0 + 4, int(np.ceil(y2))))
    sub = img.crop((x0, y0, x1_i, y1_i))
    sw, sh = sub.size
    resized = sub.resize((out_w, out_h), resample=resample)
    return resized, float(out_w) / float(sw), float(out_h) / float(sh), x0, y0


def build_column_targets_from_steps(
    steps_px_panel: list[tuple[float, float]],
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert exact panel-space (x, y) step vertices into continuous column targets."""
    y_col = np.zeros(out_w, dtype=np.float32)
    exist_col = np.zeros(out_w, dtype=np.float32)
    drop_col = np.zeros(out_w, dtype=np.float32)

    if len(steps_px_panel) < 2:
        return y_col, exist_col, drop_col

    pts = sorted(steps_px_panel, key=lambda p: p[0])
    x_min = max(0, int(np.floor(pts[0][0])))
    x_max = min(out_w - 1, int(np.ceil(pts[-1][0])))

    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)

    for col in range(x_min, x_max + 1):
        idx = int(np.searchsorted(xs, float(col), side="right")) - 1
        idx = max(0, min(idx, len(ys) - 1))
        y_col[col] = float(np.clip(ys[idx], 0.0, out_h - 1.0))
        exist_col[col] = 1.0

    grid_x = np.arange(out_w, dtype=np.float32)
    for i in range(1, len(pts)):
        if abs(ys[i] - ys[i - 1]) > 0.35:
            x_d = float(np.clip(xs[i], 0.0, out_w - 1.0))
            drop_col = np.maximum(drop_col, np.exp(-0.5 * ((grid_x - x_d) / 1.2) ** 2))

    return y_col, exist_col, drop_col


def render_censor_targets(
    censor_pts_panel: list[tuple[float, float, int]],
    out_w: int,
    out_h: int,
    sigma: float = 2.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Render Gaussian keypoint peak heatmap AND integral-preserving local density map."""
    hm = np.zeros((out_h, out_w), dtype=np.float32)
    density = np.zeros((out_h, out_w), dtype=np.float32)
    if not censor_pts_panel:
        return hm, density

    rad = int(np.ceil(3.5 * sigma))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
    kern = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma))
    kern_norm = kern / float(np.sum(kern))

    for px, py, count in censor_pts_panel:
        cx, cy = int(round(px)), int(round(py))
        if cx < 0 or cx >= out_w or cy < 0 or cy >= out_h:
            continue
        x0, x1 = max(0, cx - rad), min(out_w, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(out_h, cy + rad + 1)
        kx0, kx1 = x0 - (cx - rad), x1 - (cx - rad)
        ky0, ky1 = y0 - (cy - rad), y1 - (cy - rad)
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], kern[ky0:ky1, kx0:kx1])
        density[y0:y1, x0:x1] += float(max(1, count)) * kern_norm[ky0:ky1, kx0:kx1]

    return hm, density


class KMCurveDataset:
    """Dataset reading .tar shards OR loose folders with anisotropic (W, H) full-fill crops."""

    def __init__(
        self,
        index: ShardedSampleIndex,
        indices: Optional[list[int]] = None,
        img_width: int = 1024,
        img_height: int = 512,
        swatch_size: tuple[int, int] = (32, 64),
        is_train: bool = True,
        swatch_dropout_prob: float = 0.45,
    ) -> None:
        self.index = index
        self.indices = indices if indices is not None else list(range(len(index)))
        self.img_w = img_width
        self.img_h = img_height
        self.swatch_h, self.swatch_w = swatch_size
        self.is_train = is_train
        self.swatch_dropout_prob = swatch_dropout_prob
        self.rng = np.random.default_rng(12345)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict[str, Any]:
        img, meta, arm_masks, _censor_kps, nuis = self.index.load(self.indices[pos])

        arm_idx = int(self.rng.integers(0, len(meta.arms))) if self.is_train else 0
        arm = meta.arms[arm_idx]

        p = meta.layout.plot_panel
        jx = float(self.rng.uniform(-6.0, 6.0)) if self.is_train else 0.0
        jy = float(self.rng.uniform(-6.0, 6.0)) if self.is_train else 0.0
        crop_box = (
            max(0.0, p.x1 - 6.0 + jx),
            max(0.0, p.y1 - 6.0 + jy),
            min(float(meta.image_width), p.x2 + 6.0 + jx),
            min(float(meta.image_height), p.y2 + 6.0 + jy),
        )

        panel_img, sx, sy, cx0, cy0 = _anisotropic_crop(
            img, crop_box, self.img_w, self.img_h, resample=Image.Resampling.BILINEAR
        )
        arm_m_img, _, _, _, _ = _anisotropic_crop(
            Image.fromarray(arm_masks[arm_idx] * 255, mode="L"),
            crop_box, self.img_w, self.img_h, resample=Image.Resampling.NEAREST,
        )
        all_m = (np.max(arm_masks, axis=0) > 0).astype(np.uint8) * 255
        all_m_img, _, _, _, _ = _anisotropic_crop(
            Image.fromarray(all_m, mode="L"),
            crop_box, self.img_w, self.img_h, resample=Image.Resampling.NEAREST,
        )
        nuis_img, _, _, _, _ = _anisotropic_crop(
            Image.fromarray((nuis > 0).astype(np.uint8) * 255, mode="L"),
            crop_box, self.img_w, self.img_h, resample=Image.Resampling.NEAREST,
        )

        # Build integer instance label map (0=bg, 1..K=non-overlapping exclusive arm pixels; -1=overlap ignore)
        inst_map = np.zeros((self.img_h, self.img_w), dtype=np.int64)
        overlap_cnt = np.zeros((self.img_h, self.img_w), dtype=np.int32)
        for k in range(len(meta.arms)):
            km_img, _, _, _, _ = _anisotropic_crop(
                Image.fromarray((arm_masks[k] > 0).astype(np.uint8) * 255, mode="L"),
                crop_box, self.img_w, self.img_h, resample=Image.Resampling.NEAREST,
            )
            km_bool = np.asarray(km_img) > 127
            inst_map[km_bool] = k + 1
            overlap_cnt[km_bool] += 1
        inst_map[overlap_cnt > 1] = -1  # Ignore overlapping pixels in discriminative embedding loss

        def to_panel(px: float, py: float) -> tuple[float, float]:
            return (px - cx0) * sx, (py - cy0) * sy

        steps_panel = [to_panel(px, py) for px, py in arm.steps_px]
        cens_panel = [(*to_panel(cp.px_x, cp.px_y), cp.n_censor) for cp in arm.censoring]

        y_col, exist_col, drop_col = build_column_targets_from_steps(steps_panel, self.img_w, self.img_h)
        cens_hm, cens_dens = render_censor_targets(cens_panel, self.img_w, self.img_h)

        # Dual-mode conditioning: legend swatch OR swatch-free spatial seed
        use_swatch = (
            arm.legend_swatch_box is not None
            and (not self.is_train or self.rng.random() > self.swatch_dropout_prob)
        )
        if use_swatch and arm.legend_swatch_box is not None:
            sb = arm.legend_swatch_box
            sw_crop = img.crop(
                (
                    max(0, int(np.floor(sb.x1))),
                    max(0, int(np.floor(sb.y1))),
                    min(img.width, max(int(np.floor(sb.x1)) + 2, int(np.ceil(sb.x2)))),
                    min(img.height, max(int(np.floor(sb.y1)) + 2, int(np.ceil(sb.y2)))),
                )
            ).resize((self.swatch_w, self.swatch_h), resample=Image.Resampling.BILINEAR)
            swatch_arr = np.asarray(sw_crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
            has_swatch = 1.0
        else:
            swatch_arr = np.zeros((3, self.swatch_h, self.swatch_w), dtype=np.float32)
            has_swatch = 0.0

        seed_map = np.zeros((1, self.img_h, self.img_w), dtype=np.float32)
        if steps_panel and (not use_swatch or self.rng.random() < 0.5):
            seed_idx = int(self.rng.integers(max(0, len(steps_panel) // 3), len(steps_panel)))
            seed_x, seed_y = steps_panel[seed_idx]
            sm, _ = render_censor_targets([(seed_x, seed_y, 1)], self.img_w, self.img_h, sigma=5.0)
            seed_map[0] = sm

        panel_arr = np.asarray(panel_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        panel_input = np.concatenate([panel_arr, seed_map], axis=0)

        return {
            "panel_input": panel_input,                                               # (4, H, W)
            "swatch_rgb": swatch_arr,                                                 # (3, 32, 64)
            "has_swatch": np.float32(has_swatch),
            "is_cuminc": np.float32(1.0 if meta.curve_type == "cuminc" else 0.0),
            "arm_mask": (np.asarray(arm_m_img, dtype=np.float32) > 127.0).astype(np.float32)[None],      # (1, H, W)
            "inst_map": inst_map,                                                     # (H, W) int64
            "y_col": y_col,                                                           # (W,)
            "exist_col": exist_col,                                                   # (W,)
            "drop_col": drop_col,                                                     # (W,)
            "censor_hm": cens_hm[None],                                               # (1, H, W)
            "censor_dens": cens_dens[None],                                           # (1, H, W)
            "all_curves": (np.asarray(all_m_img, dtype=np.float32) > 127.0).astype(np.float32)[None],    # (1, H, W)
            "nuisance_mask": (np.asarray(nuis_img, dtype=np.float32) > 127.0).astype(np.float32)[None],  # (1, H, W)
        }
