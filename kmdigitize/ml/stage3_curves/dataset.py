"""Stage 3 Dataset (v3): anisotropic 1024x512 full-fill panel crops, .tar shards, and Pass-1 instance maps."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image

from kmdigitize.data_gen.degradations import _apply_rotation_sync, _rotate_point
from kmdigitize.data_gen.sharding import ShardedSampleIndex
from kmdigitize.schema import BBox


def _unexpand_rotated_bbox(
    rot_box: BBox,
    orig_angle_deg: float,
    img_w: int,
    img_h: int,
    deskew_cx: float,
    deskew_cy: float,
    old_cx: float,
    old_cy: float,
    new_w: int,
    new_h: int,
) -> BBox:
    """Invert the AABB expansion caused by rotating an axis-aligned box by orig_angle_deg.

    If an axis-aligned box of size (W_p, H_p) was rotated by angle_deg, its AABB had size
    (W_r, H_r) = (c*W_p + s*H_p, s*W_p + c*H_p). For |angle| <= 15 deg, c^2 - s^2 > 0 so
    we recover exact (W_p, H_p) and rotate the box center back by -orig_angle_deg.
    """
    bcx = 0.5 * (rot_box.x1 + rot_box.x2)
    bcy = 0.5 * (rot_box.y1 + rot_box.y2)
    ncx, ncy = _rotate_point(bcx, bcy, old_cx, old_cy, -orig_angle_deg, deskew_cx, deskew_cy)

    wr = max(2.0, rot_box.x2 - rot_box.x1)
    hr = max(2.0, rot_box.y2 - rot_box.y1)
    rad = abs(math.radians(orig_angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    det = c * c - s * s
    if det > 0.2:
        wp = max(4.0, (wr * c - hr * s) / det)
        hp = max(4.0, (hr * c - wr * s) / det)
    else:
        wp, hp = wr, hr

    return BBox(
        x1=float(np.clip(ncx - 0.5 * wp, 0.0, new_w)),
        y1=float(np.clip(ncy - 0.5 * hp, 0.0, new_h)),
        x2=float(np.clip(ncx + 0.5 * wp, 0.0, new_w)),
        y2=float(np.clip(ncy + 0.5 * hp, 0.0, new_h)),
    )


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
    residual_deg: float = 0.0,
    aniso_yx_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert exact panel-space (x, y) step vertices into continuous column targets.

    If a tiny residual tilt ``residual_deg`` (PIL CCW sign) remains after deskewing,
    horizontal plateaus slope by ``-tan(residual_deg) * (sy / sx)`` in anisotropic
    panel coordinates so ``y_col`` stays aligned with the drawn curve and ``arm_mask``.
    """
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
    slope_yx = -math.tan(math.radians(residual_deg)) * float(aniso_yx_ratio) if abs(residual_deg) > 1e-4 else 0.0

    for col in range(x_min, x_max + 1):
        idx = int(np.searchsorted(xs, float(col), side="right")) - 1
        idx = max(0, min(idx, len(ys) - 1))
        y_val = ys[idx] + slope_yx * (float(col) - xs[idx])
        y_col[col] = float(np.clip(y_val, 0.0, out_h - 1.0))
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
    """Dataset reading .tar shards OR loose folders with deskewed anisotropic (W, H) panel crops.

    Fixes applied in v3.1:
    - C1: Deskews rotated samples by ``-meta.degradation.rotation_deg`` (with optional tiny
      ``±0.35°`` training residual tilt + slope-aware ``y_col``) so ``y_col`` matches ``arm_mask``
      and Stage 1->3 inference geometry.
    - C2: Dedicated Pass-1 swatch-free discovery training batches ``(has_swatch=0, seed_map=0)``
      with ``is_pass1=1.0``, plus unbiased multi-arm deterministic evaluation modes
      (``eval_mode`` in ``{"swatch_only", "seed_only", "pass1"}``).
    """

    def __init__(
        self,
        index: ShardedSampleIndex,
        indices: Optional[list[int]] = None,
        img_width: int = 1024,
        img_height: int = 512,
        swatch_size: tuple[int, int] = (32, 64),
        is_train: bool = True,
        swatch_dropout_prob: float = 0.35,
        pass1_prob: float = 0.20,
        residual_tilt_deg: float = 0.35,
        eval_mode: Literal["swatch_only", "seed_only", "pass1"] = "swatch_only",
    ) -> None:
        self.index = index
        self.indices = indices if indices is not None else list(range(len(index)))
        self.img_w = img_width
        self.img_h = img_height
        self.swatch_h, self.swatch_w = swatch_size
        self.is_train = is_train
        self.swatch_dropout_prob = swatch_dropout_prob
        self.pass1_prob = pass1_prob
        self.residual_tilt_deg = residual_tilt_deg
        self.eval_mode = eval_mode
        self.rng = np.random.default_rng(12345)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict[str, Any]:
        img, meta, arm_masks, _censor_kps, nuis = self.index.load(self.indices[pos])

        # C1: Deskew rotated samples so Stage 3 trains on aligned horizontal plateaus matching Stage 1 deskew.
        rot_deg = float(getattr(meta.degradation, "rotation_deg", 0.0) or 0.0)
        residual_deg = 0.0
        if self.is_train and self.residual_tilt_deg > 0.0 and self.rng.random() < 0.25:
            residual_deg = float(self.rng.uniform(-self.residual_tilt_deg, self.residual_tilt_deg))

        net_rot = -rot_deg + residual_deg
        if abs(net_rot) > 0.05:
            orig_w, orig_h = img.size
            orig_panel = meta.layout.plot_panel
            orig_swatches = [a.legend_swatch_box for a in meta.arms]
            img, arm_masks, nuis_opt, meta = _apply_rotation_sync(img, arm_masks, nuis, meta, net_rot)
            nuis = nuis_opt if nuis_opt is not None else np.zeros((img.height, img.width), dtype=np.uint8)
            new_w, new_h = img.size
            # Recover tight deskewed plot_panel and swatch boxes if we inverted a stored rotation
            if abs(rot_deg) > 0.05:
                tight_p = _unexpand_rotated_bbox(
                    orig_panel, rot_deg, orig_w, orig_h,
                    new_w / 2.0, new_h / 2.0, orig_w / 2.0, orig_h / 2.0, new_w, new_h,
                )
                # Ensure all deskewed curve vertices remain inside the tight panel box
                all_xs = [px for a in meta.arms for px, _ in a.steps_px]
                all_ys = [py for a in meta.arms for _, py in a.steps_px]
                if all_xs and all_ys:
                    tight_p = BBox(
                        x1=max(0.0, min(tight_p.x1, min(all_xs) - 2.0)),
                        y1=max(0.0, min(tight_p.y1, min(all_ys) - 2.0)),
                        x2=min(float(new_w), max(tight_p.x2, max(all_xs) + 2.0)),
                        y2=min(float(new_h), max(tight_p.y2, max(all_ys) + 2.0)),
                    )
                meta.layout.plot_panel = tight_p
                for arm_i, orig_sb in enumerate(orig_swatches):
                    if orig_sb is not None:
                        meta.arms[arm_i].legend_swatch_box = _unexpand_rotated_bbox(
                            orig_sb, rot_deg, orig_w, orig_h,
                            new_w / 2.0, new_h / 2.0, orig_w / 2.0, orig_h / 2.0, new_w, new_h,
                        )

        # C2: Deterministic multi-arm cycling during validation (eliminates arm-0 bias!)
        arm_idx = int(self.rng.integers(0, len(meta.arms))) if self.is_train else (pos % len(meta.arms))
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
            Image.fromarray((arm_masks[arm_idx] > 0).astype(np.uint8) * 255, mode="L"),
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

        y_col, exist_col, drop_col = build_column_targets_from_steps(
            steps_panel,
            self.img_w,
            self.img_h,
            residual_deg=residual_deg,
            aniso_yx_ratio=(sy / max(sx, 1e-6)),
        )
        cens_hm, cens_dens = render_censor_targets(cens_panel, self.img_w, self.img_h)

        # C2: Prompt conditioning covering ALL real inference modes:
        #   1) Pass-1 discovery: (has_swatch=0, seed_map=0, is_pass1=1)
        #   2) Swatch-only:      (has_swatch=1, seed_map=0, is_pass1=0)
        #   3) Seed-only:        (has_swatch=0, seed_map=1, is_pass1=0)
        #   4) Swatch + seed:    (has_swatch=1, seed_map=1, is_pass1=0)
        is_pass1 = False
        use_swatch = False
        use_seed = False

        if self.is_train:
            if self.rng.random() < self.pass1_prob:
                is_pass1 = True
            elif arm.legend_swatch_box is not None and self.rng.random() > self.swatch_dropout_prob:
                use_swatch = True
                # Mostly swatch-only (70%), occasionally swatch+seed (30%) for interactive user clicks
                use_seed = bool(self.rng.random() < 0.30)
            else:
                use_seed = True
        else:
            if self.eval_mode == "pass1":
                is_pass1 = True
            elif self.eval_mode == "seed_only":
                use_seed = True
            else:  # "swatch_only": strict zero-seed when swatch exists; seed fallback only on swatch-free figures
                if arm.legend_swatch_box is not None:
                    use_swatch = True
                else:
                    use_seed = True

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
        if use_seed and steps_panel:
            if self.is_train:
                seed_idx = int(self.rng.integers(max(0, len(steps_panel) // 3), len(steps_panel)))
            else:
                # Deterministic mid-right seed during validation (reproducible across epochs!)
                seed_idx = min(len(steps_panel) - 1, max(0, (2 * len(steps_panel)) // 3))
            seed_x, seed_y = steps_panel[seed_idx]
            sm, _ = render_censor_targets([(seed_x, seed_y, 1)], self.img_w, self.img_h, sigma=5.0)
            seed_map[0] = sm

        panel_arr = np.asarray(panel_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        panel_input = np.concatenate([panel_arr, seed_map], axis=0)

        return {
            "panel_input": panel_input,                                               # (4, H, W)
            "swatch_rgb": swatch_arr,                                                 # (3, 32, 64)
            "has_swatch": np.float32(has_swatch),
            "is_pass1": np.float32(1.0 if is_pass1 else 0.0),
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
