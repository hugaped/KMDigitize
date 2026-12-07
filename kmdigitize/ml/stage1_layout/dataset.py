"""Convert unified KMDigitize synthetic shards (.tar or loose) into Ultralytics YOLO format."""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

import numpy as np

from kmdigitize.data_gen.sharding import ShardedSampleIndex, _sample_id_hash_unit, split_indices_by_sample_id
from kmdigitize.schema import BBox, SampleMetadata

LAYOUT_CLASSES: list[str] = [
    "plot_panel",      # 0
    "x_axis_region",   # 1
    "y_axis_region",   # 2
    "legend_box",      # 3
    "legend_swatch",   # 4
    "risk_table_box",  # 5
    "inset_clutter",   # 6
    "x_tick_spine",    # 7 (small 12x12 box centered on exact tick-spine intersection!)
    "y_tick_spine",    # 8 (small 12x12 box centered on exact tick-spine intersection!)
]


def _box_to_yolo(box: BBox, w: int, h: int) -> tuple[float, float, float, float]:
    cx = max(0.0, min(1.0, ((box.x1 + box.x2) * 0.5) / w))
    cy = max(0.0, min(1.0, ((box.y1 + box.y2) * 0.5) / h))
    bw = max(1e-4, min(1.0, (box.x2 - box.x1) / w))
    bh = max(1e-4, min(1.0, (box.y2 - box.y1) / h))
    return cx, cy, bw, bh


def metadata_to_yolo_lines(meta: SampleMetadata, tick_box_radius: float = 6.0) -> list[str]:
    """Build normalized YOLO label lines for one sample."""
    w, h = meta.image_width, meta.image_height
    lines: list[str] = []

    def add(cls_id: int, box: BBox | None) -> None:
        if box is None or box.width < 1.0 or box.height < 1.0:
            return
        cx, cy, bw, bh = _box_to_yolo(box, w, h)
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    add(0, meta.layout.plot_panel)
    add(1, meta.layout.x_axis_region)
    add(2, meta.layout.y_axis_region)
    add(3, meta.layout.legend_box)
    for arm in meta.arms:
        add(4, arm.legend_swatch_box)
    add(5, meta.layout.risk_table_box)
    for ib in meta.layout.inset_boxes:
        add(6, ib)

    # Exact major tick-spine intersections (ignoring minor unlabelled ticks!)
    r = tick_box_radius
    for t in meta.x_ticks:
        add(
            7,
            BBox(
                x1=max(0.0, t.tick_px_x - r),
                y1=max(0.0, t.tick_px_y - r),
                x2=min(float(w), t.tick_px_x + r),
                y2=min(float(h), t.tick_px_y + r),
            ),
        )
    for t in meta.y_ticks:
        add(
            8,
            BBox(
                x1=max(0.0, t.tick_px_x - r),
                y1=max(0.0, t.tick_px_y - r),
                x2=min(float(w), t.tick_px_x + r),
                y2=min(float(h), t.tick_px_y + r),
            ),
        )

    return lines


def export_yolo_dataset(
    data_root: Path,
    yolo_out: Path,
    val_fraction: float = 0.1,
    symlink_images: bool = True,
    exclude_engines: list[str] | None = None,
    max_samples: int | None = None,
    seed: int = 42,
) -> Path:
    """Export samples from .tar shards or loose dirs under data_root into YOLO format + data.yaml.

    When running on BluePebble, point yolo_out to node-local scratch ($TMPDIR) so
    unpacked images never consume GPFS inodes.
    """
    excl_set = set(exclude_engines) if exclude_engines else None
    index = ShardedSampleIndex(Path(data_root), exclude_engines=excl_set)
    n_total = len(index)
    if n_total == 0:
        raise FileNotFoundError(f"No samples (.tar shards or meta.json) found under {data_root}")

    train_indices, val_indices = split_indices_by_sample_id(
        index, val_fraction=val_fraction, salt=f"kmdigitize_stage1_{seed}"
    )
    if max_samples is not None and max_samples < n_total:
        # Subsample deterministically across all shards via secondary sample_id hash (preserving exact split membership)
        ord_salt = f"kmdigitize_stage1_order_{seed}"
        train_indices = sorted(train_indices, key=lambda i: _sample_id_hash_unit(index.sample_id_at(i), salt=ord_salt))
        val_indices = sorted(val_indices, key=lambda i: _sample_id_hash_unit(index.sample_id_at(i), salt=ord_salt))
        n_val_cap = max(1, int(round(max_samples * val_fraction))) if max_samples > 1 and val_indices else 0
        n_val_cap = min(n_val_cap, len(val_indices))
        n_tr_cap = min(max_samples - n_val_cap, len(train_indices))
        train_indices = train_indices[:n_tr_cap]
        val_indices = val_indices[:n_val_cap]

    ordered_with_split: list[tuple[int, str]] = (
        [(idx, "train") for idx in train_indices] + [(idx, "val") for idx in val_indices]
    )

    for split in ("train", "val"):
        (yolo_out / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_out / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Group tar-backed samples by shard so each .tar is streamed sequentially once
    # (20-50x faster on GPFS/Lustre while preserving the exact sample_id-hash train/val split).
    tar_plans: dict[Path, dict[str, tuple[int, str, str, str]]] = {}
    dir_plans: list[tuple[int, str, Path]] = []

    for pos, (idx, split) in enumerate(ordered_with_split):
        entry = index.entries[int(idx)]
        if entry[0] == "dir":
            dir_plans.append((pos, split, entry[1]))
        else:
            _, tp, sid, img_n, json_n, _ = entry
            plan = tar_plans.setdefault(tp, {})
            plan[img_n] = (pos, split, sid, "img")
            plan[json_n] = (pos, split, sid, "json")

    for pos, split, sdir in dir_plans:
        meta = SampleMetadata.model_validate_json((sdir / "meta.json").read_text(encoding="utf-8"))
        stem = f"{meta.sample_id}_{pos:06d}"
        src_img = sdir / meta.image_file
        ext = src_img.suffix or ".jpg"
        dst_img = yolo_out / "images" / split / f"{stem}{ext}"
        if not dst_img.exists():
            if symlink_images:
                try:
                    dst_img.symlink_to(src_img.resolve())
                except OSError:
                    shutil.copy2(src_img, dst_img)
            else:
                shutil.copy2(src_img, dst_img)
        lbl_path = yolo_out / "labels" / split / f"{stem}.txt"
        lbl_path.write_text("\n".join(metadata_to_yolo_lines(meta)) + "\n", encoding="utf-8")

    n_shards = len(tar_plans)
    for s_idx, tp in enumerate(sorted(tar_plans.keys()), start=1):
        plan = tar_plans[tp]
        with tarfile.open(tp, "r") as tf:
            for member in tf:
                spec = plan.get(member.name)
                if spec is None:
                    continue
                pos, split, sid, kind = spec
                stem = f"{sid}_{pos:06d}"
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read()
                if kind == "img":
                    ext = Path(member.name).suffix or ".jpg"
                    dst_img = yolo_out / "images" / split / f"{stem}{ext}"
                    if not dst_img.exists():
                        dst_img.write_bytes(raw)
                else:
                    meta = SampleMetadata.model_validate_json(raw.decode("utf-8"))
                    lbl_path = yolo_out / "labels" / split / f"{stem}.txt"
                    lbl_path.write_text("\n".join(metadata_to_yolo_lines(meta)) + "\n", encoding="utf-8")
        if s_idx == 1 or s_idx % 5 == 0 or s_idx == n_shards:
            print(f"  [Stage 1 unpack] {s_idx}/{n_shards} shards unpacked ({tp.name})", flush=True)

    yaml_path = yolo_out / "data.yaml"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(LAYOUT_CLASSES))
    yaml_text = (
        f"path: {yolo_out.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n{names_block}\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path
