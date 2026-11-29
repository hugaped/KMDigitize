"""Compact .tar WebDataset shard writer and random-access reader for HPC Lustre/GPFS efficiency.

Packs 1,000 samples per .tar file (~145 KB/sample, 3 members per sample: .jpg, compact .json, .npz)
so 200,000 samples occupy only 200 files/inodes and stage cleanly to node-local $TMPDIR.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from kmdigitize.schema import SampleMetadata


def write_sample_to_tar(
    tar: tarfile.TarFile,
    sample_id: str,
    img: Image.Image,
    meta: SampleMetadata,
    arm_masks: np.ndarray,
    censor_keypoints: np.ndarray,
    nuisance_mask: Optional[np.ndarray] = None,
    jpeg_quality: int = 90,
) -> None:
    """Append one sample (image + compact JSON + combined masks .npz) to an open TarFile."""
    # 1. JPEG image
    img_buf = io.BytesIO()
    img.convert("RGB").save(img_buf, format="JPEG", quality=jpeg_quality)
    img_bytes = img_buf.getvalue()
    ti_img = tarfile.TarInfo(name=f"{sample_id}.jpg")
    ti_img.size = len(img_bytes)
    tar.addfile(ti_img, io.BytesIO(img_bytes))

    # 2. Compact non-indented meta.json (~3-4x smaller than pretty-printed!)
    meta.image_file = f"{sample_id}.jpg"
    meta_bytes = meta.model_dump_json().encode("utf-8")
    ti_meta = tarfile.TarInfo(name=f"{sample_id}.json")
    ti_meta.size = len(meta_bytes)
    tar.addfile(ti_meta, io.BytesIO(meta_bytes))

    # 3. Single combined compressed .npz (arm_masks + censor_keypoints + nuisance_mask)
    npz_buf = io.BytesIO()
    arrays: dict[str, np.ndarray] = {
        "arm_masks": arm_masks.astype(np.uint8),
        "censor_keypoints": censor_keypoints.astype(np.float32),
    }
    if nuisance_mask is not None:
        arrays["nuisance_mask"] = nuisance_mask.astype(np.uint8)
    np.savez_compressed(npz_buf, **arrays)
    npz_bytes = npz_buf.getvalue()
    ti_npz = tarfile.TarInfo(name=f"{sample_id}.npz")
    ti_npz.size = len(npz_bytes)
    tar.addfile(ti_npz, io.BytesIO(npz_bytes))


class ShardedSampleIndex:
    """Unified index supporting BOTH .tar shards and loose sample directories transparently."""

    def __init__(self, data_root: Path, exclude_engines: Optional[set[str]] = None) -> None:
        self.data_root = Path(data_root)
        self.exclude_engines = exclude_engines or set()
        # Entries: ("dir", Path) OR ("tar", tar_path, sample_id, img_member_name, json_member_name, npz_member_name)
        self.entries: list[tuple] = []
        self._tar_handles: dict[Path, tarfile.TarFile] = {}
        self._tar_member_maps: dict[Path, dict[str, tarfile.TarInfo]] = {}
        self._scan()

    def _scan(self) -> None:
        tar_files = sorted(self.data_root.rglob("*.tar"))
        if tar_files:
            for tp in tar_files:
                with tarfile.open(tp, "r") as tf:
                    names = tf.getnames()
                    stems = sorted({n[:-5] for n in names if n.endswith(".json")})
                    name_set = set(names)
                    for sid in stems:
                        if f"{sid}.jpg" in name_set and f"{sid}.npz" in name_set:
                            if self.exclude_engines:
                                raw_m = tf.extractfile(f"{sid}.json")
                                if raw_m is not None:
                                    meta = SampleMetadata.model_validate_json(raw_m.read().decode("utf-8"))
                                    if meta.engine in self.exclude_engines:
                                        continue
                            self.entries.append(("tar", tp, sid, f"{sid}.jpg", f"{sid}.json", f"{sid}.npz"))
            return

        # Fallback: loose sample directories containing meta.json
        for mp in sorted(self.data_root.rglob("meta.json")):
            if self.exclude_engines:
                meta = SampleMetadata.model_validate_json(mp.read_text(encoding="utf-8"))
                if meta.engine in self.exclude_engines:
                    continue
            self.entries.append(("dir", mp.parent))

    def __len__(self) -> int:
        return len(self.entries)

    def _get_tar(self, tp: Path) -> tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]:
        if tp not in self._tar_handles:
            tf = tarfile.open(tp, "r")
            self._tar_handles[tp] = tf
            self._tar_member_maps[tp] = {m.name: m for m in tf.getmembers()}
        return self._tar_handles[tp], self._tar_member_maps[tp]

    def load(
        self, idx: int
    ) -> tuple[Image.Image, SampleMetadata, np.ndarray, np.ndarray, np.ndarray]:
        """Load (RGB Image, SampleMetadata, arm_masks, censor_keypoints, nuisance_mask)."""
        entry = self.entries[idx]
        if entry[0] == "tar":
            _, tp, _, img_n, json_n, npz_n = entry
            tf, mmap = self._get_tar(tp)
            img_raw = tf.extractfile(mmap[img_n]).read()  # type: ignore[union-attr]
            json_raw = tf.extractfile(mmap[json_n]).read()  # type: ignore[union-attr]
            npz_raw = tf.extractfile(mmap[npz_n]).read()  # type: ignore[union-attr]

            img = Image.open(io.BytesIO(img_raw)).convert("RGB")
            meta = SampleMetadata.model_validate_json(json_raw.decode("utf-8"))
            z = np.load(io.BytesIO(npz_raw))
            arm_masks = z["arm_masks"]
            censor_kps = z["censor_keypoints"]
            nuis = (
                z["nuisance_mask"]
                if "nuisance_mask" in z.files
                else np.zeros((meta.image_height, meta.image_width), dtype=np.uint8)
            )
            return img, meta, arm_masks, censor_kps, nuis

        sdir: Path = entry[1]
        meta = SampleMetadata.model_validate_json((sdir / "meta.json").read_text(encoding="utf-8"))
        img = Image.open(sdir / meta.image_file).convert("RGB")
        arm_masks = np.load(sdir / meta.arm_masks_file)["arm_masks"]  # type: ignore[operator]
        censor_kps = (
            np.load(sdir / meta.censor_keypoints_file)["keypoints"]
            if meta.censor_keypoints_file and (sdir / meta.censor_keypoints_file).exists()
            else np.zeros((0, 3), dtype=np.float32)
        )
        nuis = (
            np.load(sdir / meta.nuisance_mask_file)["nuisance_mask"]
            if meta.nuisance_mask_file and (sdir / meta.nuisance_mask_file).exists()
            else np.zeros((meta.image_height, meta.image_width), dtype=np.uint8)
        )
        return img, meta, arm_masks, censor_kps, nuis
