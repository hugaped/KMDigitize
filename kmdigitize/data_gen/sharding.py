"""Compact .tar WebDataset shard writer and random-access reader for HPC Lustre/GPFS efficiency.

Packs 1,000 samples per .tar file (~145 KB/sample, 3 members per sample: .jpg, compact .json, .npz)
so 200,000 samples occupy only 200 files/inodes and stage cleanly to node-local $TMPDIR.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path
from typing import BinaryIO, Optional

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
    """Unified index supporting BOTH .tar shards and loose sample directories transparently.

    Uses compact ``(offset_data, size)`` byte spans + a fork-safe LRU file-handle cache
    (max ``max_open_tars`` open handles per worker) so DataLoader workers never duplicate
    ``TarInfo`` tables in RAM or exhaust ``ulimit -n`` across hundreds of shards.
    """

    def __init__(
        self,
        data_root: Path,
        exclude_engines: Optional[set[str]] = None,
        max_open_tars: int = 8,
    ) -> None:
        self.data_root = Path(data_root)
        self.exclude_engines = exclude_engines or set()
        self.max_open_tars = max(1, int(max_open_tars))
        # Entries: ("dir", Path) OR ("tar", tar_path, sample_id, img_member_name, json_member_name, npz_member_name)
        self.entries: list[tuple] = []
        # Parallel compact byte spans for uncompressed tar entries:
        # (img_off, img_sz, json_off, json_sz, npz_off, npz_sz) or None
        self._tar_spans: list[Optional[tuple[int, int, int, int, int, int]]] = []
        self._raw_handles: OrderedDict[Path, BinaryIO] = OrderedDict()
        self._tar_handles: OrderedDict[Path, tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]] = OrderedDict()
        self._handles_pid: int = os.getpid()
        self._scan()

    def _ensure_pid_handles(self) -> None:
        pid = os.getpid()
        if pid != self._handles_pid:
            # After os.fork(), never close parent FDs; simply drop inherited references.
            self._raw_handles = OrderedDict()
            self._tar_handles = OrderedDict()
            self._handles_pid = pid

    def close(self) -> None:
        self._ensure_pid_handles()
        for fh in self._raw_handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._raw_handles.clear()
        for tf, _ in self._tar_handles.values():
            try:
                tf.close()
            except Exception:
                pass
        self._tar_handles.clear()

    def __enter__(self) -> "ShardedSampleIndex":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _scan(self) -> None:
        tar_files = sorted(self.data_root.rglob("*.tar"))
        for tp in tar_files:
            # Prefer uncompressed tar direct-offset indexing ("r:"); fall back to auto ("r:*")
            is_uncompressed = True
            try:
                tf = tarfile.open(tp, "r:")
            except tarfile.ReadError:
                is_uncompressed = False
                tf = tarfile.open(tp, "r:*")
            with tf:
                members = {m.name: m for m in tf.getmembers()}
                stems = sorted({n[:-5] for n in members if n.endswith(".json")})
                for sid in stems:
                    img_n, json_n, npz_n = f"{sid}.jpg", f"{sid}.json", f"{sid}.npz"
                    if img_n not in members or npz_n not in members:
                        continue
                    if self.exclude_engines:
                        raw_m = tf.extractfile(members[json_n])
                        if raw_m is not None:
                            meta = SampleMetadata.model_validate_json(raw_m.read().decode("utf-8"))
                            if meta.engine in self.exclude_engines:
                                continue
                    self.entries.append(("tar", tp, sid, img_n, json_n, npz_n))
                    if is_uncompressed:
                        mi, mj, mn = members[img_n], members[json_n], members[npz_n]
                        self._tar_spans.append(
                            (mi.offset_data, mi.size, mj.offset_data, mj.size, mn.offset_data, mn.size)
                        )
                    else:
                        self._tar_spans.append(None)

        # Also scan any loose sample directories containing meta.json (never silently skip them!)
        for mp in sorted(self.data_root.rglob("meta.json")):
            if self.exclude_engines:
                meta = SampleMetadata.model_validate_json(mp.read_text(encoding="utf-8"))
                if meta.engine in self.exclude_engines:
                    continue
            self.entries.append(("dir", mp.parent))
            self._tar_spans.append(None)

    def __len__(self) -> int:
        return len(self.entries)

    def sample_id_at(self, idx: int) -> str:
        """Return stable sample_id for index ``idx`` without loading images or masks."""
        entry = self.entries[idx]
        if entry[0] == "tar":
            return str(entry[2])
        sdir: Path = entry[1]
        mp = sdir / "meta.json"
        if mp.exists():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                sid = data.get("sample_id")
                if sid:
                    return str(sid)
            except Exception:
                pass
        return str(sdir.name)

    def shard_name_at(self, idx: int) -> str:
        """Return parent shard filename (for .tar) or directory name (for loose dirs)."""
        entry = self.entries[idx]
        if entry[0] == "tar":
            return str(Path(entry[1]).name)
        return str(Path(entry[1]).parent.name)

    def _get_raw_handle(self, tp: Path) -> BinaryIO:
        self._ensure_pid_handles()
        fh = self._raw_handles.get(tp)
        if fh is not None:
            self._raw_handles.move_to_end(tp)
            return fh
        while len(self._raw_handles) >= self.max_open_tars:
            _, old_fh = self._raw_handles.popitem(last=False)
            try:
                old_fh.close()
            except Exception:
                pass
        fh = open(tp, "rb")
        self._raw_handles[tp] = fh
        return fh

    def _get_tar(self, tp: Path) -> tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]:
        self._ensure_pid_handles()
        hit = self._tar_handles.get(tp)
        if hit is not None:
            self._tar_handles.move_to_end(tp)
            return hit
        while len(self._tar_handles) >= self.max_open_tars:
            _, (old_tf, _) = self._tar_handles.popitem(last=False)
            try:
                old_tf.close()
            except Exception:
                pass
        tf = tarfile.open(tp, "r:*")
        mmap = {m.name: m for m in tf.getmembers()}
        self._tar_handles[tp] = (tf, mmap)
        return tf, mmap

    def load(
        self, idx: int
    ) -> tuple[Image.Image, SampleMetadata, np.ndarray, np.ndarray, np.ndarray]:
        """Load (RGB Image, SampleMetadata, arm_masks, censor_keypoints, nuisance_mask)."""
        entry = self.entries[idx]
        if entry[0] == "tar":
            _, tp, _, img_n, json_n, npz_n = entry
            span = self._tar_spans[idx]
            if span is not None:
                img_off, img_sz, json_off, json_sz, npz_off, npz_sz = span
                fh = self._get_raw_handle(tp)
                fh.seek(img_off)
                img_raw = fh.read(img_sz)
                fh.seek(json_off)
                json_raw = fh.read(json_sz)
                fh.seek(npz_off)
                npz_raw = fh.read(npz_sz)
            else:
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


def _sample_id_hash_unit(sample_id: str, salt: str = "kmdigitize_v1") -> float:
    """Map a sample_id deterministically into [0.0, 1.0) via BLAKE2b (order- & dataset-size invariant)."""
    digest = hashlib.blake2b(f"{salt}:{sample_id}".encode("utf-8"), digest_size=8).digest()
    return float(int.from_bytes(digest, "big")) / float(1 << 64)


def split_indices_by_sample_id(
    index: ShardedSampleIndex,
    val_fraction: float = 0.05,
    salt: str = "kmdigitize_v1",
) -> tuple[list[int], list[int]]:
    """Deterministically partition ``index`` into ``(train_indices, val_indices)`` by ``sample_id`` hash.

    Invariant to dataset growth (e.g. expanding from 60k baseline shards to 100k mixed baseline + Sprint C
    shards): no existing sample ever moves between train and val when new shards are added.
    """
    n = len(index)
    if n == 0:
        return [], []
    if n == 1:
        return [0], []

    frac = float(np.clip(val_fraction, 0.0, 1.0))
    hashed: list[tuple[float, int]] = [
        (_sample_id_hash_unit(index.sample_id_at(i), salt=salt), i) for i in range(n)
    ]
    val_indices = [i for h, i in hashed if h < frac]
    train_indices = [i for h, i in hashed if h >= frac]

    # Small-dataset safeguard (e.g. tiny unit/smoke tests where probabilistic hash may leave one side empty)
    if frac > 0.0 and not val_indices:
        min_i = min(hashed, key=lambda x: x[0])[1]
        val_indices = [min_i]
        train_indices = [i for i in train_indices if i != min_i]
    elif frac < 1.0 and not train_indices:
        max_i = max(hashed, key=lambda x: x[0])[1]
        train_indices = [max_i]
        val_indices = [i for i in val_indices if i != max_i]

    return train_indices, val_indices
