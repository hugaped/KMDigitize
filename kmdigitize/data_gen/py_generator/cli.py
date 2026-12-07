"""CLI, visual overlay verifier, and browsable HTML/contact-sheet exporter for v1.5 synthetic KM plots."""

from __future__ import annotations

import argparse
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from kmdigitize.data_gen.py_generator.render_km import generate_python_sample
from kmdigitize.data_gen.sharding import write_sample_to_tar
from kmdigitize.schema import load_sample_metadata, validate_sample_bundle


def _worker_generate(args: tuple[int, str, int, float, list[str], float, str, str | None]) -> tuple[str, list[str]]:
    idx, out_dir_str, seed, hard_prob, excl_list, cont_prob, profile, force_arch = args
    rng = np.random.default_rng(seed + idx)
    sample_id = f"py_{idx:06d}"
    hard_case = bool(rng.random() < hard_prob)
    generate_python_sample(
        sample_id=sample_id,
        rng=rng,
        out_dir=Path(out_dir_str),
        hard_case=hard_case,
        exclude_engines=set(excl_list) if excl_list else None,
        continuous_prob=cont_prob,
        profile=profile,
        force_archetype=force_arch,
    )
    errs = validate_sample_bundle(Path(out_dir_str) / sample_id)
    return sample_id, errs


def _worker_generate_in_memory(args: tuple[int, int, float, list[str], float, str, str | None]):
    idx, seed, hard_prob, excl_list, cont_prob, profile, force_arch = args
    rng = np.random.default_rng(seed + idx)
    sample_id = f"py_{seed}_{idx:06d}"
    hard_case = bool(rng.random() < hard_prob)
    img, meta, arm_masks, censor_kps, nuis = generate_python_sample(
        sample_id=sample_id,
        rng=rng,
        out_dir=None,
        hard_case=hard_case,
        exclude_engines=set(excl_list) if excl_list else None,
        continuous_prob=cont_prob,
        profile=profile,
        force_archetype=force_arch,
    )
    return sample_id, img, meta, arm_masks, censor_kps, nuis


def render_verification_overlay(sample_dir: Path, out_path: Path) -> None:
    """Draw exact ground-truth masks, tick keypoints, censoring marks, and bboxes onto image."""
    meta = load_sample_metadata(sample_dir)
    img = Image.open(sample_dir / meta.image_file).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)

    arm_masks = np.load(sample_dir / meta.arm_masks_file)["arm_masks"]  # type: ignore[operator]
    overlay_colors = [
        np.array([255, 0, 128], dtype=np.float32),
        np.array([0, 210, 255], dtype=np.float32),
        np.array([0, 220, 60], dtype=np.float32),
        np.array([255, 165, 0], dtype=np.float32),
        np.array([170, 0, 255], dtype=np.float32),
        np.array([255, 60, 60], dtype=np.float32),
    ]
    for k in range(arm_masks.shape[0]):
        m = arm_masks[k] > 0
        c = overlay_colors[k % len(overlay_colors)]
        arr[m] = 0.35 * arr[m] + 0.65 * c

    vis = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(vis)

    p = meta.layout.plot_panel
    draw.rectangle([p.x1, p.y1, p.x2, p.y2], outline=(0, 80, 255), width=2)
    if meta.layout.legend_box:
        b = meta.layout.legend_box
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(0, 180, 0), width=2)
    if meta.layout.risk_table_box:
        b = meta.layout.risk_table_box
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(160, 0, 220), width=2)
    for b in meta.layout.inset_boxes:
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(255, 120, 0), width=2)

    for tick in meta.x_ticks + meta.y_ticks:
        x, y = tick.tick_px_x, tick.tick_px_y
        draw.line([(x - 5, y), (x + 5, y)], fill=(255, 0, 0), width=2)
        draw.line([(x, y - 5), (x, y + 5)], fill=(255, 0, 0), width=2)

    for arm in meta.arms:
        if arm.legend_swatch_box:
            b = arm.legend_swatch_box
            draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=(0, 200, 180), width=2)
        for cp in arm.censoring:
            r = 3.5
            draw.ellipse([cp.px_x - r, cp.px_y - r, cp.px_x + r, cp.px_y + r], outline=(255, 220, 0), width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path)


def build_review_gallery(out_dir: Path, n_samples: int, n_overlays: int) -> None:
    """Create a self-contained HTML gallery + contact sheets for fast visual QA."""
    cards_html = []
    for i in range(n_samples):
        sid = f"py_{i:06d}"
        sdir = out_dir / sid
        if not (sdir / "meta.json").exists():
            continue
        meta = load_sample_metadata(sdir)
        tags = ", ".join(meta.difficulty_tags) if meta.difficulty_tags else "standard"
        ov_rel = f"_overlays/{sid}_overlay.png"
        ov_html = (
            f'<a href="{ov_rel}" target="_blank">Overlay</a>'
            if i < n_overlays and (out_dir / ov_rel).exists()
            else ""
        )
        cards_html.append(
            f"""
            <div class="card">
              <div class="hdr"><b>{sid}</b> &middot; {meta.engine} &middot; {meta.curve_type} ({len(meta.arms)} arms) {ov_html}</div>
              <div class="tags">{tags}</div>
              <a href="{sid}/{meta.image_file}" target="_blank">
                <img src="{sid}/{meta.image_file}" loading="lazy" />
              </a>
            </div>
            """
        )

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>KMDigitize v1.5 Sample Review Gallery ({n_samples} plots)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 18px; background: #f6f7f9; }}
  h1 {{ margin-bottom: 6px; }}
  p {{ color: #444; margin-top: 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 10px; }}
  .hdr {{ font-size: 13px; margin-bottom: 4px; }}
  .hdr a {{ float: right; color: #0066cc; text-decoration: none; }}
  .tags {{ font-size: 11px; color: #666; margin-bottom: 6px; min-height: 15px; }}
  img {{ width: 100%; height: auto; border: 1px solid #eee; display: block; }}
</style>
</head>
<body>
  <h1>KMDigitize v1.5 Synthetic Sample Gallery ({n_samples} figures)</h1>
  <p>Click any figure to open full resolution; click <b>Overlay</b> on the first {n_overlays} cards to inspect exact pixel masks, tick-spine intersections (red +), censoring keypoints (yellow o), and layout boxes.</p>
  <div class="grid">{''.join(cards_html)}</div>
</body>
</html>
"""
    (out_dir / "review_gallery.html").write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v1.5 pixel-exact synthetic KM figures.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for loose samples (omit when using --tar-shard)")
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--hard-case-prob", type=float, default=0.40)
    parser.add_argument("--continuous-prob", type=float, default=0.35, help="Fraction using continuous domain randomization")
    parser.add_argument(
        "--profile",
        choices=["default", "sprint_c"],
        default="default",
        help="Sampling profile: 'default' (balanced v1.5) or 'sprint_c' (expanded Sprint C hard-case distribution)",
    )
    parser.add_argument(
        "--force-archetype",
        type=str,
        default=None,
        help="Optional Sprint C archetype name to force for deterministic QA galleries",
    )
    parser.add_argument("--exclude-engine", action="append", default=[], help="Exclude preset(s) for Leave-One-Preset-Out tests")
    parser.add_argument("--tar-shard", type=Path, default=None, help="Write all samples into a single compact .tar shard (zero inode bloat!)")
    parser.add_argument("--verify-overlays", type=int, default=0, help="Render N visual overlay PNGs")
    parser.add_argument("--gallery", action="store_true", help="Write review_gallery.html for visual browsing")
    args = parser.parse_args()

    if args.tar_shard is None and args.out_dir is None:
        parser.error("Provide either --out-dir or --tar-shard")

    if args.tar_shard is not None:
        args.tar_shard.parent.mkdir(parents=True, exist_ok=True)
        tmp_tar = args.tar_shard.with_name(f"{args.tar_shard.name}.tmp.{os.getpid()}")
        tasks_m = [
            (i, args.seed, args.hard_case_prob, args.exclude_engine, args.continuous_prob, args.profile, args.force_archetype)
            for i in range(args.n_samples)
        ]
        try:
            with tarfile.open(tmp_tar, "w") as tf:
                if args.workers > 1:
                    with ProcessPoolExecutor(max_workers=args.workers) as pool:
                        for sid, img, meta, arm_masks, censor_kps, nuis in pool.map(_worker_generate_in_memory, tasks_m):
                            # apply_realistic_degradations already baked in single-pass JPEG ringing; save at q=92 to avoid double low-Q compression
                            save_q = 92 if meta.degradation.jpeg_quality is not None else 90
                            write_sample_to_tar(tf, sid, img, meta, arm_masks, censor_kps, nuis, jpeg_quality=save_q)
                else:
                    for t in tasks_m:
                        sid, img, meta, arm_masks, censor_kps, nuis = _worker_generate_in_memory(t)
                        save_q = 92 if meta.degradation.jpeg_quality is not None else 90
                        write_sample_to_tar(tf, sid, img, meta, arm_masks, censor_kps, nuis, jpeg_quality=save_q)
            os.replace(tmp_tar, args.tar_shard)
        except BaseException:
            if tmp_tar.exists():
                try:
                    tmp_tar.unlink()
                except OSError:
                    pass
            raise
        print(f"Wrote {args.n_samples} samples into tar shard {args.tar_shard} ({args.tar_shard.stat().st_size / 1e6:.2f} MB)")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (i, str(args.out_dir), args.seed, args.hard_case_prob, args.exclude_engine, args.continuous_prob, args.profile, args.force_archetype)
        for i in range(args.n_samples)
    ]

    all_errors: dict[str, list[str]] = {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for sid, errs in pool.map(_worker_generate, tasks):
                if errs:
                    all_errors[sid] = errs
    else:
        for t in tasks:
            sid, errs = _worker_generate(t)
            if errs:
                all_errors[sid] = errs

    if args.verify_overlays > 0:
        ov_dir = args.out_dir / "_overlays"
        for i in range(min(args.verify_overlays, args.n_samples)):
            sid = f"py_{i:06d}"
            render_verification_overlay(args.out_dir / sid, ov_dir / f"{sid}_overlay.png")

    if args.gallery:
        build_review_gallery(args.out_dir, args.n_samples, args.verify_overlays)

    print(
        f"Generated {args.n_samples} samples in {args.out_dir} | "
        f"Validation errors: {len(all_errors)}"
    )
    if all_errors:
        for sid, errs in list(all_errors.items())[:10]:
            print(f"  {sid}: {errs}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
