"""Mine vector Kaplan-Meier figures from PubMed Central Open-Access PDFs.

Extracts exact ground-truth curves and axis calibrations from vector journal PDFs,
then rasterises them at varied DPIs (110-300) with optional realistic degradations
into KMDigitize's unified `.tar` shard schema for real-world fine-tuning and the
locked real-world test benchmark.

Usage:
    python -m kmdigitize.vector_pdf.pmc_miner --pdf-dir benchmarks/pmc_pdfs --out-tar data/pmc_mined.tar
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from kmdigitize.data_gen.sharding import write_sample_to_tar
from kmdigitize.schema import (
    ArmGroundTruth,
    AxisTick,
    BBox,
    LayoutAnnotations,
    SampleMetadata,
)
from kmdigitize.vector_pdf.extractor import VectorKMExtraction, extract_km_from_pdf


def _extraction_to_metadata(
    ext: VectorKMExtraction,
    sample_id: str,
    img_w: int,
    img_h: int,
    scale_x: float,
    scale_y: float,
    crop_x0: float,
    crop_y0: float,
) -> SampleMetadata:
    """Convert a high-confidence VectorKMExtraction + raster crop into unified SampleMetadata."""
    assert ext.plot_panel is not None and ext.calibration is not None
    p = ext.plot_panel
    panel_px = BBox(
        x1=(p.x1 - crop_x0) * scale_x,
        y1=(p.y1 - crop_y0) * scale_y,
        x2=(p.x2 - crop_x0) * scale_x,
        y2=(p.y2 - crop_y0) * scale_y,
    )

    arms_gt: list[ArmGroundTruth] = []
    for arm in ext.arms:
        y_vals = arm.survivals * 100.0 if ext.calibration.y_scale == "percent" else arm.survivals
        px_x, px_y = ext.calibration.data_to_px(arm.times, y_vals)
        px_x = (px_x - crop_x0) * scale_x
        px_y = (px_y - crop_y0) * scale_y

        c_px_x: list[float] = []
        c_px_y: list[float] = []
        if len(arm.censoring_times) > 0:
            # Interpolate step survival at censoring times
            idx = np.clip(np.searchsorted(arm.times, arm.censoring_times, side="right") - 1, 0, len(arm.survivals) - 1)
            c_s = arm.survivals[idx]
            cy_vals = c_s * 100.0 if ext.calibration.y_scale == "percent" else c_s
            cx_pdf, cy_pdf = ext.calibration.data_to_px(arm.censoring_times, cy_vals)
            c_px_x = [float((v - crop_x0) * scale_x) for v in cx_pdf]
            c_px_y = [float((v - crop_y0) * scale_y) for v in cy_pdf]

        arms_gt.append(
            ArmGroundTruth(
                arm_index=arm.arm_index,
                label=arm.label,
                color_hex=arm.color_hex,
                linestyle=arm.dashes,
                linewidth_pt=1.5,
                curve_px_x=[float(v) for v in px_x],
                curve_px_y=[float(v) for v in px_y],
                curve_times=[float(v) for v in arm.times],
                curve_survivals=[float(v) for v in arm.survivals],
                censor_px_x=c_px_x,
                censor_px_y=c_px_y,
                censor_times=[float(v) for v in arm.censoring_times],
            )
        )

    # Synthesize dense calibration ticks along the exact vector spines
    t_min = float(min(a.times.min() for a in ext.arms))
    t_max = float(max(a.times.max() for a in ext.arms))
    x_ticks: list[AxisTick] = []
    for tv in np.linspace(t_min, t_max, 5):
        tx_pdf, _ = ext.calibration.data_to_px(tv, 0.0)
        x_ticks.append(
            AxisTick(
                value=float(tv),
                label_text=f"{tv:.1f}",
                tick_px_x=float((float(tx_pdf) - crop_x0) * scale_x),
                tick_px_y=panel_px.y2,
            )
        )
    y_lo, y_hi = (0.0, 100.0) if ext.calibration.y_scale == "percent" else (0.0, 1.0)
    y_ticks: list[AxisTick] = []
    for yv in np.linspace(y_lo, y_hi, 5):
        _, ty_pdf = ext.calibration.data_to_px(0.0, yv)
        y_ticks.append(
            AxisTick(
                value=float(yv),
                label_text=f"{yv:.2f}",
                tick_px_x=panel_px.x1,
                tick_px_y=float((float(ty_pdf) - crop_y0) * scale_y),
            )
        )

    return SampleMetadata(
        sample_id=sample_id,
        engine="pmc_vector_mined",
        style_preset="real_vector_pdf",
        curve_type=ext.curve_type,
        image_width=img_w,
        image_height=img_h,
        image_file="image.jpg",
        y_scale=ext.calibration.y_scale,
        y_min=y_lo,
        y_max=y_hi,
        x_min=t_min,
        x_max=t_max,
        layout=LayoutAnnotations(plot_panel=panel_px),
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        arms=arms_gt,
    )


def mine_pdf_directory(
    pdf_dir: Path,
    out_tar: Path,
    dpi_choices: tuple[int, ...] = (120, 160, 220, 300),
    min_confidence: float = 0.85,
    seed: int = 42,
) -> dict[str, int]:
    """Scan all PDFs in pdf_dir, extract exact vector KM figures, and write raster+GT `.tar` shard."""
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("PyMuPDF (`pip install pymupdf`) is required to mine PDFs.") from exc

    rng = np.random.default_rng(seed)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    stats = {"pdfs_scanned": 0, "pages_scanned": 0, "km_mined": 0}

    with tarfile.open(out_tar, "w") as tf:
        for pdf_path in sorted(pdf_dir.glob("*.pdf")):
            stats["pdfs_scanned"] += 1
            doc = fitz.open(str(pdf_path))
            try:
                for page_idx in range(len(doc)):
                    stats["pages_scanned"] += 1
                    ext = extract_km_from_pdf(pdf_path, page_index=page_idx)
                    if not (ext.is_vector_km and ext.confidence >= min_confidence and ext.plot_panel is not None):
                        continue

                    page = doc[page_idx]
                    p = ext.plot_panel
                    pad_x = 0.25 * p.width
                    pad_top = 0.18 * p.height
                    pad_bot = 0.45 * p.height
                    clip = fitz.Rect(
                        max(0.0, p.x1 - pad_x),
                        max(0.0, p.y1 - pad_top),
                        min(float(page.rect.width), p.x2 + 0.15 * p.width),
                        min(float(page.rect.height), p.y2 + pad_bot),
                    )
                    dpi = int(rng.choice(dpi_choices))
                    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

                    scale_x = pix.width / max(clip.width, 1e-6)
                    scale_y = pix.height / max(clip.height, 1e-6)
                    sid = f"pmc_{pdf_path.stem}_p{page_idx:02d}"
                    meta = _extraction_to_metadata(
                        ext,
                        sample_id=sid,
                        img_w=pix.width,
                        img_h=pix.height,
                        scale_x=scale_x,
                        scale_y=scale_y,
                        crop_x0=float(clip.x0),
                        crop_y0=float(clip.y0),
                    )
                    # Rasterize thin exact arm masks & censoring keypoints from vector GT
                    arm_masks = np.zeros((len(meta.arms), pix.height, pix.width), dtype=np.uint8)
                    censor_rows: list[list[float]] = []
                    for k_arm, agt in enumerate(meta.arms):
                        xs = np.asarray(agt.curve_px_x, dtype=np.float64)
                        ys = np.asarray(agt.curve_px_y, dtype=np.float64)
                        for j in range(len(xs) - 1):
                            x0i, y0i = int(round(xs[j])), int(round(ys[j]))
                            x1i, y1i = int(round(xs[j + 1])), int(round(ys[j + 1]))
                            if abs(y1i - y0i) <= 1 and 0 <= y0i < pix.height:
                                xa, xb = max(0, min(x0i, x1i)), min(pix.width - 1, max(x0i, x1i))
                                arm_masks[k_arm, max(0, y0i - 1) : min(pix.height, y0i + 2), xa : xb + 1] = 255
                            elif abs(x1i - x0i) <= 1 and 0 <= x0i < pix.width:
                                ya, yb = max(0, min(y0i, y1i)), min(pix.height - 1, max(y0i, y1i))
                                arm_masks[k_arm, ya : yb + 1, max(0, x0i - 1) : min(pix.width, x0i + 2)] = 255
                        for cxp, cyp in zip(agt.censor_px_x, agt.censor_px_y):
                            censor_rows.append([float(k_arm), float(cxp), float(cyp)])
                    censor_kps = (
                        np.asarray(censor_rows, dtype=np.float32)
                        if censor_rows
                        else np.zeros((0, 3), dtype=np.float32)
                    )
                    write_sample_to_tar(
                        tf,
                        sid,
                        img,
                        meta,
                        arm_masks,
                        censor_kps,
                        jpeg_quality=int(rng.integers(72, 96)),
                    )
                    stats["km_mined"] += 1
            finally:
                doc.close()

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine exact vector KM figures from PMC Open-Access PDFs.")
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--out-tar", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = mine_pdf_directory(
        pdf_dir=args.pdf_dir,
        out_tar=args.out_tar,
        min_confidence=args.min_confidence,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
