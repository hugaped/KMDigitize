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
    CensoringPoint,
    LayoutBoxes,
    RiskTableGroundTruth,
    RiskTableRow,
    SampleMetadata,
)
from kmdigitize.vector_pdf.extractor import VectorKMExtraction, extract_km_from_pdf


def _hex_to_rgb(color_hex: str) -> tuple[int, int, int]:
    """Parse '#rrggbb' into an integer (R, G, B) tuple in [0, 255]."""
    h = (color_hex or "#000000").lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except ValueError:
            pass
    return (0, 0, 0)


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
        x1=max(0.0, (p.x1 - crop_x0) * scale_x),
        y1=max(0.0, (p.y1 - crop_y0) * scale_y),
        x2=min(float(img_w), (p.x2 - crop_x0) * scale_x),
        y2=min(float(img_h), (p.y2 - crop_y0) * scale_y),
    )

    ct = "cuminc" if ext.curve_type in ("cuminc", "cumulative_incidence") else "survival"
    y_scale = "percent" if ext.calibration.y_scale == "percent" else "proportion"
    y_mult = 100.0 if y_scale == "percent" else 1.0

    arms_gt: list[ArmGroundTruth] = []
    for idx_arm, arm in enumerate(ext.arms):
        y_vals = arm.survivals * y_mult
        px_x, px_y = ext.calibration.data_to_px(arm.times, y_vals)
        px_x = (px_x - crop_x0) * scale_x
        px_y = (px_y - crop_y0) * scale_y

        censor_pts: list[CensoringPoint] = []
        if len(arm.censoring_times) > 0:
            idx = np.clip(np.searchsorted(arm.times, arm.censoring_times, side="right") - 1, 0, len(arm.survivals) - 1)
            c_s = arm.survivals[idx]
            cy_vals = c_s * y_mult
            cx_pdf, cy_pdf = ext.calibration.data_to_px(arm.censoring_times, cy_vals)
            for ct_val, cs_val, cxv, cyv in zip(arm.censoring_times.tolist(), c_s.tolist(), cx_pdf.tolist(), cy_pdf.tolist()):
                censor_pts.append(
                    CensoringPoint(
                        time=float(ct_val),
                        survival=float(cs_val),
                        n_censor=1,
                        px_x=float((cxv - crop_x0) * scale_x),
                        px_y=float((cyv - crop_y0) * scale_y),
                    )
                )

        n_init_val = 100
        if idx_arm < len(ext.risk_table_rows) and ext.risk_table_rows[idx_arm]:
            n_init_val = max(1, int(ext.risk_table_rows[idx_arm][0]))

        arms_gt.append(
            ArmGroundTruth(
                arm_id=int(arm.arm_index),
                label=arm.label,
                color_rgb=_hex_to_rgb(arm.color_hex),
                linetype=arm.dashes or "solid",
                linewidth_pt=1.5,
                n_init=n_init_val,
                steps_data=[(float(t), float(s * y_mult)) for t, s in zip(arm.times.tolist(), arm.survivals.tolist())],
                steps_px=[(float(x), float(y)) for x, y in zip(px_x.tolist(), px_y.tolist())],
                censoring=censor_pts,
            )
        )

    # Prefer actual extracted vector ticks (preserves truncated-y & low-incidence axes); fall back to dense synthetic ticks
    x_ticks: list[AxisTick] = []
    if ext.x_ticks_obs:
        for obs in ext.x_ticks_obs:
            if obs.parsed_value is None:
                continue
            x_ticks.append(
                AxisTick(
                    value=float(obs.parsed_value),
                    label=obs.raw_text.strip() or f"{obs.parsed_value:g}",
                    tick_px_x=float((float(obs.px) - crop_x0) * scale_x),
                    tick_px_y=panel_px.y2,
                )
            )
    if len(x_ticks) < 2:
        t_min = float(min(a.times.min() for a in ext.arms)) if ext.arms else 0.0
        t_max = float(max(a.times.max() for a in ext.arms)) if ext.arms else 1.0
        x_ticks = []
        for tv in np.linspace(t_min, t_max, 5):
            tx_pdf, _ = ext.calibration.data_to_px(tv, 0.0)
            x_ticks.append(
                AxisTick(
                    value=float(tv),
                    label=f"{tv:.1f}",
                    tick_px_x=float((float(tx_pdf) - crop_x0) * scale_x),
                    tick_px_y=panel_px.y2,
                )
            )

    y_ticks: list[AxisTick] = []
    if ext.y_ticks_obs:
        for obs in ext.y_ticks_obs:
            if obs.parsed_value is None:
                continue
            y_ticks.append(
                AxisTick(
                    value=float(obs.parsed_value),
                    label=obs.raw_text.strip() or f"{obs.parsed_value:g}",
                    tick_px_x=panel_px.x1,
                    tick_px_y=float((float(obs.px) - crop_y0) * scale_y),
                )
            )
    if len(y_ticks) < 2:
        y_lo, y_hi = (0.0, 100.0) if y_scale == "percent" else (0.0, 1.0)
        y_ticks = []
        for yv in np.linspace(y_lo, y_hi, 5):
            _, ty_pdf = ext.calibration.data_to_px(0.0, yv)
            y_ticks.append(
                AxisTick(
                    value=float(yv),
                    label=f"{yv:.2f}",
                    tick_px_x=panel_px.x1,
                    tick_px_y=float((float(ty_pdf) - crop_y0) * scale_y),
                )
            )

    t_min = float(min(tk.value for tk in x_ticks)) if x_ticks else 0.0
    t_max = float(max(tk.value for tk in x_ticks)) if x_ticks else 1.0
    y_lo = float(min(tk.value for tk in y_ticks)) if y_ticks else 0.0
    y_hi = float(max(tk.value for tk in y_ticks)) if y_ticks else (100.0 if y_scale == "percent" else 1.0)

    rt_gt = RiskTableGroundTruth(present=False, style="none")
    if ext.risk_table_times and ext.risk_table_rows:
        rt_rows = [
            RiskTableRow(
                arm_id=i,
                label=arms_gt[i].label if i < len(arms_gt) else f"Arm {i + 1}",
                n_risk=[int(v) for v in row],
                cell_texts=[str(int(v)) for v in row],
            )
            for i, row in enumerate(ext.risk_table_rows)
        ]
        rt_gt = RiskTableGroundTruth(
            present=True,
            style="absolute",
            timepoints=[float(v) for v in ext.risk_table_times],
            rows=rt_rows,
        )

    return SampleMetadata(
        sample_id=sample_id,
        engine="pmc_vector_mined",
        difficulty_tags=["real_vector_pdf"],
        curve_type=ct,
        image_width=img_w,
        image_height=img_h,
        image_file="image.jpg",
        y_scale=y_scale,
        x_limits=(t_min, t_max),
        y_limits=(y_lo, y_hi),
        censor_ticks_drawn=any(len(a.censoring) > 0 for a in arms_gt),
        layout=LayoutBoxes(plot_panel=panel_px),
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        arms=arms_gt,
        risk_table=rt_gt,
        ipd_file=None,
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
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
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
                    # Rasterize thin exact arm masks & censoring keypoints [px_x, px_y, arm_id] from vector GT
                    arm_masks = np.zeros((len(meta.arms), pix.height, pix.width), dtype=np.uint8)
                    censor_rows: list[list[float]] = []
                    for k_arm, agt in enumerate(meta.arms):
                        pts = agt.steps_px
                        for j in range(len(pts) - 1):
                            x0i, y0i = int(round(pts[j][0])), int(round(pts[j][1]))
                            x1i, y1i = int(round(pts[j + 1][0])), int(round(pts[j + 1][1]))
                            if abs(y1i - y0i) <= 1 and 0 <= y0i < pix.height:
                                xa, xb = max(0, min(x0i, x1i)), min(pix.width - 1, max(x0i, x1i))
                                arm_masks[k_arm, max(0, y0i - 1) : min(pix.height, y0i + 2), xa : xb + 1] = 255
                            elif abs(x1i - x0i) <= 1 and 0 <= x0i < pix.width:
                                ya, yb = max(0, min(y0i, y1i)), min(pix.height - 1, max(y0i, y1i))
                                arm_masks[k_arm, ya : yb + 1, max(0, x0i - 1) : min(pix.width, x0i + 2)] = 255
                        for cp in agt.censoring:
                            censor_rows.append([float(cp.px_x), float(cp.px_y), float(agt.arm_id)])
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
