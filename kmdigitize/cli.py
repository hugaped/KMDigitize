"""Command-line entry point (`kmdigitize-run`) for 100% offline single-figure, multi-panel, or PDF batch digitization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal, Optional

from PIL import Image

from kmdigitize.pdf_scanner import detect_panel_candidates_on_image, scan_pdf_for_km_candidates
from kmdigitize.pipeline import KMDigitizePipeline, export_outputs


_SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf"}


def _parse_crop_arg(raw: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not raw or not raw.strip():
        return None
    parts = [float(p.strip()) for p in raw.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError("--crop expects 4 comma-separated fractions: x1,y1,x2,y2 (in [0, 1])")
    x1, y1, x2, y2 = parts
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"--crop fractions must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, got {parts}")
    return (x1, y1, x2, y2)


def _parse_landmarks_arg(raw: Optional[str]) -> Optional[list[float]]:
    if not raw or not raw.strip():
        return None
    vals = [float(p.strip()) for p in raw.replace(";", ",").split(",") if p.strip()]
    return vals if vals else None


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kmdigitize-run",
        description="100% offline Kaplan-Meier figure digitizer and IPD reconstructor.",
    )
    parser.add_argument("input_path", type=Path, help="Image file (PNG/JPG/TIFF), PDF file, or folder of figures")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/digitized"), help="Output directory")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Folder containing stage1_layout.onnx & stage3_curves.onnx")
    parser.add_argument("--page", type=int, default=0, help="0-based PDF page index (for single-page PDF inputs)")
    parser.add_argument("--crop", type=str, default=None, help="Optional normalized crop box 'x1,y1,x2,y2' in [0,1]")
    parser.add_argument(
        "--curve-type",
        choices=["auto", "survival", "cuminc"],
        default="auto",
        help="Curve mode override (default: auto-detect)",
    )
    parser.add_argument("--start-time", type=float, default=None, help="Optional non-zero landmark/age start time t0")
    parser.add_argument("--landmarks", type=str, default=None, help="Comma-separated landmark times (e.g. '12,24,36')")
    parser.add_argument("--no-censoring-ticks", action="store_true", help="Ignore detected censoring marks (+) in Stage 4 IPD")
    parser.add_argument(
        "--scan-pdf",
        action="store_true",
        help="Scan an entire multi-page PDF for KM plots and digitize every detected candidate panel",
    )
    parser.add_argument(
        "--all-panels",
        action="store_true",
        help="Auto-split multi-panel images (e.g. A/B/C) and digitize each detected KM panel separately",
    )
    parser.add_argument("--min-km-score", type=float, default=0.35, help="Minimum scanner score in [0,1] for --scan-pdf / --all-panels")
    parser.add_argument("--compare-guyot", action="store_true", help="Also export classic Guyot (2012) IPD side-by-side")
    parser.add_argument("--ensemble", action="store_true", help="Run unbiased PAVA ensemble uncertainty intervals")
    parser.add_argument("--ensemble-samples", type=int, default=25, help="Number of ensemble draws when --ensemble is set")
    parser.add_argument("--no-vector-fastpath", action="store_true", help="Force raster ML pipeline even on vector PDFs")
    args = parser.parse_args(argv)

    inp: Path = args.input_path
    if not inp.exists():
        raise SystemExit(f"Input path does not exist: {inp}")

    try:
        crop_frac = _parse_crop_arg(args.crop)
        landmarks = _parse_landmarks_arg(args.landmarks)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    ct_override: Optional[Literal["survival", "cuminc"]] = (
        None if args.curve_type == "auto" else args.curve_type  # type: ignore[assignment]
    )

    pipe = KMDigitizePipeline(weights_dir=args.weights_dir)
    if inp.is_dir():
        files = sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS)
        if not files:
            raise SystemExit(f"No supported image/PDF files found in {inp}")
    else:
        files = [inp]

    for fpath in files:
        base_out = (args.out_dir / fpath.stem) if len(files) > 1 else args.out_dir

        # Mode A: Whole-PDF scanner -> digitize every detected KM panel across all pages
        if args.scan_pdf and fpath.suffix.lower() == ".pdf":
            tot_p, pre_p, cands = scan_pdf_for_km_candidates(
                fpath,
                stage1_detector=pipe.stage1,
                min_km_score=args.min_km_score,
            )
            base_out.mkdir(parents=True, exist_ok=True)
            manifest: list[dict[str, object]] = []
            print(
                f"[SCAN] {fpath.name}: {tot_p} pages, {pre_p} prescreened -> {len(cands)} KM candidate panel(s)",
                flush=True,
            )
            for cand in cands:
                sub_out = base_out / f"p{cand.page_index + 1:03d}_panel{cand.panel_index + 1}"
                eff_crop = cand.crop_box_frac if cand.n_panels_on_page > 1 or cand.crop_box_frac != (0.0, 0.0, 1.0, 1.0) else None
                state = pipe.digitize(
                    fpath,
                    page_index=cand.page_index,
                    crop_box_frac=eff_crop,
                    use_vector_fastpath=(not args.no_vector_fastpath) and eff_crop is None,
                    compare_guyot=args.compare_guyot,
                    run_ensemble=args.ensemble,
                    ensemble_samples=args.ensemble_samples,
                    landmark_times=landmarks,
                    curve_type_override=ct_override,
                    start_time_override=args.start_time,
                    use_censoring_ticks=not args.no_censoring_ticks,
                )
                written = export_outputs(state, sub_out)
                status = "NEEDS REVIEW" if state.needs_review else "OK"
                print(
                    f"  [{status}] p.{cand.page_index + 1} panel {cand.panel_index + 1} ({state.source_kind}, "
                    f"{len(state.extracted_arms)} arm(s)) -> {sub_out} ({len(written)} files)",
                    flush=True,
                )
                manifest.append(
                    {
                        "page_index": cand.page_index,
                        "panel_index": cand.panel_index,
                        "km_score": cand.km_score,
                        "confidence_tier": cand.confidence_tier,
                        "crop_box_frac": list(cand.crop_box_frac),
                        "caption_snippet": cand.caption_snippet,
                        "needs_review": state.needs_review,
                        "n_arms": len(state.extracted_arms),
                        "output_dir": str(sub_out),
                    }
                )
            (base_out / "scan_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            continue

        # Mode B: Multi-panel image splitter -> digitize every detected KM panel on the image
        if args.all_panels and fpath.suffix.lower() != ".pdf" and crop_frac is None:
            im = Image.open(fpath).convert("RGB")
            cands = detect_panel_candidates_on_image(
                im,
                stage1_detector=pipe.stage1,
                min_km_score=args.min_km_score,
            )
            if len(cands) >= 2:
                print(f"[SPLIT] {fpath.name}: detected {len(cands)} KM panels", flush=True)
                for cand in cands:
                    sub_out = base_out / f"panel_{cand.panel_index + 1}"
                    state = pipe.digitize(
                        fpath,
                        crop_box_frac=cand.crop_box_frac,
                        use_vector_fastpath=False,
                        compare_guyot=args.compare_guyot,
                        run_ensemble=args.ensemble,
                        ensemble_samples=args.ensemble_samples,
                        landmark_times=landmarks,
                        curve_type_override=ct_override,
                        start_time_override=args.start_time,
                        use_censoring_ticks=not args.no_censoring_ticks,
                    )
                    written = export_outputs(state, sub_out)
                    status = "NEEDS REVIEW" if state.needs_review else "OK"
                    print(
                        f"  [{status}] panel {cand.panel_index + 1} ({len(state.extracted_arms)} arm(s)) -> {sub_out} ({len(written)} files)",
                        flush=True,
                    )
                continue

        # Standard single-figure / single-PDF-page digitization
        state = pipe.digitize(
            fpath,
            page_index=args.page,
            crop_box_frac=crop_frac,
            use_vector_fastpath=not args.no_vector_fastpath,
            compare_guyot=args.compare_guyot,
            run_ensemble=args.ensemble,
            ensemble_samples=args.ensemble_samples,
            landmark_times=landmarks,
            curve_type_override=ct_override,
            start_time_override=args.start_time,
            use_censoring_ticks=not args.no_censoring_ticks,
        )
        written = export_outputs(state, base_out)
        status = "NEEDS REVIEW" if state.needs_review else "OK"
        print(
            f"[{status}] {fpath.name} ({state.source_kind}, {len(state.extracted_arms)} arm(s)) -> {base_out} "
            f"({len(written)} files)",
            flush=True,
        )
        for w in state.warnings:
            print(f"  [WARN] {w}", flush=True)


if __name__ == "__main__":
    main()
