"""Command-line entry point (`kmdigitize-run`) for 100% offline single-figure or batch digitization."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from kmdigitize.pipeline import KMDigitizePipeline, export_outputs


_SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf"}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kmdigitize-run",
        description="100% offline Kaplan-Meier figure digitizer and IPD reconstructor.",
    )
    parser.add_argument("input_path", type=Path, help="Image file (PNG/JPG/TIFF), PDF file, or folder of figures")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/digitized"), help="Output directory")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Folder containing stage1_layout.onnx & stage3_curves.onnx")
    parser.add_argument("--page", type=int, default=0, help="0-based PDF page index (for PDF inputs)")
    parser.add_argument("--compare-guyot", action="store_true", help="Also export classic Guyot (2012) IPD side-by-side")
    parser.add_argument("--ensemble", action="store_true", help="Run unbiased PAVA ensemble uncertainty intervals")
    parser.add_argument("--ensemble-samples", type=int, default=25, help="Number of ensemble draws when --ensemble is set")
    parser.add_argument("--no-vector-fastpath", action="store_true", help="Force raster ML pipeline even on vector PDFs")
    args = parser.parse_args(argv)

    inp: Path = args.input_path
    if not inp.exists():
        raise SystemExit(f"Input path does not exist: {inp}")

    pipe = KMDigitizePipeline(weights_dir=args.weights_dir)
    if inp.is_dir():
        files = sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS)
        if not files:
            raise SystemExit(f"No supported image/PDF files found in {inp}")
    else:
        files = [inp]

    for fpath in files:
        target_out = (args.out_dir / fpath.stem) if len(files) > 1 else args.out_dir
        state = pipe.digitize(
            fpath,
            page_index=args.page,
            use_vector_fastpath=not args.no_vector_fastpath,
            compare_guyot=args.compare_guyot,
            run_ensemble=args.ensemble,
            ensemble_samples=args.ensemble_samples,
        )
        written = export_outputs(state, target_out)
        status = "NEEDS REVIEW" if state.needs_review else "OK"
        print(
            f"[{status}] {fpath.name} ({state.source_kind}, {len(state.extracted_arms)} arm(s)) -> {target_out} "
            f"({len(written)} files)",
            flush=True,
        )
        for w in state.warnings:
            print(f"  [WARN] {w}", flush=True)


if __name__ == "__main__":
    main()
