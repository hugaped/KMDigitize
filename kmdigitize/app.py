"""100% Offline Local Streamlit Interactive Review App for KMDigitize.

Zero cloud calls, zero telemetry — confidential HTA/NICE figures stay strictly on localhost.
Launch with:
    streamlit run app.py
or:
    python -m streamlit run kmdigitize/app.py
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from kmdigitize.ml.stage2_ocr.calibration import TickObservation
from kmdigitize.ml.stage2_ocr.risk_table import ParsedRiskTable
from kmdigitize.pipeline import (
    DigitizationState,
    KMDigitizePipeline,
    export_outputs,
    render_qc_overlay,
)

OVERLAY_PALETTE = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#7B2CBF", "#264653"]

LOCAL_EXAMPLES: dict[str, str] = {
    "NICE TA876 — CheckMate 816 EFS (2 arms)": "benchmarks/nice_ta/ta876_imgs/flate_007_1191x557.png",
    "NICE TA876 — CheckMate 816 OS (2 arms)": "benchmarks/nice_ta/ta876_imgs/flate_008_891x462.png",
    "NICE TA876 — CheckMate 816 TTDM (2 arms)": "benchmarks/nice_ta/ta876_imgs/flate_009_879x660.png",
    "NICE TA876 — CheckMate 816 pCR (4 arms)": "benchmarks/nice_ta/ta876_imgs/flate_011_754x610.png",
    "NEJM — AZD1222 Vaccine CumInc (Day 15, N=17,662)": "benchmarks/pmc_domains/images/vaccine_id_PMC8522798_f4.jpg",
    "PMC — Orthopaedics Wrapped Risk Table + Dashed CIs": "benchmarks/pmc_domains/images/orthopaedics_PMC11401573_fig3.jpg",
    "PMC — ESC 5-Arm Composite (Crop 1 Panel)": "benchmarks/pmc_domains/images/cardiology_PMC10966276_ehf214665-fi.jpg",
}


# ---------------------------------------------------------------------------
# Pure, testable UI data-conversion & preview helpers (no Streamlit state)
# ---------------------------------------------------------------------------


def parse_landmark_text(raw: str) -> Optional[list[float]]:
    """Parse comma/space-separated landmark times like '12, 24, 36' -> [12.0, 24.0, 36.0]."""
    cleaned = raw.replace(";", ",").strip()
    if not cleaned:
        return None
    vals: list[float] = []
    for tok in cleaned.split(","):
        t = tok.strip()
        if not t:
            continue
        vals.append(float(t))
    return vals if vals else None


def render_crop_preview(
    img: Image.Image,
    crop_box_frac: tuple[float, float, float, float],
) -> Image.Image:
    """Draw a crisp red crop rectangle over a copy of ``img`` for pre-digitization preview."""
    fx1, fy1, fx2, fy2 = crop_box_frac
    prev = img.convert("RGB").copy()
    w, h = prev.size
    if fx1 <= 0.001 and fy1 <= 0.001 and fx2 >= 0.999 and fy2 >= 0.999:
        return prev
    draw = ImageDraw.Draw(prev)
    x1, y1 = int(round(fx1 * w)), int(round(fy1 * h))
    x2, y2 = int(round(fx2 * w)), int(round(fy2 * h))
    lw = max(2, int(round(min(w, h) / 220)))
    draw.rectangle([x1, y1, x2, y2], outline=(230, 57, 70), width=lw)
    return prev


def render_seed_crosshair_preview(img: Image.Image, seed_x: float, seed_y: float) -> Image.Image:
    """Draw a high-visibility crosshair at ``(seed_x, seed_y)`` on ``img`` for manual curve seeding."""
    prev = img.convert("RGB").copy()
    draw = ImageDraw.Draw(prev)
    x, y = int(round(seed_x)), int(round(seed_y))
    r = max(10, int(round(min(prev.width, prev.height) / 45)))
    draw.line([(x - r, y), (x + r, y)], fill=(230, 57, 70), width=3)
    draw.line([(x, y - r), (x, y + r)], fill=(230, 57, 70), width=3)
    draw.ellipse([(x - r // 2, y - r // 2), (x + r // 2, y + r // 2)], outline=(230, 57, 70), width=2)
    return prev


def risk_table_to_dataframe(rt: Optional[ParsedRiskTable]) -> tuple[pd.DataFrame, list[float]]:
    """Convert ``ParsedRiskTable`` to an editable DataFrame (Row Label + timepoint columns)."""
    if rt is None or not rt.timepoints or not rt.n_risk_matrix:
        empty_cols = ["Row Label", "t=0", "t=12", "t=24"]
        df = pd.DataFrame([["Arm 1", None, None, None], ["Arm 2", None, None, None]], columns=empty_cols)
        return df, [0.0, 12.0, 24.0]

    tps = [float(t) for t in rt.timepoints]
    cols = ["Row Label"] + [f"t={t:g}" for t in tps]
    rows: list[list[Any]] = []
    for idx, r_vals in enumerate(rt.n_risk_matrix):
        lbl = rt.row_labels[idx] if idx < len(rt.row_labels) else f"Arm {idx + 1}"
        padded = list(r_vals[: len(tps)]) + [None] * max(0, len(tps) - len(r_vals))
        rows.append([lbl] + padded)
    return pd.DataFrame(rows, columns=cols), tps


def dataframe_to_risk_table(df: pd.DataFrame, timepoints: list[float]) -> Optional[ParsedRiskTable]:
    """Parse an edited risk-table DataFrame back into a ``ParsedRiskTable``."""
    if df is None or df.empty or not timepoints:
        return None
    time_cols = [c for c in df.columns if c != "Row Label"]
    n_t = min(len(time_cols), len(timepoints))
    if n_t == 0:
        return None

    row_labels: list[str] = []
    n_risk_matrix: list[list[Optional[int]]] = []
    for row_i, (_, row) in enumerate(df.iterrows()):
        vals: list[Optional[int]] = []
        any_val = False
        for c in time_cols[:n_t]:
            raw = row[c]
            if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == "":
                vals.append(None)
            else:
                try:
                    v = int(round(float(str(raw).replace(",", "").strip())))
                    vals.append(max(0, v))
                    any_val = True
                except ValueError:
                    vals.append(None)
        if not any_val:
            continue
        lbl = str(row.get("Row Label", "") or "").strip() or f"Arm {row_i + 1}"
        row_labels.append(lbl)
        n_risk_matrix.append(vals)

    if not n_risk_matrix:
        return None
    return ParsedRiskTable(
        timepoints=[float(t) for t in timepoints[:n_t]],
        row_labels=row_labels,
        n_risk_matrix=n_risk_matrix,
        warnings=[],
    )


def ticks_to_dataframe(ticks: list[TickObservation]) -> pd.DataFrame:
    """Convert ``list[TickObservation]`` into an editable ``(px, value)`` DataFrame."""
    rows = [
        {"px": round(float(t.px), 2), "value": float(t.parsed_value), "raw_text": t.raw_text}
        for t in ticks
        if t.parsed_value is not None
    ]
    if not rows:
        return pd.DataFrame(columns=["px", "value", "raw_text"])
    return pd.DataFrame(rows)


def dataframe_to_ticks(df: pd.DataFrame) -> list[TickObservation]:
    """Convert edited ``(px, value)`` DataFrame back into ``list[TickObservation]``."""
    out: list[TickObservation] = []
    if df is None or df.empty:
        return out
    for _, row in df.iterrows():
        px_raw = row.get("px")
        val_raw = row.get("value")
        if px_raw is None or val_raw is None:
            continue
        try:
            px = float(px_raw)
            val = float(val_raw)
        except (TypeError, ValueError):
            continue
        if np.isnan(px) or np.isnan(val):
            continue
        raw_txt = str(row.get("raw_text", f"{val:g}") or f"{val:g}")
        out.append(TickObservation(px=px, raw_text=raw_txt, parsed_value=val, has_percent=("%" in raw_txt)))
    out.sort(key=lambda o: o.px)
    return out


def build_export_zip_bytes(state: DigitizationState) -> tuple[bytes, dict[str, bytes]]:
    """Export all artifacts from ``state`` into an in-memory ZIP archive + individual file bytes."""
    file_bytes: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        written = export_outputs(state, Path(tmpdir))
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for key, path in written.items():
                if path.exists():
                    data = path.read_bytes()
                    file_bytes[path.name] = data
                    zf.writestr(path.name, data)
        return zip_buf.getvalue(), file_bytes


def load_pdf_preview(pdf_bytes: bytes, page_index: int, dpi: int = 160) -> tuple[Image.Image, int]:
    """Render a PDF page from in-memory bytes using PyMuPDF and return ``(PIL.Image, num_pages)``."""
    import fitz  # type: ignore[import-not-found]

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        n_pages = len(doc)
        pidx = int(np.clip(page_index, 0, max(0, n_pages - 1)))
        zoom = float(dpi) / 72.0
        pix = doc[pidx].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return img, n_pages
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Streamlit UI Application
# ---------------------------------------------------------------------------


def run_streamlit_app() -> None:
    """Render the interactive 100% offline KMDigitize review application."""
    import streamlit as st

    st.set_page_config(
        page_title="KMDigitize — Offline KM Digitizer & IPD Reconstructor",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    @st.cache_resource(show_spinner="Loading offline ONNX models...")
    def _load_pipeline(weights_dir_str: str) -> KMDigitizePipeline:
        return KMDigitizePipeline(weights_dir=Path(weights_dir_str))

    # --- Header ---
    st.title("KMDigitize")
    st.caption(
        "100% Offline Kaplan–Meier Digitization & Constrained IPD Reconstruction · "
        "All neural inference, OCR, and statistical modelling run strictly locally on your machine."
    )

    # --- Sidebar: Weights, Source Input, Crop & Settings ---
    with st.sidebar:
        st.header("1. Local Models & Input")
        weights_dir_str = st.text_input("ONNX Weights Directory", value="weights")
        wdir = Path(weights_dir_str)
        s1_ok = (wdir / "stage1_layout.onnx").exists()
        s3_ok = (wdir / "stage3_curves.onnx").exists()
        if s1_ok and s3_ok:
            st.success("Offline ONNX weights ready (Stage 1 + Stage 3)")
        else:
            st.error(
                f"Missing ONNX weights in `{wdir}` — expected `stage1_layout.onnx` and `stage3_curves.onnx`."
            )

        input_mode = st.radio("Figure Source", ["Upload Image / PDF", "Local Benchmark Example"], horizontal=True)

        source_bytes: Optional[bytes] = None
        source_name: Optional[str] = None
        source_local_path: Optional[Path] = None
        is_pdf = False

        if input_mode == "Upload Image / PDF":
            uploaded = st.file_uploader(
                "Drop a KM figure (PNG, JPG, TIFF) or PDF",
                type=["png", "jpg", "jpeg", "tif", "tiff", "pdf"],
            )
            if uploaded is not None:
                source_bytes = uploaded.getvalue()
                source_name = uploaded.name
                is_pdf = source_name.lower().endswith(".pdf")
        else:
            avail_examples = {k: v for k, v in LOCAL_EXAMPLES.items() if Path(v).exists()}
            if avail_examples:
                chosen = st.selectbox("Choose a local example", list(avail_examples.keys()))
                source_local_path = Path(avail_examples[chosen])
                source_name = source_local_path.name
                is_pdf = source_local_path.suffix.lower() == ".pdf"
            else:
                st.info("No local benchmark images found under `benchmarks/`. Switch to Upload mode.")

        page_index = 0
        use_vector_fastpath = True
        preview_img: Optional[Image.Image] = None

        if is_pdf:
            try:
                raw_pdf = source_bytes if source_bytes is not None else (source_local_path.read_bytes() if source_local_path else b"")
                if raw_pdf:
                    _, n_pages = load_pdf_preview(raw_pdf, 0, dpi=72)
                    page_index = int(
                        st.number_input("PDF Page (1-indexed)", min_value=1, max_value=max(1, n_pages), value=1, step=1)
                    ) - 1
                    preview_img, _ = load_pdf_preview(raw_pdf, page_index, dpi=150)
                    use_vector_fastpath = st.checkbox(
                        "Try exact Vector PDF extraction first (uncropped page)",
                        value=True,
                        help="Extracts exact vector coordinates directly when the PDF contains vector strokes; falls back to raster ML automatically on scanned PDFs.",
                    )
            except Exception as exc:
                st.error(f"Could not read PDF: {exc}")
        elif source_bytes is not None:
            preview_img = Image.open(io.BytesIO(source_bytes)).convert("RGB")
        elif source_local_path is not None:
            preview_img = Image.open(source_local_path).convert("RGB")

        st.divider()
        st.header("2. Optional Panel Crop")
        st.caption("For multi-panel figures (A/B/C) or full PDF pages, crop to a single KM panel + its risk table.")
        c_left, c_right = st.slider("Horizontal crop (%)", 0, 100, (0, 100), step=1)
        c_top, c_bot = st.slider("Vertical crop (%)", 0, 100, (0, 100), step=1)
        is_cropped = (c_left > 0) or (c_right < 100) or (c_top > 0) or (c_bot < 100)
        crop_box_frac = (
            (c_left / 100.0, c_top / 100.0, c_right / 100.0, c_bot / 100.0)
            if (is_cropped and c_right > c_left and c_bot > c_top)
            else None
        )

        st.divider()
        st.header("3. Statistical Options")
        ct_choice = st.selectbox("Curve Type", ["Auto-detect", "Survival S(t)", "Cumulative Incidence 1-S(t)"])
        ct_override = (
            "survival"
            if ct_choice == "Survival S(t)"
            else ("cuminc" if ct_choice == "Cumulative Incidence 1-S(t)" else None)
        )
        landmark_str = st.text_input("Landmark times (optional, e.g. 12, 24)", value="")
        compare_guyot = st.checkbox("Compare side-by-side with Guyot (2012)", value=False)
        run_ensemble = st.checkbox("Run PAVA admissible ensemble uncertainty", value=False)
        ens_samples = int(st.slider("Ensemble draws", 10, 100, 25, step=5)) if run_ensemble else 25

        can_run = (preview_img is not None) and (s1_ok and s3_ok or (is_pdf and use_vector_fastpath))
        run_clicked = st.button("Digitize Figure", type="primary", use_container_width=True, disabled=not can_run)

    # --- Pre-run preview when no state exists yet or user adjusts crop ---
    if preview_img is not None and ("km_state" not in st.session_state or is_cropped):
        with st.expander("Input & Crop Preview", expanded=("km_state" not in st.session_state)):
            prev_disp = render_crop_preview(preview_img, crop_box_frac or (0.0, 0.0, 1.0, 1.0))
            st.image(prev_disp, caption=f"{source_name or 'Uploaded figure'} ({preview_img.width}×{preview_img.height} px)", use_container_width=True)

    # --- Execute end-to-end digitization ---
    if run_clicked and preview_img is not None:
        try:
            lms = parse_landmark_text(landmark_str)
        except ValueError:
            st.error("Landmark times must be comma-separated numbers (e.g. `12, 24`).")
            st.stop()

        pipe = _load_pipeline(weights_dir_str)
        t0 = time.perf_counter()
        with st.spinner("Running 100% offline digitization (Layout → OCR/Calibration → Curve Tracing → IPD)..."):
            if source_local_path is not None:
                state = pipe.digitize(
                    source_local_path,
                    page_index=page_index,
                    crop_box_frac=crop_box_frac,
                    use_vector_fastpath=use_vector_fastpath,
                    compare_guyot=compare_guyot,
                    run_ensemble=run_ensemble,
                    ensemble_samples=ens_samples,
                    landmark_times=lms,
                    curve_type_override=ct_override,
                )
            else:
                suffix = Path(source_name or "figure.png").suffix or ".png"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tf.write(source_bytes or b"")
                    tmp_path = Path(tf.name)
                try:
                    state = pipe.digitize(
                        tmp_path,
                        page_index=page_index,
                        crop_box_frac=crop_box_frac,
                        use_vector_fastpath=use_vector_fastpath,
                        compare_guyot=compare_guyot,
                        run_ensemble=run_ensemble,
                        ensemble_samples=ens_samples,
                        landmark_times=lms,
                        curve_type_override=ct_override,
                    )
                    state.source_path = Path(source_name or "uploaded_figure")
                finally:
                    tmp_path.unlink(missing_ok=True)

        elapsed = time.perf_counter() - t0
        st.session_state["km_state"] = state
        st.session_state["km_elapsed"] = elapsed
        st.session_state["km_opts"] = {
            "compare_guyot": compare_guyot,
            "run_ensemble": run_ensemble,
            "ensemble_samples": ens_samples,
            "landmark_times": lms,
            "weights_dir": weights_dir_str,
        }
        st.session_state["km_seed_xy"] = None

    # --- Active Review Workspace ---
    if "km_state" not in st.session_state:
        st.info("Upload a Kaplan–Meier figure or pick a local NICE/NEJM example in the sidebar, then click **Digitize Figure**.")
        return

    state: DigitizationState = st.session_state["km_state"]
    opts: dict[str, Any] = st.session_state.get("km_opts", {})
    pipe = _load_pipeline(opts.get("weights_dir", weights_dir_str))

    # Top metrics strip
    cal = state.calibration
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Engine", "Vector PDF" if state.source_kind == "vector_pdf" else "Offline Raster ML")
    c2.metric("Mode / Start", f"{state.curve_type} (t₀={state.start_time:g})")
    c3.metric("Traced Arms", str(len(state.extracted_arms)))
    c4.metric(
        "Calibration Residual",
        f"{cal.x_residual_px:.2f} / {cal.y_residual_px:.2f} px" if cal else "Uncalibrated",
    )
    c5.metric("Last Run", f"{st.session_state.get('km_elapsed', 0.0):.1f}s")

    if state.needs_review or state.warnings:
        with st.expander(f"Review Notices ({len(state.warnings)})", expanded=state.needs_review):
            for w in state.warnings:
                st.warning(w)
    else:
        st.success("All automated QC checks passed.")

    # Always-visible closed-loop QC overlay
    qc_img = render_qc_overlay(state)
    st.image(qc_img, caption="Closed-Loop QC Overlay (colored solid = digitized curve, black dashed = refitted KM from reconstructed IPD)", use_container_width=True)

    # Five staged interactive tabs
    tab_arms, tab_rt, tab_axes, tab_seed, tab_results = st.tabs(
        [
            "Arms & Labels",
            "Risk Table & Mode",
            "Axis Calibration",
            "Add Missed Curve",
            "Results & Export",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Arms, Labels, Risk-Row Matching, Delete Spurious Arm, Manual N
    # ------------------------------------------------------------------
    with tab_arms:
        st.subheader("Confirm Curves, Labels, Starting N, and Risk-Table Row Pairing")
        st.caption(
            "Edits here re-run only fast Stage 4 math (<1 s) without re-running the neural networks. "
            "Uncheck **Keep** to remove a spurious trace (e.g. a dashed CI line), or enter **Starting N** when no risk table is present."
        )

        match_by_arm = {m.arm_id: m for m in state.arm_matches}
        rt_options: list[tuple[Optional[int], str]] = [(None, "— None (unmatched) —")]
        if state.risk_table and state.risk_table.n_risk_matrix:
            for r_idx, r_lbl in enumerate(state.risk_table.row_labels):
                n0 = state.risk_table.n_risk_matrix[r_idx][0] if state.risk_table.n_risk_matrix[r_idx] else None
                rt_options.append((r_idx, f"Row {r_idx + 1}: {r_lbl} (n₀={n0})"))

        with st.form("arms_edit_form"):
            new_labels: dict[int, str] = {}
            new_mapping: dict[int, Optional[int]] = {}
            new_n_overrides: dict[int, int] = {}
            drop_ids: list[int] = []

            for idx, arm in enumerate(state.extracted_arms):
                m = match_by_arm.get(arm.arm_id)
                cur_lbl = m.arm_label if m is not None else arm.label
                cur_row = m.risk_row_idx if m is not None else None
                color_hex = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]

                col_keep, col_chip, col_lbl, col_row, col_n = st.columns([0.6, 0.5, 2.2, 2.5, 1.2])
                keep_arm = col_keep.checkbox("Keep", value=True, key=f"keep_arm_{arm.arm_id}")
                col_chip.markdown(
                    f"<div style='width:22px;height:22px;border-radius:4px;background:{color_hex};margin-top:28px;border:1px solid #333;'></div>",
                    unsafe_allow_html=True,
                )
                lbl_val = col_lbl.text_input(
                    f"Arm {arm.arm_id + 1} Label",
                    value=cur_lbl,
                    key=f"lbl_arm_{arm.arm_id}",
                )
                opt_labels = [o[1] for o in rt_options]
                opt_keys = [o[0] for o in rt_options]
                default_opt_idx = opt_keys.index(cur_row) if cur_row in opt_keys else 0
                chosen_opt = col_row.selectbox(
                    f"Matched Risk Row ({m.match_reason if m else 'none'})",
                    options=opt_labels,
                    index=default_opt_idx,
                    key=f"row_arm_{arm.arm_id}",
                )
                chosen_row_idx = opt_keys[opt_labels.index(chosen_opt)]

                cur_n = state.n_init_overrides.get(arm.arm_id) or arm.n_init_hint or 0
                n_val = col_n.number_input(
                    "Override N (0=auto)",
                    min_value=0,
                    max_value=500000,
                    value=int(cur_n),
                    step=1,
                    key=f"n_arm_{arm.arm_id}",
                )

                if not keep_arm:
                    drop_ids.append(arm.arm_id)
                else:
                    new_labels[arm.arm_id] = lbl_val.strip() or f"Arm {arm.arm_id + 1}"
                    new_mapping[arm.arm_id] = chosen_row_idx
                    if n_val > 0:
                        new_n_overrides[arm.arm_id] = int(n_val)

            ref_choices = [(-1, "Auto (first arm with events)")] + [
                (a.arm_id, f"Arm {a.arm_id + 1}: {new_labels.get(a.arm_id, a.label)}")
                for a in state.extracted_arms
                if a.arm_id not in drop_ids
            ]
            ref_lbls = [c[1] for c in ref_choices]
            ref_sel = st.selectbox("Reference Arm for Cox Hazard Ratios", options=ref_lbls, index=0)
            ref_arm_id_val = ref_choices[ref_lbls.index(ref_sel)][0]
            ref_arm_id_arg = None if ref_arm_id_val < 0 else ref_arm_id_val

            apply_arms = st.form_submit_button("Apply Arm & Label Edits (<1s)", type="primary")

        if apply_arms:
            t_ed = time.perf_counter()
            # Clear overrides that were set back to 0
            for aid in list(state.n_init_overrides.keys()):
                if aid not in new_n_overrides:
                    state.n_init_overrides.pop(aid, None)
            pipe.recompute_from_edits(
                state,
                arm_labels=new_labels,
                arm_to_risk_row=new_mapping,
                n_init_overrides=new_n_overrides if new_n_overrides else None,
                drop_arm_ids=drop_ids if drop_ids else None,
                ref_arm_id=ref_arm_id_arg,
                compare_guyot=bool(opts.get("compare_guyot", False)),
                run_ensemble=bool(opts.get("run_ensemble", False)),
                ensemble_samples=int(opts.get("ensemble_samples", 25)),
                landmark_times=opts.get("landmark_times"),
            )
            st.session_state["km_elapsed"] = time.perf_counter() - t_ed
            st.rerun()

    # ------------------------------------------------------------------
    # TAB 2: Risk Table & Survival/CumInc Mode Editor
    # ------------------------------------------------------------------
    with tab_rt:
        st.subheader("Edit Risk Table, Curve Type, & Start Time")
        rt_df, rt_tps = risk_table_to_dataframe(state.risk_table)

        col_m1, col_m2, col_m3 = st.columns(3)
        edit_ct = col_m1.selectbox(
            "Curve Type",
            options=["survival", "cuminc"],
            index=0 if state.curve_type == "survival" else 1,
        )
        edit_start = col_m2.number_input("Start Time (t₀)", value=float(state.start_time), step=1.0)
        tp_str = col_m3.text_input(
            "Risk-Table Timepoints (comma-separated)",
            value=", ".join(f"{t:g}" for t in rt_tps),
        )

        edited_rt_df = st.data_editor(
            rt_df,
            num_rows="dynamic",
            use_container_width=True,
            key="rt_data_editor",
        )
        if st.button("Apply Risk Table & Mode Edits (<1s)", type="primary"):
            try:
                parsed_tps = parse_landmark_text(tp_str) or rt_tps
            except ValueError:
                st.error("Timepoints must be comma-separated numbers.")
                st.stop()
            new_rt = dataframe_to_risk_table(edited_rt_df, parsed_tps)
            t_ed = time.perf_counter()
            pipe.recompute_from_edits(
                state,
                risk_table=new_rt,
                curve_type=edit_ct,  # type: ignore[arg-type]
                start_time=float(edit_start),
                compare_guyot=bool(opts.get("compare_guyot", False)),
                run_ensemble=bool(opts.get("run_ensemble", False)),
                ensemble_samples=int(opts.get("ensemble_samples", 25)),
                landmark_times=opts.get("landmark_times"),
            )
            st.session_state["km_elapsed"] = time.perf_counter() - t_ed
            st.rerun()

    # ------------------------------------------------------------------
    # TAB 3: Axis Calibration Editor
    # ------------------------------------------------------------------
    with tab_axes:
        st.subheader("Inspect & Edit Axis Tick Calibration")
        if cal is not None:
            st.caption(
                f"Detected y-scale: **{cal.y_scale}** · "
                f"X inliers: **{cal.x_inliers}** (mean residual **{cal.x_residual_px:.2f} px**) · "
                f"Y inliers: **{cal.y_inliers}** (mean residual **{cal.y_residual_px:.2f} px**)"
            )
        col_ax1, col_ax2 = st.columns(2)
        with col_ax1:
            st.markdown("**X-Axis Ticks (Time)**")
            x_df = st.data_editor(
                ticks_to_dataframe(state.x_ticks_obs),
                num_rows="dynamic",
                use_container_width=True,
                key="x_ticks_editor",
            )
        with col_ax2:
            st.markdown("**Y-Axis Ticks (Survival / Incidence)**")
            y_df = st.data_editor(
                ticks_to_dataframe(state.y_ticks_obs),
                num_rows="dynamic",
                use_container_width=True,
                key="y_ticks_editor",
            )
        if st.button("Recalibrate Axes & Recompute (<1s)", type="primary"):
            new_x = dataframe_to_ticks(x_df)
            new_y = dataframe_to_ticks(y_df)
            if len(new_x) < 2 or len(new_y) < 2:
                st.error("Need at least 2 valid X-ticks and 2 valid Y-ticks to calibrate.")
            else:
                t_ed = time.perf_counter()
                pipe.recompute_from_edits(
                    state,
                    x_ticks_obs=new_x,
                    y_ticks_obs=new_y,
                    compare_guyot=bool(opts.get("compare_guyot", False)),
                    run_ensemble=bool(opts.get("run_ensemble", False)),
                    ensemble_samples=int(opts.get("ensemble_samples", 25)),
                    landmark_times=opts.get("landmark_times"),
                )
                st.session_state["km_elapsed"] = time.perf_counter() - t_ed
                st.rerun()

    # ------------------------------------------------------------------
    # TAB 4: Single-Click Missed-Curve Seeding (Runs ONLY 1 Stage 3 Call)
    # ------------------------------------------------------------------
    with tab_seed:
        st.subheader("Add a Missed Curve via Single-Click Seed")
        st.caption(
            "Click anywhere along a missed curve (or enter its pixel coordinates) and run a single Stage 3 "
            "Pass-2 trace (~3–5 s) without re-running Stage 1 or OCR."
        )
        img_w, img_h = state.image.size
        default_sx = float(state.layout.plot_panel.x1 + 0.55 * state.layout.plot_panel.width) if state.layout else img_w * 0.5
        default_sy = float(state.layout.plot_panel.y1 + 0.50 * state.layout.plot_panel.height) if state.layout else img_h * 0.5

        saved_seed = st.session_state.get("km_seed_xy")
        cur_sx = float(saved_seed[0]) if saved_seed else default_sx
        cur_sy = float(saved_seed[1]) if saved_seed else default_sy

        # Interactive Plotly click-picker (100% offline JS bundled in Plotly/Streamlit)
        try:
            import plotly.graph_objects as go

            fig_p = go.Figure()
            fig_p.add_trace(go.Image(z=np.asarray(state.image.convert("RGB"))))
            # Invisible clickable grid over plot panel so single click reports exact (x, y) pixel
            gx = np.linspace(
                state.layout.plot_panel.x1 if state.layout else 0.0,
                state.layout.plot_panel.x2 if state.layout else float(img_w),
                36,
            )
            gy = np.linspace(
                state.layout.plot_panel.y1 if state.layout else 0.0,
                state.layout.plot_panel.y2 if state.layout else float(img_h),
                24,
            )
            gxx, gyy = np.meshgrid(gx, gy)
            fig_p.add_trace(
                go.Scatter(
                    x=gxx.ravel(),
                    y=gyy.ravel(),
                    mode="markers",
                    marker={"size": 10, "opacity": 0.0},
                    hovertemplate="x=%{x:.0f} px, y=%{y:.0f} px<extra></extra>",
                    showlegend=False,
                )
            )
            fig_p.add_trace(
                go.Scatter(
                    x=[cur_sx],
                    y=[cur_sy],
                    mode="markers",
                    marker={"symbol": "cross-thin-open", "size": 18, "color": "#E63946", "line": {"width": 3}},
                    name="Selected seed",
                )
            )
            fig_p.update_layout(
                margin={"l": 0, "r": 0, "t": 10, "b": 0},
                height=min(560, max(360, int(img_h * 0.65))),
                xaxis={"showgrid": False, "range": [0, img_w]},
                yaxis={"showgrid": False, "range": [img_h, 0], "scaleanchor": "x"},
                dragmode="select",
            )
            ev = st.plotly_chart(fig_p, use_container_width=True, on_select="rerun", selection_mode="points", key="seed_picker")
            if ev and getattr(ev, "selection", None) and ev.selection.get("points"):
                pt = ev.selection["points"][0]
                cur_sx = float(pt["x"])
                cur_sy = float(pt["y"])
                st.session_state["km_seed_xy"] = (cur_sx, cur_sy)
        except Exception:
            st.image(render_seed_crosshair_preview(state.image, cur_sx, cur_sy), use_container_width=True)

        sc1, sc2, sc3 = st.columns([1.2, 1.2, 1.6])
        in_sx = sc1.number_input("Seed X (px)", min_value=0.0, max_value=float(img_w), value=cur_sx, step=2.0)
        in_sy = sc2.number_input("Seed Y (px)", min_value=0.0, max_value=float(img_h), value=cur_sy, step=2.0)
        sc3.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if sc3.button("Trace Curve at Seed Point", type="primary", use_container_width=True):
            t_ed = time.perf_counter()
            with st.spinner("Running single Pass-2 curve trace..."):
                pipe.recompute_from_edits(
                    state,
                    add_seed_click_px=(float(in_sx), float(in_sy)),
                    compare_guyot=bool(opts.get("compare_guyot", False)),
                    run_ensemble=bool(opts.get("run_ensemble", False)),
                    ensemble_samples=int(opts.get("ensemble_samples", 25)),
                    landmark_times=opts.get("landmark_times"),
                )
            st.session_state["km_elapsed"] = time.perf_counter() - t_ed
            st.rerun()

    # ------------------------------------------------------------------
    # TAB 5: Results, Statistical Summaries & Offline Downloads
    # ------------------------------------------------------------------
    with tab_results:
        st.subheader("Digitized Curve & Reconstructed IPD Summaries")

        if state.direct_curve_summaries:
            st.markdown("**Direct Digitized Curve Summaries** *(computed straight from step curves, no N required)*")
            dir_rows = []
            for ds in state.direct_curve_summaries:
                row: dict[str, Any] = {
                    "Arm": ds.arm_label,
                    "Median": "NR" if ds.median is None else round(ds.median, 2),
                    f"RMST (τ={ds.rmst_tau:.1f})": round(ds.rmst, 2),
                }
                for lt, lv in sorted(ds.landmarks.items()):
                    row[f"S({lt:g})"] = f"{lv * 100.0:.1f}%"
                dir_rows.append(row)
            st.dataframe(pd.DataFrame(dir_rows), use_container_width=True, hide_index=True)

        if state.arm_summaries:
            st.markdown("**Reconstructed IPD Arm Summaries (Constrained Censoring-Aware Primary)**")
            mae_by_arm = {r.arm_id: (r.km_mae, r.risk_table_mae) for r in state.arm_results_constrained}
            ipd_rows = []
            for s in state.arm_summaries:
                km_mae, rt_mae = mae_by_arm.get(s.arm_id, (float("nan"), None))
                med_str = "NR" if s.median is None else f"{s.median:.2f}"
                ci_lo = "NR" if s.median_ci_lower is None else f"{s.median_ci_lower:.2f}"
                ci_hi = "NR" if s.median_ci_upper is None else f"{s.median_ci_upper:.2f}"
                ipd_rows.append(
                    {
                        "Arm": s.arm_label,
                        "N": s.n,
                        "Events": s.events,
                        "Censored": s.censored,
                        "Median (95% CI)": f"{med_str} ({ci_lo}–{ci_hi})",
                        f"RMST (τ={s.rmst_tau:.1f})": round(s.rmst, 2),
                        "IPD Refit MAE": round(km_mae, 4),
                        "Risk-Table MAE": "—" if rt_mae is None else round(rt_mae, 2),
                    }
                )
            st.dataframe(pd.DataFrame(ipd_rows), use_container_width=True, hide_index=True)
        else:
            st.info(
                "No risk table or starting N was available for Stage 4 IPD reconstruction (KMDigitize never fabricates N). "
                "Enter starting N per arm in the **Arms & Labels** tab or add a risk table in **Risk Table & Mode** to unlock IPD."
            )

        if state.pairwise_comparisons:
            st.markdown("**Pairwise Hazard Ratios & Log-Rank Tests (Reconstructed IPD)**")
            pw_rows = []
            for c in state.pairwise_comparisons:
                pw_rows.append(
                    {
                        "Reference": c.ref_arm_label,
                        "Comparator": c.comp_arm_label,
                        "Cox HR": "Not converged (separation)" if not c.cox_converged else f"{c.hazard_ratio:.2f}",
                        "95% CI": "—" if not c.cox_converged else f"{c.hr_ci_lower:.2f}–{c.hr_ci_upper:.2f}",
                        "Cox p": "—" if not c.cox_converged else f"{c.cox_p_value:.4g}",
                        "Log-rank χ²": round(c.logrank_chi2, 2),
                        "Log-rank p": f"{c.logrank_p_value:.4g}",
                    }
                )
            st.dataframe(pd.DataFrame(pw_rows), use_container_width=True, hide_index=True)

        if state.arm_results_guyot:
            st.markdown("**Side-by-Side Guyot (2012) Comparison**")
            g_rows = [
                {
                    "Arm": g.arm_label,
                    "N": g.n_reconstructed,
                    "Events": g.n_events,
                    "Censored": g.n_censored,
                    "Guyot KM MAE": round(g.km_mae, 4),
                    "Guyot Risk-Table MAE": "—" if g.risk_table_mae is None else round(g.risk_table_mae, 2),
                }
                for g in state.arm_results_guyot
            ]
            st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)

        if state.ensemble_results:
            st.markdown("**PAVA Admissible Ensemble Uncertainty (5th / 50th / 95th Percentiles)**")
            e_rows = []
            for aid, ens in state.ensemble_results.items():
                lbl = ens.point_estimate.arm_label
                m50 = "NR" if ens.median_p50 is None else f"{ens.median_p50:.2f}"
                m05 = "NR" if ens.median_p05 is None else f"{ens.median_p05:.2f}"
                m95 = "NR" if ens.median_p95 is None else f"{ens.median_p95:.2f}"
                e_rows.append(
                    {
                        "Arm": lbl,
                        "Median p50 [p05–p95]": f"{m50} [{m05}–{m95}]",
                        "RMST p50 [p05–p95]": f"{ens.rmst_p50:.2f} [{ens.rmst_p05:.2f}–{ens.rmst_p95:.2f}]",
                        "Exact RT Match": ens.exact_risk_table_match,
                    }
                )
            st.dataframe(pd.DataFrame(e_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Offline Downloads")
        zip_bytes, files_map = build_export_zip_bytes(state)
        stem = state.source_path.stem if state.source_path else "kmdigitize_output"

        dl_cols = st.columns(4)
        dl_cols[0].download_button(
            "Download All (.zip)",
            data=zip_bytes,
            file_name=f"{stem}_kmdigitize.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )
        if "ipd.csv" in files_map:
            dl_cols[1].download_button(
                "Download ipd.csv",
                data=files_map["ipd.csv"],
                file_name=f"{stem}_ipd.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if "curves.csv" in files_map:
            dl_cols[2].download_button(
                "Download curves.csv",
                data=files_map["curves.csv"],
                file_name=f"{stem}_curves.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if "qc_overlay.png" in files_map:
            dl_cols[3].download_button(
                "Download qc_overlay.png",
                data=files_map["qc_overlay.png"],
                file_name=f"{stem}_qc_overlay.png",
                mime="image/png",
                use_container_width=True,
            )

        with st.expander("Preview JSON Summary"):
            if "summary.json" in files_map:
                st.json(json.loads(files_map["summary.json"].decode("utf-8")))


if __name__ == "__main__":
    run_streamlit_app()
