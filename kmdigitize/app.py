"""100% Offline Local Streamlit Interactive Review App for KMDigitize.

Zero cloud calls, zero telemetry — confidential HTA/NICE figures stay strictly on localhost.
Launch with:
    streamlit run app.py
or:
    python -m streamlit run kmdigitize/app.py
"""

from __future__ import annotations

import base64
import copy
import hashlib
import inspect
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

from kmdigitize.ml.stage2_ocr.calibration import TickObservation, parse_tick_number, y_scale_divisor
from kmdigitize.ml.stage2_ocr.risk_table import ParsedRiskTable
from kmdigitize.pdf_scanner import (
    CandidateKMFigure,
    detect_panel_candidates_on_image,
    scan_pdf_for_km_candidates,
)
from kmdigitize.pipeline import (
    DigitizationState,
    KMDigitizePipeline,
    _effective_curve_type,
    export_outputs,
    render_qc_overlay,
)
from kmdigitize.reconstruction.stats import compute_study_summary

OVERLAY_PALETTE = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#7B2CBF", "#264653"]
OVERLAY_COLOR_NAMES = ["Red", "Navy", "Teal", "Orange", "Purple", "Slate"]


def get_arm_display_label(state: DigitizationState, arm_id: int) -> str:
    """Return the exact display label shown in Arms & Labels / QC Overlay for ``arm_id``."""
    for m in state.arm_matches:
        if m.arm_id == arm_id and m.arm_label:
            return str(m.arm_label)
    for idx, a in enumerate(state.extracted_arms):
        if a.arm_id == arm_id:
            return str(a.label or f"Arm {idx + 1}")
    return f"Arm {arm_id + 1}"

LOCAL_EXAMPLES: dict[str, str] = {
    "NICE TA876 — CheckMate 816 EFS (2 arms)": "benchmarks/nice_ta/ta876_imgs/flate_007_1191x557.png",
    "NICE TA876 — CheckMate 816 OS (2 arms)": "benchmarks/nice_ta/ta876_imgs/flate_008_891x462.png",
    "NICE TA876 — CheckMate 816 TTDM (2 arms)": "benchmarks/nice_ta/ta876_imgs/flate_009_879x660.png",
    "NICE TA876 — CheckMate 816 pCR (4 arms)": "benchmarks/nice_ta/ta876_imgs/flate_011_754x610.png",
    "NICE TA876 — Full 498-Page Committee Papers PDF (Try PDF Scanner!)": "benchmarks/nice_ta/ta876_Committee_nbsp_papers_PDF_6_98_MB.pdf",
    "NEJM — AZD1222 Vaccine CumInc (Day 15, N=17,662)": "benchmarks/pmc_domains/images/vaccine_id_PMC8522798_f4.jpg",
    "PMC — Orthopaedics Wrapped Risk Table + Dashed CIs": "benchmarks/pmc_domains/images/orthopaedics_PMC11401573_fig3.jpg",
    "PMC — ESC 5-Arm 3-Panel Composite (Try Panel Splitter!)": "benchmarks/pmc_domains/images/cardiology_PMC10966276_ehf214665-fi.jpg",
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


def crop_pil_by_frac(
    img: Image.Image,
    crop_box_frac: Optional[tuple[float, float, float, float]],
) -> Image.Image:
    """Return the exact cropped sub-image for fractional box ``(fx1, fy1, fx2, fy2)``."""
    if crop_box_frac is None:
        return img.convert("RGB")
    fx1, fy1, fx2, fy2 = crop_box_frac
    w, h = img.size
    x1 = max(0, min(w - 2, int(round(fx1 * w))))
    y1 = max(0, min(h - 2, int(round(fy1 * h))))
    x2 = max(x1 + 2, min(w, int(round(fx2 * w))))
    y2 = max(y1 + 2, min(h, int(round(fy2 * h))))
    return img.convert("RGB").crop((x1, y1, x2, y2))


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
    return render_multi_pin_preview(img, [(seed_x, seed_y)])


def render_multi_pin_preview(
    img: Image.Image,
    pins: list[tuple[float, float]],
) -> Image.Image:
    """Draw numbered red/white target pins (and step preview when >= 2 pins) onto a copy of ``img``."""
    prev = img.convert("RGB").copy()
    if not pins:
        return prev
    draw = ImageDraw.Draw(prev)
    r = max(9, int(round(min(prev.width, prev.height) / 50)))
    if len(pins) >= 2:
        s_pins = sorted(pins, key=lambda p: p[0])
        poly: list[tuple[float, float]] = []
        for idx, (px, py) in enumerate(s_pins):
            if idx > 0:
                poly.append((px, s_pins[idx - 1][1]))
            poly.append((px, py))
        draw.line(poly, fill=(230, 57, 70), width=2)
    for px, py in pins:
        x, y = int(round(px)), int(round(py))
        draw.line([(x - r, y), (x + r, y)], fill=(255, 255, 255), width=5)
        draw.line([(x, y - r), (x, y + r)], fill=(255, 255, 255), width=5)
        draw.line([(x - r, y), (x + r, y)], fill=(230, 57, 70), width=3)
        draw.line([(x, y - r), (x, y + r)], fill=(230, 57, 70), width=3)
        draw.ellipse([(x - r // 2, y - r // 2), (x + r // 2, y + r // 2)], outline=(230, 57, 70), width=2)
    return prev


def render_curve_edit_base(
    state: DigitizationState,
    focus_arm_id: Optional[int] = None,
) -> Image.Image:
    """Render the base figure for the Fix/Add Curves editor, bold-highlighting ``focus_arm_id`` when fixing."""
    sb_im = state.image.convert("RGB").copy()
    draw_s = ImageDraw.Draw(sb_im)
    # Draw non-focused arms first (dimmed when fixing a specific arm, normal when adding a new arm)
    for pass_i in (0, 1):
        for idx, arm in enumerate(state.extracted_arms):
            is_focus = focus_arm_id is not None and arm.arm_id == focus_arm_id
            if (pass_i == 0 and is_focus) or (pass_i == 1 and not is_focus):
                continue
            if len(arm.steps_px) < 2:
                continue
            if focus_arm_id is not None and not is_focus:
                rgb_c = (155, 165, 178)
                lw = 1
            else:
                hex_c = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)].lstrip("#")
                rgb_c = (int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16))
                lw = 3 if is_focus else 2
            poly: list[tuple[float, float]] = []
            for j in range(len(arm.steps_px)):
                x_j, y_j = arm.steps_px[j]
                if j > 0:
                    poly.append((x_j, arm.steps_px[j - 1][1]))
                poly.append((x_j, y_j))
            draw_s.line(poly, fill=rgb_c, width=lw)
    return sb_im


def render_calibration_overlay(state: DigitizationState) -> Image.Image:
    """Render visual axis-tick calibration overlay showing exact X/Y tick pixels and parsed values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_arr = np.asarray(state.image.convert("RGB"))
    h, w = img_arr.shape[:2]
    fig, ax = plt.subplots(figsize=(max(7.0, w / 120.0), max(4.8, h / 120.0)), dpi=135)
    ax.imshow(img_arr)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    # Keep pixel axes visible so users can easily read (x_px, y_px) when adding a missing tick!
    ax.set_xlabel("Image X (pixels)", fontsize=8)
    ax.set_ylabel("Image Y (pixels)", fontsize=8)
    ax.tick_params(labelsize=7)

    panel = state.layout.plot_panel if state.layout is not None else None
    spine_x_y = state.spine.x_spine_y if state.spine is not None else (panel.y2 if panel else h * 0.8)
    spine_y_x = state.spine.y_spine_x if state.spine is not None else (panel.x1 if panel else w * 0.12)

    for obs in state.x_ticks_obs:
        if obs.parsed_value is None:
            continue
        ax.axvline(obs.px, color="#00B4D8", linestyle=":", linewidth=0.9, alpha=0.65)
        ax.scatter([obs.px], [spine_x_y], color="#E76F51", edgecolor="white", s=46, zorder=6)
        ax.text(
            obs.px,
            min(h - 6, spine_x_y + 14),
            f"{obs.parsed_value:g}\n({obs.px:.0f}px)",
            color="#B51700",
            fontsize=6.5,
            ha="center",
            va="top",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.82, "edgecolor": "#E76F51", "linewidth": 0.6},
            zorder=7,
        )

    for obs in state.y_ticks_obs:
        if obs.parsed_value is None:
            continue
        ax.axhline(obs.px, color="#9B5DE5", linestyle=":", linewidth=0.9, alpha=0.60)
        ax.scatter([spine_y_x], [obs.px], color="#2A9D8F", edgecolor="white", s=46, zorder=6)
        ax.text(
            max(4, spine_y_x - 10),
            obs.px,
            f"{obs.parsed_value:g} ({obs.px:.0f}px)",
            color="#11645A",
            fontsize=6.5,
            ha="right",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.82, "edgecolor": "#2A9D8F", "linewidth": 0.6},
            zorder=7,
        )

    ax.set_title("Axis Calibration Check — Orange = X-ticks (Time), Green = Y-ticks (Survival / Incidence)", fontsize=9, pad=5)
    fig.tight_layout(pad=0.35)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf, mode="RGB")


def build_calibration_plotly_figure(state: DigitizationState) -> Any:
    """Build an interactive, pan-first & zoomable Plotly axis-calibration inspection plot with boxed value+(px) labels."""
    import plotly.graph_objects as go

    img_arr = np.asarray(state.image.convert("RGB"))
    h, w = img_arr.shape[:2]
    panel = state.layout.plot_panel if state.layout is not None else None
    spine_x_y = state.spine.x_spine_y if state.spine is not None else (panel.y2 if panel else h * 0.8)
    spine_y_x = state.spine.y_spine_x if state.spine is not None else (panel.x1 if panel else w * 0.12)

    fig = go.Figure()
    fig.add_trace(
        go.Image(
            z=img_arr,
            hovertemplate="Image pixel: x=%{x:.0f} px, y=%{y:.0f} px<extra></extra>",
        )
    )

    shapes: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    x_pxs, x_ys, x_hovers = [], [], []
    for obs in state.x_ticks_obs:
        if obs.parsed_value is None:
            continue
        shapes.append(
            {
                "type": "line",
                "x0": obs.px,
                "x1": obs.px,
                "y0": 0,
                "y1": h,
                "line": {"color": "rgba(0, 180, 216, 0.55)", "width": 1, "dash": "dot"},
            }
        )
        x_pxs.append(float(obs.px))
        x_ys.append(float(spine_x_y))
        x_hovers.append(f"X-tick: value={obs.parsed_value:g}<br>px={obs.px:.1f} px (raw: '{obs.raw_text}')")
        annotations.append(
            {
                "x": float(obs.px),
                "y": float(min(h - 8, spine_x_y + 14)),
                "text": f"<b>{obs.parsed_value:g}</b><br>({obs.px:.0f}px)",
                "showarrow": False,
                "xanchor": "center",
                "yanchor": "top",
                "font": {"size": 10, "color": "#B51700"},
                "bgcolor": "rgba(255, 255, 255, 0.88)",
                "bordercolor": "#E76F51",
                "borderwidth": 1,
                "borderpad": 2,
            }
        )

    if x_pxs:
        fig.add_trace(
            go.Scatter(
                x=x_pxs,
                y=x_ys,
                mode="markers",
                name="X-ticks (Time)",
                marker={"size": 10, "color": "#E76F51", "line": {"width": 1.5, "color": "#FFFFFF"}},
                hovertext=x_hovers,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    y_xs, y_pxs, y_hovers = [], [], []
    for obs in state.y_ticks_obs:
        if obs.parsed_value is None:
            continue
        shapes.append(
            {
                "type": "line",
                "x0": 0,
                "x1": w,
                "y0": obs.px,
                "y1": obs.px,
                "line": {"color": "rgba(155, 93, 229, 0.50)", "width": 1, "dash": "dot"},
            }
        )
        y_xs.append(float(spine_y_x))
        y_pxs.append(float(obs.px))
        y_hovers.append(f"Y-tick: value={obs.parsed_value:g}<br>px={obs.px:.1f} px (raw: '{obs.raw_text}')")
        annotations.append(
            {
                "x": float(max(6, spine_y_x - 10)),
                "y": float(obs.px),
                "text": f"<b>{obs.parsed_value:g}</b> ({obs.px:.0f}px)",
                "showarrow": False,
                "xanchor": "right",
                "yanchor": "middle",
                "font": {"size": 10, "color": "#11645A"},
                "bgcolor": "rgba(255, 255, 255, 0.88)",
                "bordercolor": "#2A9D8F",
                "borderwidth": 1,
                "borderpad": 2,
            }
        )

    if y_pxs:
        fig.add_trace(
            go.Scatter(
                x=y_xs,
                y=y_pxs,
                mode="markers",
                name="Y-ticks (Survival / Incidence)",
                marker={"size": 10, "color": "#2A9D8F", "line": {"width": 1.5, "color": "#FFFFFF"}},
                hovertext=y_hovers,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    disp_h = int(np.clip(round(h * (780.0 / max(w, 1))) + 40, 380, 620))
    fig.update_layout(
        shapes=shapes,
        annotations=annotations,
        margin={"l": 45, "r": 12, "t": 34, "b": 40},
        height=disp_h,
        xaxis={
            "title": "Image X (pixels)",
            "range": [0, w],
            "showgrid": False,
            "constrain": "domain",
        },
        yaxis={
            "title": "Image Y (pixels)",
            "range": [h, 0],
            "showgrid": False,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        dragmode="pan",
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
    )
    return fig


def build_qc_plotly_figure(
    state: DigitizationState,
    show_digitized: bool = True,
    show_reconstructed: bool = True,
    show_panel_box: bool = True,
    show_censor_marks: bool = True,
    uirevision: str = "qc",
) -> Any:
    """Build a pan-first, scroll-zoomable Plotly closed-loop QC overlay over the exact original figure.

    Preserves zoom/pan viewport via ``uirevision`` when toggling layers on/off so users can zoom
    into crossings or tails and compare digitized / reconstructed curves pixel-for-pixel against
    the raw underlying plot without any jump or resize.
    """
    import plotly.graph_objects as go
    from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier

    img_arr = np.asarray(state.image.convert("RGB"))
    h, w = img_arr.shape[:2]

    fig = go.Figure()
    fig.add_trace(go.Image(z=img_arr, hoverinfo="skip"))

    shapes: list[dict[str, Any]] = []
    if show_panel_box and state.layout is not None:
        p = state.layout.plot_panel
        shapes.append(
            {
                "type": "rect",
                "x0": float(p.x1),
                "y0": float(p.y1),
                "x1": float(p.x2),
                "y1": float(p.y2),
                "line": {"color": "#00B4D8", "width": 1.6, "dash": "dot"},
                "fillcolor": "rgba(0,0,0,0)",
            }
        )

    dash_styles = ["dash", "dashdot", "dot", "longdash", "longdashdot", "dash"]
    color_by_arm_id: dict[int, str] = {}
    dash_by_arm_id: dict[int, str] = {}
    y_scale_lbl = (
        "%"
        if (state.source_kind != "vector_pdf" and state.calibration is not None and state.calibration.y_scale == "percent")
        else ""
    )

    for idx, arm in enumerate(state.extracted_arms):
        col = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]
        dash = dash_styles[idx % len(dash_styles)]
        color_by_arm_id[arm.arm_id] = col
        dash_by_arm_id[arm.arm_id] = dash
        disp_lbl = get_arm_display_label(state, arm.arm_id)

        if show_digitized and arm.steps_px:
            xs = [float(pt[0]) for pt in arm.steps_px]
            ys = [float(pt[1]) for pt in arm.steps_px]
            t_arr = arm.times if len(arm.times) == len(xs) else np.zeros(len(xs))
            v_arr = arm.values if len(arm.values) == len(xs) else np.zeros(len(xs))
            custom = np.column_stack([t_arr, v_arr])
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"Digitized: {disp_lbl}",
                    line={"shape": "hv", "color": col, "width": 2.8},
                    opacity=0.72,
                    customdata=custom,
                    hovertemplate=(
                        f"<b>Digitized: {disp_lbl}</b><br>"
                        f"t = %{{customdata[0]:.2f}}, y = %{{customdata[1]:.2f}}{y_scale_lbl}<extra></extra>"
                    ),
                )
            )
        if show_digitized and show_censor_marks and arm.censor_px:
            cxs = [float(pt[0]) for pt in arm.censor_px]
            cys = [float(pt[1]) for pt in arm.censor_px]
            fig.add_trace(
                go.Scatter(
                    x=cxs,
                    y=cys,
                    mode="markers",
                    name=f"Censored: {disp_lbl}",
                    marker={"symbol": "cross-thin-open", "size": 7, "color": col, "line": {"width": 1.4, "color": col}},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    if show_reconstructed and state.calibration is not None and state.arm_results_constrained:
        y_scale = "proportion" if state.source_kind == "vector_pdf" else state.calibration.y_scale
        for idx, res in enumerate(state.arm_results_constrained):
            km = fit_kaplan_meier(res.ipd["time"].to_numpy(), res.ipd["status"].to_numpy(), start_time=state.start_time)
            kt = km["times"]
            ks = km["survival"]
            eff_ct = _effective_curve_type(state)
            if eff_ct == "cumhaz":
                ky = -np.log(np.clip(ks, 1e-12, 1.0))
            elif eff_ct == "cuminc":
                ky = 1.0 - ks
            else:
                ky = ks
            ky = ky * y_scale_divisor(y_scale)
            px_x, px_y = state.calibration.data_to_px(kt, ky)
            arm_col = color_by_arm_id.get(res.arm_id, OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)])
            arm_dash = dash_by_arm_id.get(res.arm_id, dash_styles[idx % len(dash_styles)])
            disp_lbl = get_arm_display_label(state, res.arm_id)
            custom_r = np.column_stack([kt, ky])
            # Subtle white halo so dashed IPD refit stays crisp over dense lines
            fig.add_trace(
                go.Scatter(
                    x=px_x,
                    y=px_y,
                    mode="lines",
                    line={"shape": "hv", "color": "rgba(255,255,255,0.65)", "width": 3.0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=px_x,
                    y=px_y,
                    mode="lines",
                    name=f"Reconstructed IPD: {disp_lbl}",
                    line={"shape": "hv", "color": arm_col, "width": 2.0, "dash": arm_dash},
                    customdata=custom_r,
                    hovertemplate=(
                        f"<b>Reconstructed IPD: {disp_lbl}</b><br>"
                        f"t = %{{customdata[0]:.2f}}, y = %{{customdata[1]:.2f}}{y_scale_lbl}<extra></extra>"
                    ),
                )
            )

    disp_h = int(np.clip(round(h * (820.0 / max(w, 1))) + 48, 400, 660))
    fig.update_layout(
        shapes=shapes,
        margin={"l": 6, "r": 6, "t": 40, "b": 6},
        height=disp_h,
        xaxis={
            "range": [0, w],
            "visible": False,
            "showgrid": False,
            "constrain": "domain",
        },
        yaxis={
            "range": [h, 0],
            "visible": False,
            "showgrid": False,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        dragmode="pan",
        hovermode="closest",
        uirevision=uirevision,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 11},
        },
    )
    return fig


def update_pairwise_reference_arm(
    state: DigitizationState,
    ref_arm_id: int,
    landmark_times: Optional[list[float]] = None,
) -> None:
    """Recompute pairwise Cox HR, Log-rank, and ensemble HR intervals against ``ref_arm_id`` (<15ms)."""
    if state.ipd_constrained is None or state.ipd_constrained.empty:
        return
    eff_lms = landmark_times
    if eff_lms is None and state.direct_curve_summaries:
        eff_lms = sorted(state.direct_curve_summaries[0].landmarks.keys())
    arm_stats, comps = compute_study_summary(
        state.ipd_constrained,
        landmark_times=eff_lms,
        ref_arm_id=int(ref_arm_id),
        start_time=state.start_time,
    )
    state.arm_summaries = arm_stats
    state.pairwise_comparisons = comps
    if state.ensemble_results and int(ref_arm_id) in state.ensemble_results:
        from kmdigitize.reconstruction.constrained_ipd import compute_ensemble_pairwise_hr

        avail_ids = sorted(int(v) for v in state.ipd_constrained["arm_id"].unique())
        state.ensemble_pairwise_hrs = [
            compute_ensemble_pairwise_hr(state.ensemble_results[int(ref_arm_id)], state.ensemble_results[cid])
            for cid in avail_ids
            if cid != int(ref_arm_id) and cid in state.ensemble_results
        ]
    else:
        state.ensemble_pairwise_hrs = []


def extract_box_crop_from_plotly_event(
    event: Any,
    img_w: int,
    img_h: int,
) -> Optional[tuple[float, float, float, float]]:
    """Extract normalized ``(fx1, fy1, fx2, fy2)`` crop rectangle from a Plotly box-selection event."""
    if not event:
        return None
    sel = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if not sel:
        return None

    xs: list[float] = []
    ys: list[float] = []
    boxes = sel.get("box", []) if isinstance(sel, dict) else getattr(sel, "box", [])
    if boxes:
        b0 = boxes[0]
        bx = b0.get("x") if isinstance(b0, dict) else getattr(b0, "x", None)
        by = b0.get("y") if isinstance(b0, dict) else getattr(b0, "y", None)
        if bx and by and len(bx) >= 2 and len(by) >= 2:
            xs = [float(bx[0]), float(bx[1])]
            ys = [float(by[0]), float(by[1])]

    if not xs:
        pts = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
        if len(pts) >= 2:
            xs = [float(p["x"]) for p in pts if "x" in p]
            ys = [float(p["y"]) for p in pts if "y" in p]

    if len(xs) < 2 or len(ys) < 2:
        return None

    x1 = max(0.0, min(float(img_w), min(xs)))
    x2 = max(0.0, min(float(img_w), max(xs)))
    y1 = max(0.0, min(float(img_h), min(ys)))
    y2 = max(0.0, min(float(img_h), max(ys)))
    if (x2 - x1) < max(16.0, 0.04 * img_w) or (y2 - y1) < max(16.0, 0.04 * img_h):
        return None
    return (x1 / float(img_w), y1 / float(img_h), x2 / float(img_w), y2 / float(img_h))


def extract_seed_xy_from_plotly_event(event: Any) -> Optional[tuple[float, float]]:
    """Extract clicked pixel ``(x, y)`` (or box center) from a Plotly point/box selection event."""
    if not event:
        return None
    sel = event.get("selection") if isinstance(event, dict) else getattr(event, "selection", None)
    if not sel:
        return None

    boxes = sel.get("box", []) if isinstance(sel, dict) else getattr(sel, "box", [])
    if boxes:
        b0 = boxes[0]
        bx = b0.get("x") if isinstance(b0, dict) else getattr(b0, "x", None)
        by = b0.get("y") if isinstance(b0, dict) else getattr(b0, "y", None)
        if bx and by and len(bx) >= 2 and len(by) >= 2:
            return (0.5 * (float(bx[0]) + float(bx[1])), 0.5 * (float(by[0]) + float(by[1])))

    pts = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
    if pts:
        # Average selected point(s) cleanly (single click -> exact point!)
        xs = [float(p["x"]) for p in pts if "x" in p]
        ys = [float(p["y"]) for p in pts if "y" in p]
        if xs and ys:
            return (float(np.mean(xs)), float(np.mean(ys)))
    return None


def format_pairwise_row(comp: Any, invert: bool = False) -> dict[str, Any]:
    """Format one ``PairwiseComparisonStats`` row cleanly, optionally inverting HR & 95% CI."""
    if not comp.cox_converged or not np.isfinite(comp.hazard_ratio) or comp.hazard_ratio <= 0:
        contrast = (
            f"{comp.ref_arm_label} vs {comp.comp_arm_label}"
            if invert
            else f"{comp.comp_arm_label} vs {comp.ref_arm_label}"
        )
        return {
            "Contrast (Arm vs Ref)": contrast,
            "Reference Arm": comp.comp_arm_label if invert else comp.ref_arm_label,
            "Cox HR": "Not converged (separation)",
            "95% CI": "—",
            "Cox p": "—",
            "Log-rank χ²": round(float(comp.logrank_chi2), 2),
            "Log-rank p": f"{float(comp.logrank_p_value):.4g}",
        }

    if invert:
        hr = 1.0 / float(comp.hazard_ratio)
        lo = 1.0 / float(comp.hr_ci_upper) if (np.isfinite(comp.hr_ci_upper) and comp.hr_ci_upper > 0) else float("nan")
        hi = 1.0 / float(comp.hr_ci_lower) if (np.isfinite(comp.hr_ci_lower) and comp.hr_ci_lower > 0) else float("nan")
        contrast = f"{comp.ref_arm_label} vs {comp.comp_arm_label}"
        ref_lbl = comp.comp_arm_label
    else:
        hr = float(comp.hazard_ratio)
        lo = float(comp.hr_ci_lower)
        hi = float(comp.hr_ci_upper)
        contrast = f"{comp.comp_arm_label} vs {comp.ref_arm_label}"
        ref_lbl = comp.ref_arm_label

    ci_str = f"{lo:.2f}–{hi:.2f}" if (np.isfinite(lo) and np.isfinite(hi)) else "—"
    return {
        "Contrast (Arm vs Ref)": contrast,
        "Reference Arm": ref_lbl,
        "Cox HR": f"{hr:.2f}",
        "95% CI": ci_str,
        "Cox p": f"{float(comp.cox_p_value):.4g}",
        "Log-rank χ²": round(float(comp.logrank_chi2), 2),
        "Log-rank p": f"{float(comp.logrank_p_value):.4g}",
    }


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
            for _key, path in written.items():
                if path.exists():
                    data = path.read_bytes()
                    file_bytes[path.name] = data
                    zf.writestr(path.name, data)
        return zip_buf.getvalue(), file_bytes


def load_pdf_preview(pdf_bytes: bytes, page_index: int, dpi: int = 160) -> tuple[Image.Image, int]:
    """Render a PDF page from in-memory bytes using PyMuPDF and return ``(PIL.Image, num_pages)``."""
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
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


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return total page count of a PDF without rasterizing any page."""
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        import fitz  # type: ignore[import-not-found]

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return len(doc)
    finally:
        doc.close()


def sort_km_candidates(
    candidates: list[CandidateKMFigure],
    mode: str = "page",
) -> list[CandidateKMFigure]:
    """Order detected KM plot candidates either by PDF page/reading order or highest confidence."""
    if mode == "confidence":
        return sorted(candidates, key=lambda c: (-float(c.km_score), int(c.page_index), int(c.panel_index)))
    return sorted(candidates, key=lambda c: (int(c.page_index), int(c.panel_index)))


def format_candidate_label(
    cand: CandidateKMFigure,
    idx: int,
    total: int,
    is_pdf: bool = True,
) -> str:
    """Format a concise, informative label for the candidate dropdown cycler."""
    parts: list[str] = [f"{idx + 1}/{total}"]
    if is_pdf:
        parts.append(f"Page {cand.page_index + 1}")
    if cand.n_panels_on_page > 1 or not is_pdf:
        parts.append(f"Panel {cand.panel_index + 1}/{cand.n_panels_on_page}")
    parts.append(f"[{cand.confidence_tier}]")
    if cand.has_risk_table:
        parts.append("Risk table")
    head = " · ".join(parts)
    if cand.caption_snippet:
        snip = cand.caption_snippet[:68] + ("…" if len(cand.caption_snippet) > 68 else "")
        return f"{head} — {snip}"
    return head


def _make_clickable_plotly_image(
    img: Image.Image,
    dragmode: Any,
    grid_nx: int,
    grid_ny: int,
    x_bounds: Optional[tuple[float, float]] = None,
    y_bounds: Optional[tuple[float, float]] = None,
    marker_xy: Optional[tuple[float, float]] = None,
    max_height: int = 580,
    lock_view: bool = False,
) -> Any:
    """Build an interactive offline Plotly figure over ``img`` with an SVG clickable/box-selectable grid (<1000 pts)."""
    import plotly.graph_objects as go

    arr = np.asarray(img.convert("RGB"))
    img_h, img_w = arr.shape[:2]
    x0, x1 = x_bounds if x_bounds is not None else (0.0, float(img_w))
    y0, y1 = y_bounds if y_bounds is not None else (0.0, float(img_h))

    gx = np.linspace(x0, x1, max(4, grid_nx))
    gy = np.linspace(y0, y1, max(4, grid_ny))
    gxx, gyy = np.meshgrid(gx, gy)

    fig = go.Figure()
    fig.add_trace(go.Image(z=arr, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=gxx.ravel(),
            y=gyy.ravel(),
            mode="markers",
            marker={"size": 24, "symbol": "square", "color": "rgba(255,255,255,0.005)"},
            hovertemplate="x=%{x:.0f} px, y=%{y:.0f} px<extra></extra>",
            showlegend=False,
        )
    )
    if marker_xy is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(marker_xy[0])],
                y=[float(marker_xy[1])],
                mode="markers",
                marker={
                    "symbol": "cross-thin-open",
                    "size": 22,
                    "color": "#E63946",
                    "line": {"width": 3, "color": "#E63946"},
                },
                name="Selected seed",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[float(marker_xy[0])],
                y=[float(marker_xy[1])],
                mode="markers",
                marker={
                    "symbol": "circle-open",
                    "size": 18,
                    "color": "#FFFFFF",
                    "line": {"width": 2, "color": "#E63946"},
                },
                showlegend=False,
                hoverinfo="skip",
            )
        )

    disp_h = int(np.clip(round(img_h * (780.0 / max(img_w, 1))), 340, max_height))
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        height=disp_h,
        xaxis={
            "showgrid": False,
            "range": [0, img_w],
            "constrain": "domain",
            "visible": False,
            "fixedrange": bool(lock_view),
        },
        yaxis={
            "showgrid": False,
            "range": [img_h, 0],
            "scaleanchor": "x",
            "scaleratio": 1,
            "visible": False,
            "fixedrange": bool(lock_view),
        },
        dragmode=False if lock_view else dragmode,
        hovermode="closest",
        clickmode="event+select",
        showlegend=False,
    )
    return fig


_SEED_PICKER_COMPONENT: Any = None


def pil_to_png_data_uri(img: Image.Image) -> str:
    """Encode a PIL image as an offline base64 PNG data URI."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _get_exact_seed_picker_component() -> Any:
    """Register (once per active Streamlit runtime) an offline exact-pixel multi-pin component with red crosshair cursor."""
    global _SEED_PICKER_COMPONENT
    import streamlit as st

    mgr = st.components.v2.get_bidi_component_manager()
    if _SEED_PICKER_COMPONENT is not None and mgr.get("kmdigitize_curve_pin_picker") is not None:
        return _SEED_PICKER_COMPONENT

    red_cross_svg = (
        "data:image/svg+xml;utf8,"
        "%3Csvg xmlns='http://www.w3.org/2000/svg' width='28' height='28' viewBox='0 0 28 28'%3E"
        "%3Cline x1='14' y1='2' x2='14' y2='26' stroke='%23FFFFFF' stroke-width='4.5'/%3E"
        "%3Cline x1='2' y1='14' x2='26' y2='14' stroke='%23FFFFFF' stroke-width='4.5'/%3E"
        "%3Cline x1='14' y1='2' x2='14' y2='26' stroke='%23E63946' stroke-width='2.4'/%3E"
        "%3Cline x1='2' y1='14' x2='26' y2='14' stroke='%23E63946' stroke-width='2.4'/%3E"
        "%3Ccircle cx='14' cy='14' r='4.5' fill='none' stroke='%23E63946' stroke-width='1.5'/%3E"
        "%3C/svg%3E"
    )
    html_tpl = """
    <div class="km-seed-wrap">
      <div class="km-seed-bar">
        <div class="km-seed-modes">
          <button type="button" class="km-sm-btn km-sm-pin is-active" title="Left-click directly on curve to place pins">Drop Pins</button>
          <button type="button" class="km-sm-btn km-sm-pan" title="Drag to pan when zoomed in (or hold Shift+Drag)">Pan</button>
          <span class="km-seed-hint">Ctrl+Scroll to zoom · Shift+Drag to pan · Right-click removes last pin</span>
        </div>
        <div class="km-seed-zoom">
          <button type="button" class="km-sz-out" title="Zoom out">−</button>
          <span class="km-sz-pct">100%</span>
          <button type="button" class="km-sz-in" title="Zoom in">+</button>
          <button type="button" class="km-sz-rst" title="Reset zoom & pan">Reset</button>
        </div>
      </div>
      <div class="km-seed-vp">
        <div class="km-seed-stage">
          <img class="km-seed-img" alt="Click directly on the curve to place guide pins" draggable="false" />
          <svg class="km-seed-svg" preserveAspectRatio="none"></svg>
        </div>
        <div class="km-seed-hud">Left-click to drop a pin · Right-click to remove last pin</div>
      </div>
    </div>
    """
    css_tpl = f"""
    .km-seed-wrap {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      color: #1B263B;
      width: 100%;
    }}
    .km-seed-bar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 6px 12px;
      padding: 5px 10px;
      background: #F8FAFC;
      border: 1px solid rgba(27, 38, 59, 0.14);
      border-bottom: none;
      border-radius: 7px 7px 0 0;
      font-size: 12.5px;
    }}
    .km-seed-modes {{
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }}
    .km-sm-btn, .km-seed-zoom button {{
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.22);
      border-radius: 5px;
      color: #1B263B;
      font-size: 12.5px;
      font-weight: 600;
      padding: 2px 8px;
      cursor: pointer;
      line-height: 1.35;
    }}
    .km-sm-btn.is-active {{
      background: #1D3557;
      border-color: #1D3557;
      color: #FFFFFF;
    }}
    .km-seed-hint {{
      color: #5C6B7A;
      font-size: 11.5px;
      margin-left: 4px;
    }}
    .km-seed-zoom {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }}
    .km-sz-pct {{
      min-width: 40px;
      text-align: center;
      font-size: 12px;
      font-weight: 600;
      color: #4A5568;
    }}
    .km-seed-vp {{
      position: relative;
      width: 100%;
      max-height: 70vh;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      overflow: hidden;
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.14);
      border-radius: 0 0 7px 7px;
      line-height: 0;
      user-select: none;
      cursor: url("{red_cross_svg}") 14 14, crosshair;
    }}
    .km-seed-vp.is-pan-mode {{
      cursor: grab;
    }}
    .km-seed-vp.is-dragging {{
      cursor: grabbing;
    }}
    .km-seed-stage {{
      position: relative;
      display: inline-block;
      max-width: 100%;
      transform-origin: 0 0;
      will-change: transform;
    }}
    .km-seed-img {{
      display: block;
      max-width: 100%;
      max-height: 70vh;
      width: auto;
      height: auto;
      pointer-events: none;
    }}
    .km-seed-svg {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }}
    .km-seed-hud {{
      position: absolute;
      top: 8px;
      left: 8px;
      background: rgba(27, 38, 59, 0.88);
      color: #FFFFFF;
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 12px;
      line-height: 1.3;
      padding: 4px 9px;
      border-radius: 5px;
      pointer-events: none;
    }}
    """
    js_tpl = """
    export default function(component) {
      const { data, setTriggerValue, parentElement } = component;
      if (!data) return;
      const vp = parentElement.querySelector('.km-seed-vp');
      const stage = parentElement.querySelector('.km-seed-stage');
      const img = parentElement.querySelector('.km-seed-img');
      const svg = parentElement.querySelector('.km-seed-svg');
      const hud = parentElement.querySelector('.km-seed-hud');
      const btnPin = parentElement.querySelector('.km-sm-pin');
      const btnPan = parentElement.querySelector('.km-sm-pan');
      const btnIn = parentElement.querySelector('.km-sz-in');
      const btnOut = parentElement.querySelector('.km-sz-out');
      const btnRst = parentElement.querySelector('.km-sz-rst');
      const zPct = parentElement.querySelector('.km-sz-pct');
      if (!vp || !stage || !img || !svg) return;

      const imgW = Number(data.img_w) || 1;
      const imgH = Number(data.img_h) || 1;
      const curveType = data.curve_type || 'survival';
      if (img.getAttribute('data-sig') !== data.img_sig) {
        img.src = data.img_uri;
        img.setAttribute('data-sig', data.img_sig || '');
      }
      svg.setAttribute('viewBox', `0 0 ${imgW} ${imgH}`);

      const SVG_NS = 'http://www.w3.org/2000/svg';
      const mk = (tag, attrs) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
        return el;
      };

      const arm = Math.max(9, Math.round(Math.min(imgW, imgH) / 46));
      const badgeR = Math.max(6.5, Math.round(arm * 0.6));
      const fontPx = Math.max(8.5, Math.round(badgeR * 1.25));
      let curPins = Array.isArray(data.pins) ? data.pins.map((p) => ({ x: Number(p.x), y: Number(p.y) })) : [];

      if (typeof vp._kmScale !== 'number') {
        vp._kmScale = 1.0;
        vp._kmTx = 0.0;
        vp._kmTy = 0.0;
        vp._kmPanMode = false;
      }

      const updateModeUI = () => {
        btnPin && btnPin.classList.toggle('is-active', !vp._kmPanMode);
        btnPan && btnPan.classList.toggle('is-active', !!vp._kmPanMode);
        vp.classList.toggle('is-pan-mode', !!vp._kmPanMode);
      };
      updateModeUI();

      const clampPan = () => {
        const vw = stage.offsetWidth || vp.clientWidth || 1;
        const vh = stage.offsetHeight || vp.clientHeight || 1;
        if (vp._kmScale <= 1.001) {
          vp._kmScale = 1.0;
          vp._kmTx = 0.0;
          vp._kmTy = 0.0;
        } else {
          const sw = vw * vp._kmScale;
          const sh = vh * vp._kmScale;
          vp._kmTx = Math.min(0, Math.max(vw - sw, vp._kmTx));
          vp._kmTy = Math.min(0, Math.max(vh - sh, vp._kmTy));
        }
      };
      const applyTransform = () => {
        clampPan();
        stage.style.transform = `translate(${vp._kmTx}px, ${vp._kmTy}px) scale(${vp._kmScale})`;
        if (zPct) zPct.textContent = `${Math.round(vp._kmScale * 100)}%`;
      };
      applyTransform();

      const zoomAt = (factor, clientX, clientY) => {
        const rect = stage.getBoundingClientRect();
        const px = (clientX - rect.left) / Math.max(vp._kmScale, 1e-4);
        const py = (clientY - rect.top) / Math.max(vp._kmScale, 1e-4);
        const oldS = vp._kmScale;
        const newS = Math.min(8.0, Math.max(1.0, oldS * factor));
        if (Math.abs(newS - oldS) < 1e-4) return;
        vp._kmTx += px * (oldS - newS);
        vp._kmTy += py * (oldS - newS);
        vp._kmScale = newS;
        applyTransform();
      };

      const renderPins = (pins) => {
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        if (!pins || pins.length === 0) return;

        // Draw crisp monotonic dashed step preview matching Patch Segment Directly!
        if (pins.length >= 2) {
          const sorted = [...pins].sort((a, b) => a.x - b.x);
          const mon = sorted.map((p) => ({ x: p.x, y: p.y }));
          for (let i = 1; i < mon.length; i++) {
            if (curveType === 'cuminc') {
              mon[i].y = Math.min(mon[i].y, mon[i - 1].y);
            } else {
              mon[i].y = Math.max(mon[i].y, mon[i - 1].y);
            }
          }
          const pts = [];
          for (let i = 0; i < mon.length; i++) {
            if (i > 0) pts.push(`${mon[i].x},${mon[i - 1].y}`);
            pts.push(`${mon[i].x},${mon[i].y}`);
          }
          const dStr = pts.join(' ');
          svg.appendChild(mk('polyline', {
            points: dStr, fill: 'none', stroke: '#FFFFFF',
            'stroke-width': 3.6, 'stroke-opacity': 0.85, 'vector-effect': 'non-scaling-stroke',
          }));
          svg.appendChild(mk('polyline', {
            points: dStr, fill: 'none', stroke: '#E63946',
            'stroke-width': 2.0, 'stroke-dasharray': '7,4', 'vector-effect': 'non-scaling-stroke',
          }));
        }

        pins.forEach((pt, idx) => {
          const x = pt.x, y = pt.y;
          svg.appendChild(mk('line', { x1: x - arm, x2: x + arm, y1: y, y2: y, stroke: '#FFFFFF', 'stroke-width': 4.0, 'vector-effect': 'non-scaling-stroke' }));
          svg.appendChild(mk('line', { x1: x, x2: x, y1: y - arm, y2: y + arm, stroke: '#FFFFFF', 'stroke-width': 4.0, 'vector-effect': 'non-scaling-stroke' }));
          svg.appendChild(mk('line', { x1: x - arm, x2: x + arm, y1: y, y2: y, stroke: '#E63946', 'stroke-width': 2.0, 'vector-effect': 'non-scaling-stroke' }));
          svg.appendChild(mk('line', { x1: x, x2: x, y1: y - arm, y2: y + arm, stroke: '#E63946', 'stroke-width': 2.0, 'vector-effect': 'non-scaling-stroke' }));
          svg.appendChild(mk('circle', { cx: x, cy: y, r: Math.max(4, Math.round(arm * 0.35)), fill: 'none', stroke: '#E63946', 'stroke-width': 1.6, 'vector-effect': 'non-scaling-stroke' }));

          const bx = Math.min(imgW - badgeR - 2, x + arm * 0.85);
          const by = Math.max(badgeR + 2, y - arm * 0.85);
          svg.appendChild(mk('circle', { cx: bx, cy: by, r: badgeR, fill: '#E63946', stroke: '#FFFFFF', 'stroke-width': 1.4 }));
          const txt = mk('text', {
            x: bx, y: by, fill: '#FFFFFF', 'font-size': fontPx, 'font-weight': '700',
            'font-family': 'system-ui, -apple-system, sans-serif',
            'text-anchor': 'middle', 'dominant-baseline': 'central',
          });
          txt.textContent = String(idx + 1);
          svg.appendChild(txt);
        });
      };

      renderPins(curPins);
      if (hud) {
        hud.textContent = curPins.length > 0
          ? `${curPins.length} pin(s) placed — click to add · right-click removes last`
          : 'Left-click on the missed/drifted curve to drop pin #1';
      }

      const eventToImgXY = (e) => {
        const rect = img.getBoundingClientRect();
        const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
        const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(rect.height, 1)));
        return {
          x: Math.round(fx * imgW * 10) / 10,
          y: Math.round(fy * imgH * 10) / 10,
        };
      };

      let dragging = false;
      let didDrag = false;
      let startX = 0, startY = 0, baseTx = 0, baseTy = 0;

      const onDown = (e) => {
        const wantPan = (e.button === 1) || (e.button === 0 && (vp._kmPanMode || e.shiftKey));
        if (!wantPan) return;
        e.preventDefault();
        dragging = true;
        didDrag = false;
        startX = e.clientX;
        startY = e.clientY;
        baseTx = vp._kmTx;
        baseTy = vp._kmTy;
        vp.classList.add('is-dragging');
      };

      const onMove = (e) => {
        if (dragging) {
          const dx = e.clientX - startX;
          const dy = e.clientY - startY;
          if (Math.hypot(dx, dy) > 3) didDrag = true;
          vp._kmTx = baseTx + dx;
          vp._kmTy = baseTy + dy;
          applyTransform();
          return;
        }
        const pt = eventToImgXY(e);
        if (hud) {
          hud.textContent = vp._kmPanMode
            ? `Pan mode · x = ${pt.x.toFixed(1)} px, y = ${pt.y.toFixed(1)} px`
            : `x = ${pt.x.toFixed(1)} px, y = ${pt.y.toFixed(1)} px — click to drop pin #${curPins.length + 1}`;
        }
      };

      const onUp = () => {
        if (!dragging) return;
        dragging = false;
        vp.classList.remove('is-dragging');
      };

      const onClick = (e) => {
        if (vp._kmPanMode || e.shiftKey || didDrag) {
          didDrag = false;
          return;
        }
        e.preventDefault();
        const pt = eventToImgXY(e);
        curPins = [...curPins, pt];
        renderPins(curPins);
        if (hud) hud.textContent = `Dropped pin #${curPins.length} at (${pt.x.toFixed(1)}, ${pt.y.toFixed(1)}) px`;
        setTriggerValue('clicked_xy', { x: pt.x, y: pt.y, ts: Date.now() });
      };

      const onContext = (e) => {
        e.preventDefault();
        if (curPins.length > 0) {
          curPins = curPins.slice(0, -1);
          renderPins(curPins);
          if (hud) hud.textContent = `Removed last pin (${curPins.length} remaining)`;
          setTriggerValue('remove_last', Date.now());
        }
      };

      const onWheel = (e) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.2 : 1.0 / 1.2;
        zoomAt(factor, e.clientX, e.clientY);
      };

      const setPinMode = () => { vp._kmPanMode = false; updateModeUI(); };
      const setPanMode = () => { vp._kmPanMode = true; updateModeUI(); };
      const onBtnIn = () => { const r = vp.getBoundingClientRect(); zoomAt(1.35, r.left + r.width / 2, r.top + r.height / 2); };
      const onBtnOut = () => { const r = vp.getBoundingClientRect(); zoomAt(1.0 / 1.35, r.left + r.width / 2, r.top + r.height / 2); };
      const onBtnRst = () => { vp._kmScale = 1.0; vp._kmTx = 0.0; vp._kmTy = 0.0; applyTransform(); };

      const onWinMove = (e) => { if (dragging) onMove(e); };
      vp.addEventListener('mousedown', onDown);
      vp.addEventListener('mousemove', onMove);
      window.addEventListener('mousemove', onWinMove);
      window.addEventListener('mouseup', onUp);
      vp.addEventListener('click', onClick);
      vp.addEventListener('contextmenu', onContext);
      vp.addEventListener('wheel', onWheel, { passive: false });
      btnPin && btnPin.addEventListener('click', setPinMode);
      btnPan && btnPan.addEventListener('click', setPanMode);
      btnIn && btnIn.addEventListener('click', onBtnIn);
      btnOut && btnOut.addEventListener('click', onBtnOut);
      btnRst && btnRst.addEventListener('click', onBtnRst);

      return () => {
        vp.removeEventListener('mousedown', onDown);
        vp.removeEventListener('mousemove', onMove);
        window.removeEventListener('mousemove', onWinMove);
        window.removeEventListener('mouseup', onUp);
        vp.removeEventListener('click', onClick);
        vp.removeEventListener('contextmenu', onContext);
        vp.removeEventListener('wheel', onWheel);
        btnPin && btnPin.removeEventListener('click', setPinMode);
        btnPan && btnPan.removeEventListener('click', setPanMode);
        btnIn && btnIn.removeEventListener('click', onBtnIn);
        btnOut && btnOut.removeEventListener('click', onBtnOut);
        btnRst && btnRst.removeEventListener('click', onBtnRst);
      };
    }
    """
    _SEED_PICKER_COMPONENT = st.components.v2.component(
        "kmdigitize_curve_pin_picker",
        html=html_tpl,
        css=css_tpl,
        js=js_tpl,
    )
    return _SEED_PICKER_COMPONENT


_QC_VIEWER_COMPONENT: Any = None


def build_qc_viewer_payload(state: DigitizationState, state_rev: int = 0) -> dict[str, Any]:
    """Build a compact PNG + SVG vector payload for the instant client-side zoomable QC viewer.

    The underlying figure image is encoded ONCE as a compact PNG (~100–250 KB) rather than a
    multi-megabyte raw RGB JSON matrix, and all overlays are lightweight SVG polylines/markers
    so layer toggling, zooming, and panning run natively at 60 fps (< 1 ms) in the browser.
    """
    from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier

    img_rgb = state.image.convert("RGB")
    w, h = img_rgb.size
    svg_dashes = ["7,4", "8,3,2,3", "2.5,3", "11,3,3,3", "5,2.5,2,2.5", "7,4"]

    panel_box: Optional[dict[str, float]] = None
    if state.layout is not None:
        p = state.layout.plot_panel
        panel_box = {
            "x1": round(float(p.x1), 1),
            "y1": round(float(p.y1), 1),
            "x2": round(float(p.x2), 1),
            "y2": round(float(p.y2), 1),
        }

    color_by_arm_id: dict[int, str] = {}
    dash_by_arm_id: dict[int, str] = {}
    digitized: list[dict[str, Any]] = []
    for idx, arm in enumerate(state.extracted_arms):
        col = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]
        dash = svg_dashes[idx % len(svg_dashes)]
        color_by_arm_id[arm.arm_id] = col
        dash_by_arm_id[arm.arm_id] = dash
        disp_lbl = get_arm_display_label(state, arm.arm_id)
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in arm.steps_px]
        cens = [[round(float(x), 1), round(float(y), 1)] for x, y in arm.censor_px]
        digitized.append(
            {
                "label": disp_lbl,
                "color": col,
                "points": pts,
                "censor": cens,
            }
        )

    reconstructed: list[dict[str, Any]] = []
    if state.calibration is not None and state.arm_results_constrained:
        y_scale = state.calibration.y_scale
        for idx, res in enumerate(state.arm_results_constrained):
            km = fit_kaplan_meier(res.ipd["time"].to_numpy(), res.ipd["status"].to_numpy(), start_time=state.start_time)
            kt = km["times"]
            ks = km["survival"]
            eff_ct = _effective_curve_type(state)
            if eff_ct == "cumhaz":
                ky = -np.log(np.clip(ks, 1e-12, 1.0))
            elif eff_ct == "cuminc":
                ky = 1.0 - ks
            else:
                ky = ks
            ky = ky * y_scale_divisor(y_scale)
            px_x, px_y = state.calibration.data_to_px(kt, ky)
            pts_r = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(px_x.tolist(), px_y.tolist())]
            reconstructed.append(
                {
                    "label": get_arm_display_label(state, res.arm_id),
                    "mae": round(float(res.km_mae), 4),
                    "color": color_by_arm_id.get(res.arm_id, OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]),
                    "dash": dash_by_arm_id.get(res.arm_id, svg_dashes[idx % len(svg_dashes)]),
                    "points": pts_r,
                }
            )

    calib_meta: Optional[dict[str, Any]] = None
    if state.calibration is not None:
        calib_meta = {
            "x_slope": float(state.calibration.x_slope),
            "x_intercept": float(state.calibration.x_intercept),
            "y_slope": float(state.calibration.y_slope),
            "y_intercept": float(state.calibration.y_intercept),
            "y_scale": str(state.calibration.y_scale),
            "curve_type": str(state.curve_type),
        }

    return {
        "sig": f"qc_rev_{state_rev}_{w}x{h}_{len(digitized)}_{len(reconstructed)}",
        "img_sig": f"qc_img_{state_rev}_{w}x{h}",
        "img_uri": pil_to_png_data_uri(img_rgb),
        "img_w": int(w),
        "img_h": int(h),
        "panel_box": panel_box,
        "calib": calib_meta,
        "digitized": digitized,
        "reconstructed": reconstructed,
    }


def _get_qc_viewer_component() -> Any:
    """Register (once per active Streamlit runtime) an instant 100% client-side PNG+SVG zoom/pan QC viewer."""
    global _QC_VIEWER_COMPONENT
    import streamlit as st

    mgr = st.components.v2.get_bidi_component_manager()
    if _QC_VIEWER_COMPONENT is not None and mgr.get("kmdigitize_qc_viewer") is not None:
        return _QC_VIEWER_COMPONENT

    html_tpl = """
    <div class="km-qc-wrap">
      <div class="km-qc-bar">
        <div class="km-qc-toggles">
          <label class="km-qc-chk"><input type="checkbox" class="km-t-dig" checked /> Digitized curves</label>
          <label class="km-qc-chk"><input type="checkbox" class="km-t-ipd" checked /> Reconstructed IPD</label>
          <label class="km-qc-chk km-lbl-cens"><input type="checkbox" class="km-t-cens" checked /> Censoring marks (+)</label>
          <label class="km-qc-chk"><input type="checkbox" class="km-t-box" checked /> Panel box</label>
          <label class="km-qc-chk"><input type="checkbox" class="km-t-leg" checked /> Legend</label>
          <button type="button" class="km-leg-flip" title="Move legend between top-right and bottom-left">↗/↙</button>
        </div>
        <div class="km-qc-zoom">
          <label class="km-qc-chk km-wheel-chk" title="Enable mouse-wheel zoom without holding Ctrl"><input type="checkbox" class="km-t-wheel" /> Wheel zoom</label>
          <button type="button" class="km-z-out" title="Zoom out">−</button>
          <span class="km-z-pct">100%</span>
          <button type="button" class="km-z-in" title="Zoom in">+</button>
          <button type="button" class="km-z-rst" title="Reset zoom and pan">Reset</button>
        </div>
      </div>
      <div class="km-qc-vp">
        <div class="km-qc-stage">
          <img class="km-qc-img" alt="KMDigitize QC Overlay" draggable="false" />
          <svg class="km-qc-svg" preserveAspectRatio="none"></svg>
        </div>
        <div class="km-qc-legend"></div>
        <div class="km-qc-readout" style="display:none;"></div>
      </div>
    </div>
    """
    css_tpl = """
    .km-qc-wrap {
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      color: #1B263B;
      width: 100%;
    }
    .km-qc-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px 14px;
      padding: 6px 10px;
      background: #F8FAFC;
      border: 1px solid rgba(27, 38, 59, 0.14);
      border-bottom: none;
      border-radius: 7px 7px 0 0;
      font-size: 13px;
    }
    .km-qc-toggles {
      display: flex;
      flex-wrap: wrap;
      gap: 11px;
      align-items: center;
    }
    .km-qc-chk {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      cursor: pointer;
      user-select: none;
      font-weight: 500;
    }
    .km-qc-chk input {
      accent-color: #1D3557;
      cursor: pointer;
      width: 14px;
      height: 14px;
      margin: 0;
    }
    .km-qc-chk.is-disabled {
      opacity: 0.45;
      pointer-events: none;
    }
    .km-wheel-chk {
      font-size: 12px;
      color: #4A5568;
      margin-right: 4px;
    }
    .km-qc-zoom {
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .km-qc-zoom button, .km-leg-flip {
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.22);
      border-radius: 5px;
      color: #1B263B;
      font-size: 12.5px;
      font-weight: 600;
      padding: 2px 8px;
      cursor: pointer;
      line-height: 1.35;
    }
    .km-qc-zoom button:hover, .km-leg-flip:hover {
      background: #EDF2F7;
    }
    .km-z-pct {
      min-width: 42px;
      text-align: center;
      font-size: 12px;
      font-weight: 600;
      color: #4A5568;
    }
    .km-qc-vp {
      position: relative;
      width: 100%;
      max-height: 70vh;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      overflow: hidden;
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.14);
      border-radius: 0 0 7px 7px;
      line-height: 0;
      user-select: none;
      cursor: default;
    }
    .km-qc-vp.is-zoomed {
      cursor: grab;
    }
    .km-qc-vp.is-dragging {
      cursor: grabbing;
    }
    .km-qc-stage {
      position: relative;
      display: inline-block;
      max-width: 100%;
      transform-origin: 0 0;
      will-change: transform;
    }
    .km-qc-img {
      display: block;
      max-width: 100%;
      max-height: 70vh;
      width: auto;
      height: auto;
      pointer-events: none;
    }
    .km-qc-svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .km-qc-legend {
      position: absolute;
      top: 10px;
      right: 10px;
      background: rgba(255, 255, 255, 0.92);
      border: 1px solid rgba(27, 38, 59, 0.18);
      border-radius: 6px;
      padding: 6px 9px;
      font-size: 11.5px;
      line-height: 1.4;
      box-shadow: 0 1px 4px rgba(0, 0, 0, 0.08);
      pointer-events: none;
      max-width: 48%;
    }
    .km-qc-legend.is-bl {
      top: auto;
      right: auto;
      bottom: 10px;
      left: 10px;
    }
    .km-qc-readout {
      position: absolute;
      bottom: 8px;
      right: 10px;
      background: rgba(27, 38, 59, 0.88);
      color: #FFFFFF;
      font-size: 12px;
      font-weight: 500;
      line-height: 1.3;
      padding: 4px 9px;
      border-radius: 5px;
      pointer-events: none;
      font-variant-numeric: tabular-nums;
    }
    .km-leg-row {
      display: flex;
      align-items: center;
      gap: 7px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .km-leg-swatch {
      flex: 0 0 24px;
      height: 10px;
    }
    """
    js_tpl = """
    export default function(component) {
      const { data, parentElement } = component;
      if (!data) return;

      const vp = parentElement.querySelector('.km-qc-vp');
      const stage = parentElement.querySelector('.km-qc-stage');
      const img = parentElement.querySelector('.km-qc-img');
      const svg = parentElement.querySelector('.km-qc-svg');
      const leg = parentElement.querySelector('.km-qc-legend');
      const readout = parentElement.querySelector('.km-qc-readout');
      const tDig = parentElement.querySelector('.km-t-dig');
      const tIpd = parentElement.querySelector('.km-t-ipd');
      const tCens = parentElement.querySelector('.km-t-cens');
      const lblCens = parentElement.querySelector('.km-lbl-cens');
      const tBox = parentElement.querySelector('.km-t-box');
      const tLeg = parentElement.querySelector('.km-t-leg');
      const tWheel = parentElement.querySelector('.km-t-wheel');
      const btnFlip = parentElement.querySelector('.km-leg-flip');
      const btnIn = parentElement.querySelector('.km-z-in');
      const btnOut = parentElement.querySelector('.km-z-out');
      const btnRst = parentElement.querySelector('.km-z-rst');
      const zPct = parentElement.querySelector('.km-z-pct');
      if (!vp || !stage || !img || !svg) return;

      const SVG_NS = 'http://www.w3.org/2000/svg';
      const mk = (tag, attrs) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
        return el;
      };

      const stepPointsStr = (pts) => {
        if (!pts || pts.length < 2) return '';
        const out = [];
        for (let i = 0; i < pts.length; i++) {
          if (i > 0) out.push(`${pts[i][0]},${pts[i - 1][1]}`);
          out.push(`${pts[i][0]},${pts[i][1]}`);
        }
        return out.join(' ');
      };

      const imgW = Number(data.img_w) || 1;
      const imgH = Number(data.img_h) || 1;
      if (img.getAttribute('data-img-sig') !== data.img_sig) {
        img.src = data.img_uri;
        img.setAttribute('data-img-sig', data.img_sig || '');
      }
      svg.setAttribute('viewBox', `0 0 ${imgW} ${imgH}`);

      let gBox = svg.querySelector('.km-layer-box');
      let gDig = svg.querySelector('.km-layer-dig');
      let gCens = svg.querySelector('.km-layer-cens');
      let gIpd = svg.querySelector('.km-layer-ipd');

      if (stage.getAttribute('data-sig') !== data.sig) {
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        gBox = mk('g', { class: 'km-layer-box' });
        gDig = mk('g', { class: 'km-layer-dig' });
        gCens = mk('g', { class: 'km-layer-cens' });
        gIpd = mk('g', { class: 'km-layer-ipd' });

        if (data.panel_box) {
          const b = data.panel_box;
          gBox.appendChild(mk('rect', {
            x: b.x1, y: b.y1,
            width: Math.max(0, b.x2 - b.x1), height: Math.max(0, b.y2 - b.y1),
            fill: 'none', stroke: '#00B4D8', 'stroke-width': 1.5,
            'stroke-dasharray': '4,4', 'vector-effect': 'non-scaling-stroke',
          }));
        }

        const cArm = Math.max(3.0, Math.min(imgW, imgH) / 145.0);
        const digList = Array.isArray(data.digitized) ? data.digitized : [];
        for (const arm of digList) {
          const pStr = stepPointsStr(arm.points);
          if (pStr) {
            gDig.appendChild(mk('polyline', {
              points: pStr, fill: 'none', stroke: arm.color,
              'stroke-width': 2.8, 'stroke-opacity': 0.72,
              'stroke-linejoin': 'miter', 'vector-effect': 'non-scaling-stroke',
            }));
          }
          if (Array.isArray(arm.censor)) {
            for (const pt of arm.censor) {
              const cx = pt[0], cy = pt[1];
              gCens.appendChild(mk('line', {
                x1: cx - cArm, x2: cx + cArm, y1: cy, y2: cy,
                stroke: arm.color, 'stroke-width': 1.35, 'vector-effect': 'non-scaling-stroke',
              }));
              gCens.appendChild(mk('line', {
                x1: cx, x2: cx, y1: cy - cArm, y2: cy + cArm,
                stroke: arm.color, 'stroke-width': 1.35, 'vector-effect': 'non-scaling-stroke',
              }));
            }
          }
        }

        const recList = Array.isArray(data.reconstructed) ? data.reconstructed : [];
        for (const rec of recList) {
          const rStr = stepPointsStr(rec.points);
          if (rStr) {
            gIpd.appendChild(mk('polyline', {
              points: rStr, fill: 'none', stroke: '#FFFFFF',
              'stroke-width': 3.4, 'stroke-opacity': 0.62,
              'vector-effect': 'non-scaling-stroke',
            }));
            gIpd.appendChild(mk('polyline', {
              points: rStr, fill: 'none', stroke: rec.color,
              'stroke-width': 1.9, 'stroke-dasharray': rec.dash || '7,4',
              'vector-effect': 'non-scaling-stroke',
            }));
          }
        }

        svg.appendChild(gBox);
        svg.appendChild(gDig);
        svg.appendChild(gCens);
        svg.appendChild(gIpd);
        stage.setAttribute('data-sig', data.sig || '');
      }

      const buildLegend = () => {
        if (!leg) return;
        const showDig = tDig.checked;
        const showIpd = tIpd.checked;
        const showLeg = tLeg.checked;
        const digList = showDig && Array.isArray(data.digitized) ? data.digitized : [];
        const recList = showIpd && Array.isArray(data.reconstructed) ? data.reconstructed : [];
        if (!showLeg || (digList.length === 0 && recList.length === 0)) {
          leg.style.display = 'none';
          return;
        }
        leg.style.display = '';
        leg.innerHTML = '';
        const addRow = (label, color, dash, opacity, sw) => {
          const row = document.createElement('div');
          row.className = 'km-leg-row';
          const swSvg = mk('svg', { class: 'km-leg-swatch', viewBox: '0 0 24 10' });
          if (dash) {
            swSvg.appendChild(mk('line', { x1: 0, x2: 24, y1: 5, y2: 5, stroke: '#FFFFFF', 'stroke-width': 3.5 }));
          }
          const lAttrs = { x1: 0, x2: 24, y1: 5, y2: 5, stroke: color, 'stroke-width': sw, 'stroke-opacity': opacity };
          if (dash) lAttrs['stroke-dasharray'] = dash;
          swSvg.appendChild(mk('line', lAttrs));
          const span = document.createElement('span');
          span.textContent = label;
          row.appendChild(swSvg);
          row.appendChild(span);
          leg.appendChild(row);
        };
        for (const a of digList) addRow(`Digitized: ${a.label}`, a.color, null, 0.78, 2.8);
        for (const r of recList) {
          const maeTxt = (typeof r.mae === 'number' && Number.isFinite(r.mae)) ? ` (MAE=${r.mae.toFixed(4)})` : '';
          addRow(`IPD: ${r.label}${maeTxt}`, r.color, r.dash || '7,4', 1.0, 2.0);
        }
      };

      const applyLayerVisibility = () => {
        if (gDig) gDig.style.display = tDig.checked ? '' : 'none';
        if (gIpd) gIpd.style.display = tIpd.checked ? '' : 'none';
        if (gCens) gCens.style.display = (tDig.checked && tCens.checked) ? '' : 'none';
        if (gBox) gBox.style.display = tBox.checked ? '' : 'none';
        if (lblCens) lblCens.classList.toggle('is-disabled', !tDig.checked);
        buildLegend();
      };
      applyLayerVisibility();

      if (typeof vp._kmScale !== 'number') {
        vp._kmScale = 1.0;
        vp._kmTx = 0.0;
        vp._kmTy = 0.0;
      }

      const clampPan = () => {
        const vw = stage.offsetWidth || vp.clientWidth || 1;
        const vh = stage.offsetHeight || vp.clientHeight || 1;
        const sw = vw * vp._kmScale;
        const sh = vh * vp._kmScale;
        if (vp._kmScale <= 1.001) {
          vp._kmScale = 1.0;
          vp._kmTx = 0.0;
          vp._kmTy = 0.0;
        } else {
          vp._kmTx = Math.min(0, Math.max(vw - sw, vp._kmTx));
          vp._kmTy = Math.min(0, Math.max(vh - sh, vp._kmTy));
        }
      };

      const applyTransform = () => {
        clampPan();
        stage.style.transform = `translate(${vp._kmTx}px, ${vp._kmTy}px) scale(${vp._kmScale})`;
        if (zPct) zPct.textContent = `${Math.round(vp._kmScale * 100)}%`;
        vp.classList.toggle('is-zoomed', vp._kmScale > 1.001);
      };
      applyTransform();

      const zoomAt = (factor, clientX, clientY) => {
        const rect = stage.getBoundingClientRect();
        const px = (clientX - rect.left) / Math.max(vp._kmScale, 1e-4);
        const py = (clientY - rect.top) / Math.max(vp._kmScale, 1e-4);
        const oldS = vp._kmScale;
        const newS = Math.min(8.0, Math.max(1.0, oldS * factor));
        if (Math.abs(newS - oldS) < 1e-4) return;
        vp._kmTx += px * (oldS - newS);
        vp._kmTy += py * (oldS - newS);
        vp._kmScale = newS;
        applyTransform();
      };

      const onWheel = (e) => {
        // Never hijack normal vertical page scrolling unless Ctrl/Cmd is held or Wheel zoom is checked!
        const wheelEnabled = e.ctrlKey || e.metaKey || (tWheel && tWheel.checked);
        if (!wheelEnabled) return;
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.18 : 1.0 / 1.18;
        zoomAt(factor, e.clientX, e.clientY);
      };

      const onHover = (e) => {
        if (!readout) return;
        const rect = img.getBoundingClientRect();
        if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) {
          readout.style.display = 'none';
          return;
        }
        const ix = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * imgW;
        const iy = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * imgH;
        const c = data.calib;
        if (c) {
          const tVal = c.x_slope * ix + c.x_intercept;
          const yVal = c.y_slope * iy + c.y_intercept;
          const ySym = c.curve_type === 'cuminc' ? 'F' : 'S';
          const yFmt = c.y_scale === 'percent' ? `${yVal.toFixed(1)}%` : `${(yVal * 100).toFixed(1)}%`;
          readout.textContent = `t = ${tVal.toFixed(2)} · ${ySym} = ${yFmt}  (${ix.toFixed(0)}, ${iy.toFixed(0)} px)`;
        } else {
          readout.textContent = `x = ${ix.toFixed(1)} px, y = ${iy.toFixed(1)} px`;
        }
        readout.style.display = '';
      };
      const onLeave = () => { if (readout) readout.style.display = 'none'; };

      let dragging = false;
      let startX = 0, startY = 0, baseTx = 0, baseTy = 0;
      const onDown = (e) => {
        if (e.button !== 0 || vp._kmScale <= 1.001) return;
        dragging = true;
        startX = e.clientX;
        startY = e.clientY;
        baseTx = vp._kmTx;
        baseTy = vp._kmTy;
        vp.classList.add('is-dragging');
      };
      const onMove = (e) => {
        if (!dragging) return;
        vp._kmTx = baseTx + (e.clientX - startX);
        vp._kmTy = baseTy + (e.clientY - startY);
        applyTransform();
      };
      const onUp = () => {
        if (!dragging) return;
        dragging = false;
        vp.classList.remove('is-dragging');
      };
      const onDblClick = () => {
        vp._kmScale = 1.0;
        vp._kmTx = 0.0;
        vp._kmTy = 0.0;
        applyTransform();
      };
      const onFlip = () => { if (leg) leg.classList.toggle('is-bl'); };
      const onBtnIn = () => {
        const r = vp.getBoundingClientRect();
        zoomAt(1.35, r.left + r.width / 2, r.top + r.height / 2);
      };
      const onBtnOut = () => {
        const r = vp.getBoundingClientRect();
        zoomAt(1.0 / 1.35, r.left + r.width / 2, r.top + r.height / 2);
      };

      const toggles = [tDig, tIpd, tCens, tBox, tLeg];
      toggles.forEach((el) => el && el.addEventListener('change', applyLayerVisibility));
      vp.addEventListener('wheel', onWheel, { passive: false });
      vp.addEventListener('mousemove', onHover);
      vp.addEventListener('mouseleave', onLeave);
      vp.addEventListener('mousedown', onDown);
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
      vp.addEventListener('dblclick', onDblClick);
      btnFlip && btnFlip.addEventListener('click', onFlip);
      btnIn && btnIn.addEventListener('click', onBtnIn);
      btnOut && btnOut.addEventListener('click', onBtnOut);
      btnRst && btnRst.addEventListener('click', onDblClick);

      return () => {
        toggles.forEach((el) => el && el.removeEventListener('change', applyLayerVisibility));
        vp.removeEventListener('wheel', onWheel);
        vp.removeEventListener('mousemove', onHover);
        vp.removeEventListener('mouseleave', onLeave);
        vp.removeEventListener('mousedown', onDown);
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
        vp.removeEventListener('dblclick', onDblClick);
        btnFlip && btnFlip.removeEventListener('click', onFlip);
        btnIn && btnIn.removeEventListener('click', onBtnIn);
        btnOut && btnOut.removeEventListener('click', onBtnOut);
        btnRst && btnRst.removeEventListener('click', onDblClick);
      };
    }
    """
    _QC_VIEWER_COMPONENT = st.components.v2.component(
        "kmdigitize_qc_viewer",
        html=html_tpl,
        css=css_tpl,
        js=js_tpl,
    )
    return _QC_VIEWER_COMPONENT


_CAL_VIEWER_COMPONENT: Any = None
_CROP_PICKER_COMPONENT: Any = None


def build_calibration_viewer_payload(
    state: DigitizationState,
    state_rev: int = 0,
    cached_img_uri: Optional[str] = None,
) -> dict[str, Any]:
    """Build a compact (~250 KB) PNG+SVG payload for Tab 3 Axis Calibration (replaces 21 MB Plotly go.Image)."""
    img_rgb = state.image.convert("RGB")
    w, h = img_rgb.size
    cal = state.calibration

    panel_box: Optional[dict[str, float]] = None
    if state.layout is not None:
        p = state.layout.plot_panel
        panel_box = {
            "x1": round(float(p.x1), 1),
            "y1": round(float(p.y1), 1),
            "x2": round(float(p.x2), 1),
            "y2": round(float(p.y2), 1),
        }

    spine_y = (
        float(state.spine.x_spine_y)
        if state.spine is not None
        else (float(state.layout.plot_panel.y2) if state.layout is not None else 0.72 * h)
    )
    spine_x = (
        float(state.spine.y_spine_x)
        if state.spine is not None
        else (float(state.layout.plot_panel.x1) if state.layout is not None else 0.14 * w)
    )

    x_mask = list(cal.x_inlier_mask) if (cal is not None and len(cal.x_inlier_mask) == len(state.x_ticks_obs)) else [True] * len(state.x_ticks_obs)
    y_mask = list(cal.y_inlier_mask) if (cal is not None and len(cal.y_inlier_mask) == len(state.y_ticks_obs)) else [True] * len(state.y_ticks_obs)

    x_ticks = [
        {
            "px": round(float(t.px), 1),
            "val": float(t.parsed_value),
            "label": f"{t.parsed_value:g} ({t.px:.0f}px)",
            "inlier": bool(inlier),
        }
        for t, inlier in zip(state.x_ticks_obs, x_mask)
        if t.parsed_value is not None
    ]
    y_ticks = [
        {
            "px": round(float(t.px), 1),
            "val": float(t.parsed_value),
            "label": f"{t.parsed_value:g} ({t.px:.0f}px)",
            "inlier": bool(inlier),
        }
        for t, inlier in zip(state.y_ticks_obs, y_mask)
        if t.parsed_value is not None
    ]

    return {
        "sig": f"cal_rev_{state_rev}_{w}x{h}_{len(x_ticks)}_{len(y_ticks)}",
        "img_sig": f"cal_img_{state_rev}_{w}x{h}",
        "img_uri": cached_img_uri or pil_to_png_data_uri(img_rgb),
        "img_w": int(w),
        "img_h": int(h),
        "panel_box": panel_box,
        "spine_x": round(spine_x, 1),
        "spine_y": round(spine_y, 1),
        "x_ticks": x_ticks,
        "y_ticks": y_ticks,
    }


def _get_calibration_viewer_component() -> Any:
    """Register a lightweight PNG+SVG pan/zoom & click-to-add-tick Axis Calibration viewer."""
    global _CAL_VIEWER_COMPONENT
    import streamlit as st

    mgr = st.components.v2.get_bidi_component_manager()
    if _CAL_VIEWER_COMPONENT is not None and mgr.get("kmdigitize_cal_viewer") is not None:
        return _CAL_VIEWER_COMPONENT

    html_tpl = """
    <div class="km-cal-wrap">
      <div class="km-cal-bar">
        <div class="km-cal-modes">
          <button type="button" class="km-cm-btn km-cm-pan is-active">Pan / Inspect</button>
          <button type="button" class="km-cm-btn km-cm-addx">+ Click to Add X-Tick</button>
          <button type="button" class="km-cm-btn km-cm-addy">+ Click to Add Y-Tick</button>
        </div>
        <div class="km-cal-zoom">
          <button type="button" class="km-cz-out">−</button>
          <span class="km-cz-pct">100%</span>
          <button type="button" class="km-cz-in">+</button>
          <button type="button" class="km-cz-rst">Reset</button>
        </div>
      </div>
      <div class="km-cal-vp">
        <div class="km-cal-stage">
          <img class="km-cal-img" alt="Axis Calibration Overlay" draggable="false" />
          <svg class="km-cal-svg" preserveAspectRatio="none"></svg>
        </div>
        <div class="km-cal-hud">Hover to inspect pixel coords · Ctrl+Scroll or +/− to zoom</div>
      </div>
    </div>
    """
    css_tpl = """
    .km-cal-wrap {
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      color: #1B263B;
      width: 100%;
    }
    .km-cal-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 6px 12px;
      padding: 6px 10px;
      background: #F8FAFC;
      border: 1px solid rgba(27, 38, 59, 0.14);
      border-bottom: none;
      border-radius: 7px 7px 0 0;
      font-size: 12.5px;
    }
    .km-cal-modes, .km-cal-zoom {
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 5px;
    }
    .km-cm-btn, .km-cal-zoom button {
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.22);
      border-radius: 5px;
      color: #1B263B;
      font-size: 12.5px;
      font-weight: 600;
      padding: 2px 9px;
      cursor: pointer;
      line-height: 1.35;
    }
    .km-cm-btn.is-active {
      background: #1D3557;
      border-color: #1D3557;
      color: #FFFFFF;
    }
    .km-cm-addx.is-active { background: #C2410C; border-color: #C2410C; }
    .km-cm-addy.is-active { background: #15803D; border-color: #15803D; }
    .km-cz-pct {
      min-width: 40px;
      text-align: center;
      font-size: 12px;
      font-weight: 600;
      color: #4A5568;
    }
    .km-cal-vp {
      position: relative;
      width: 100%;
      max-height: 68vh;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      overflow: hidden;
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.14);
      border-radius: 0 0 7px 7px;
      line-height: 0;
      user-select: none;
      cursor: default;
    }
    .km-cal-vp.is-zoomed { cursor: grab; }
    .km-cal-vp.is-dragging { cursor: grabbing; }
    .km-cal-vp.is-picking { cursor: crosshair; }
    .km-cal-stage {
      position: relative;
      display: inline-block;
      max-width: 100%;
      transform-origin: 0 0;
      will-change: transform;
    }
    .km-cal-img {
      display: block;
      max-width: 100%;
      max-height: 68vh;
      width: auto;
      height: auto;
      pointer-events: none;
    }
    .km-cal-svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .km-cal-hud {
      position: absolute;
      bottom: 8px;
      right: 10px;
      background: rgba(27, 38, 59, 0.88);
      color: #FFFFFF;
      font-size: 12px;
      line-height: 1.3;
      padding: 4px 9px;
      border-radius: 5px;
      pointer-events: none;
      font-variant-numeric: tabular-nums;
    }
    """
    js_tpl = """
    export default function(component) {
      const { data, setTriggerValue, parentElement } = component;
      if (!data) return;

      const vp = parentElement.querySelector('.km-cal-vp');
      const stage = parentElement.querySelector('.km-cal-stage');
      const img = parentElement.querySelector('.km-cal-img');
      const svg = parentElement.querySelector('.km-cal-svg');
      const hud = parentElement.querySelector('.km-cal-hud');
      const btnPan = parentElement.querySelector('.km-cm-pan');
      const btnAddX = parentElement.querySelector('.km-cm-addx');
      const btnAddY = parentElement.querySelector('.km-cm-addy');
      const btnIn = parentElement.querySelector('.km-cz-in');
      const btnOut = parentElement.querySelector('.km-cz-out');
      const btnRst = parentElement.querySelector('.km-cz-rst');
      const zPct = parentElement.querySelector('.km-cz-pct');
      if (!vp || !stage || !img || !svg) return;

      const SVG_NS = 'http://www.w3.org/2000/svg';
      const mk = (tag, attrs) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
        return el;
      };

      const imgW = Number(data.img_w) || 1;
      const imgH = Number(data.img_h) || 1;
      if (img.getAttribute('data-img-sig') !== data.img_sig) {
        img.src = data.img_uri;
        img.setAttribute('data-img-sig', data.img_sig || '');
      }
      svg.setAttribute('viewBox', `0 0 ${imgW} ${imgH}`);

      if (stage.getAttribute('data-sig') !== data.sig) {
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        const fontPx = Math.max(10, Math.round(Math.min(imgW, imgH) / 56));
        const dotR = Math.max(3.5, Math.min(imgW, imgH) / 140);
        const padX = Math.max(4, fontPx * 0.35);
        const padY = Math.max(2, fontPx * 0.22);

        if (data.panel_box) {
          const b = data.panel_box;
          svg.appendChild(mk('rect', {
            x: b.x1, y: b.y1, width: Math.max(0, b.x2 - b.x1), height: Math.max(0, b.y2 - b.y1),
            fill: 'none', stroke: '#00B4D8', 'stroke-width': 1.4, 'stroke-dasharray': '4,4',
            'vector-effect': 'non-scaling-stroke',
          }));
        }

        const sy = Number(data.spine_y) || (0.72 * imgH);
        const sx = Number(data.spine_x) || (0.14 * imgW);
        const yTop = data.panel_box ? data.panel_box.y1 : Math.max(0, sy - 0.55 * imgH);
        const xRight = data.panel_box ? data.panel_box.x2 : Math.min(imgW, sx + 0.78 * imgW);

        const drawBadge = (cx, cy, text, strokeCol, fillCol, anchor) => {
          const approxW = text.length * fontPx * 0.58 + padX * 2;
          const approxH = fontPx + padY * 2;
          let rx = cx - approxW / 2;
          if (anchor === 'end') rx = cx - approxW;
          else if (anchor === 'start') rx = cx;
          rx = Math.max(2, Math.min(imgW - approxW - 2, rx));
          const ry = Math.max(2, Math.min(imgH - approxH - 2, cy - approxH / 2));
          svg.appendChild(mk('rect', {
            x: rx, y: ry, width: approxW, height: approxH, rx: 3,
            fill: fillCol, stroke: strokeCol, 'stroke-width': 1.1, 'vector-effect': 'non-scaling-stroke',
          }));
          const t = mk('text', {
            x: rx + approxW / 2, y: ry + approxH / 2, fill: strokeCol,
            'font-size': fontPx, 'font-weight': '700', 'font-family': 'system-ui, sans-serif',
            'text-anchor': 'middle', 'dominant-baseline': 'central',
          });
          t.textContent = text;
          svg.appendChild(t);
        };

        const xList = Array.isArray(data.x_ticks) ? data.x_ticks : [];
        xList.forEach((tk, idx) => {
          const col = tk.inlier ? '#EA580C' : '#94A3B8';
          const bg = tk.inlier ? 'rgba(255,247,237,0.92)' : 'rgba(241,245,249,0.85)';
          svg.appendChild(mk('line', {
            x1: tk.px, x2: tk.px, y1: yTop, y2: sy,
            stroke: col, 'stroke-width': 1.1, 'stroke-dasharray': '4,4', 'stroke-opacity': tk.inlier ? 0.65 : 0.45,
            'vector-effect': 'non-scaling-stroke',
          }));
          svg.appendChild(mk('circle', {
            cx: tk.px, cy: sy, r: dotR, fill: col, stroke: '#FFFFFF', 'stroke-width': 1.2,
            'vector-effect': 'non-scaling-stroke',
          }));
          const dy = (idx % 2 === 0 ? 1 : 2.15) * (fontPx + 6);
          drawBadge(tk.px, sy + dy, tk.label, col, bg, 'middle');
        });

        const yList = Array.isArray(data.y_ticks) ? data.y_ticks : [];
        yList.forEach((tk) => {
          const col = tk.inlier ? '#15803D' : '#94A3B8';
          const bg = tk.inlier ? 'rgba(240,253,244,0.92)' : 'rgba(241,245,249,0.85)';
          svg.appendChild(mk('line', {
            x1: sx, x2: xRight, y1: tk.px, y2: tk.px,
            stroke: col, 'stroke-width': 1.1, 'stroke-dasharray': '4,4', 'stroke-opacity': tk.inlier ? 0.65 : 0.45,
            'vector-effect': 'non-scaling-stroke',
          }));
          svg.appendChild(mk('circle', {
            cx: sx, cy: tk.px, r: dotR, fill: col, stroke: '#FFFFFF', 'stroke-width': 1.2,
            'vector-effect': 'non-scaling-stroke',
          }));
          drawBadge(sx - 8, tk.px, tk.label, col, bg, 'end');
        });

        stage.setAttribute('data-sig', data.sig || '');
      }

      if (typeof vp._kmScale !== 'number') {
        vp._kmScale = 1.0;
        vp._kmTx = 0.0;
        vp._kmTy = 0.0;
        vp._kmMode = 'pan';
      }

      const updateModeUI = () => {
        btnPan && btnPan.classList.toggle('is-active', vp._kmMode === 'pan');
        btnAddX && btnAddX.classList.toggle('is-active', vp._kmMode === 'x');
        btnAddY && btnAddY.classList.toggle('is-active', vp._kmMode === 'y');
        vp.classList.toggle('is-picking', vp._kmMode !== 'pan');
      };
      updateModeUI();

      const clampPan = () => {
        const vw = stage.offsetWidth || vp.clientWidth || 1;
        const vh = stage.offsetHeight || vp.clientHeight || 1;
        if (vp._kmScale <= 1.001) {
          vp._kmScale = 1.0;
          vp._kmTx = 0.0;
          vp._kmTy = 0.0;
        } else {
          vp._kmTx = Math.min(0, Math.max(vw - vw * vp._kmScale, vp._kmTx));
          vp._kmTy = Math.min(0, Math.max(vh - vh * vp._kmScale, vp._kmTy));
        }
      };
      const applyTransform = () => {
        clampPan();
        stage.style.transform = `translate(${vp._kmTx}px, ${vp._kmTy}px) scale(${vp._kmScale})`;
        if (zPct) zPct.textContent = `${Math.round(vp._kmScale * 100)}%`;
        vp.classList.toggle('is-zoomed', vp._kmScale > 1.001 && vp._kmMode === 'pan');
      };
      applyTransform();

      const zoomAt = (factor, clientX, clientY) => {
        const rect = stage.getBoundingClientRect();
        const px = (clientX - rect.left) / Math.max(vp._kmScale, 1e-4);
        const py = (clientY - rect.top) / Math.max(vp._kmScale, 1e-4);
        const oldS = vp._kmScale;
        const newS = Math.min(8.0, Math.max(1.0, oldS * factor));
        if (Math.abs(newS - oldS) < 1e-4) return;
        vp._kmTx += px * (oldS - newS);
        vp._kmTy += py * (oldS - newS);
        vp._kmScale = newS;
        applyTransform();
      };

      const evToImg = (e) => {
        const rect = img.getBoundingClientRect();
        const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
        const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(rect.height, 1)));
        return { x: Math.round(fx * imgW * 10) / 10, y: Math.round(fy * imgH * 10) / 10 };
      };

      let dragging = false, didDrag = false;
      let startX = 0, startY = 0, baseTx = 0, baseTy = 0;

      const onDown = (e) => {
        const wantPan = (e.button === 1) || (e.button === 0 && (vp._kmMode === 'pan' || e.shiftKey));
        if (!wantPan || vp._kmScale <= 1.001) return;
        dragging = true; didDrag = false;
        startX = e.clientX; startY = e.clientY;
        baseTx = vp._kmTx; baseTy = vp._kmTy;
        vp.classList.add('is-dragging');
      };
      const onMove = (e) => {
        if (dragging) {
          const dx = e.clientX - startX, dy = e.clientY - startY;
          if (Math.hypot(dx, dy) > 3) didDrag = true;
          vp._kmTx = baseTx + dx; vp._kmTy = baseTy + dy;
          applyTransform();
          return;
        }
        const pt = evToImg(e);
        if (hud) {
          if (vp._kmMode === 'x') hud.textContent = `Click X-tick mark · x = ${pt.x.toFixed(1)} px (y = ${pt.y.toFixed(1)})`;
          else if (vp._kmMode === 'y') hud.textContent = `Click Y-tick mark · y = ${pt.y.toFixed(1)} px (x = ${pt.x.toFixed(1)})`;
          else hud.textContent = `x = ${pt.x.toFixed(1)} px, y = ${pt.y.toFixed(1)} px · Ctrl+Scroll to zoom`;
        }
      };
      const onWinMove = (e) => { if (dragging) onMove(e); };
      const onUp = () => { if (!dragging) return; dragging = false; vp.classList.remove('is-dragging'); };
      const onClick = (e) => {
        if (didDrag || vp._kmMode === 'pan' || e.shiftKey) { didDrag = false; return; }
        e.preventDefault();
        const pt = evToImg(e);
        const pxVal = vp._kmMode === 'x' ? pt.x : pt.y;
        if (hud) hud.textContent = `Picked ${vp._kmMode.toUpperCase()}-tick at ${pxVal.toFixed(1)} px — enter value below!`;
        setTriggerValue('picked_tick', { axis: vp._kmMode, px: pxVal, x: pt.x, y: pt.y, ts: Date.now() });
      };
      const onWheel = (e) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        zoomAt(e.deltaY < 0 ? 1.2 : 1.0 / 1.2, e.clientX, e.clientY);
      };

      const setMode = (m) => () => { vp._kmMode = m; updateModeUI(); applyTransform(); };
      const onIn = () => { const r = vp.getBoundingClientRect(); zoomAt(1.35, r.left + r.width / 2, r.top + r.height / 2); };
      const onOut = () => { const r = vp.getBoundingClientRect(); zoomAt(1.0 / 1.35, r.left + r.width / 2, r.top + r.height / 2); };
      const onRst = () => { vp._kmScale = 1.0; vp._kmTx = 0.0; vp._kmTy = 0.0; applyTransform(); };

      vp.addEventListener('mousedown', onDown);
      vp.addEventListener('mousemove', onMove);
      window.addEventListener('mousemove', onWinMove);
      window.addEventListener('mouseup', onUp);
      vp.addEventListener('click', onClick);
      vp.addEventListener('wheel', onWheel, { passive: false });
      btnPan && btnPan.addEventListener('click', setMode('pan'));
      btnAddX && btnAddX.addEventListener('click', setMode('x'));
      btnAddY && btnAddY.addEventListener('click', setMode('y'));
      btnIn && btnIn.addEventListener('click', onIn);
      btnOut && btnOut.addEventListener('click', onOut);
      btnRst && btnRst.addEventListener('click', onRst);

      return () => {
        vp.removeEventListener('mousedown', onDown);
        vp.removeEventListener('mousemove', onMove);
        window.removeEventListener('mousemove', onWinMove);
        window.removeEventListener('mouseup', onUp);
        vp.removeEventListener('click', onClick);
        vp.removeEventListener('wheel', onWheel);
      };
    }
    """
    _CAL_VIEWER_COMPONENT = st.components.v2.component(
        "kmdigitize_cal_viewer",
        html=html_tpl,
        css=css_tpl,
        js=js_tpl,
    )
    return _CAL_VIEWER_COMPONENT


def _get_crop_picker_component() -> Any:
    """Register a lightweight (~250 KB) PNG+SVG drag-box crop picker (replaces 21 MB Plotly go.Image)."""
    global _CROP_PICKER_COMPONENT
    import streamlit as st

    mgr = st.components.v2.get_bidi_component_manager()
    if _CROP_PICKER_COMPONENT is not None and mgr.get("kmdigitize_crop_picker") is not None:
        return _CROP_PICKER_COMPONENT

    html_tpl = """
    <div class="km-crop-vp">
      <div class="km-crop-stage">
        <img class="km-crop-img" alt="Drag to select panel crop" draggable="false" />
        <svg class="km-crop-svg" preserveAspectRatio="none"></svg>
      </div>
      <div class="km-crop-hud">Click and drag a box over a single KM panel (with axes &amp; risk table)</div>
    </div>
    """
    css_tpl = """
    .km-crop-vp {
      position: relative;
      width: 100%;
      max-height: 68vh;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      overflow: hidden;
      background: #FFFFFF;
      border: 1px solid rgba(27, 38, 59, 0.16);
      border-radius: 7px;
      line-height: 0;
      user-select: none;
      cursor: crosshair;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    .km-crop-stage {
      position: relative;
      display: inline-block;
      max-width: 100%;
    }
    .km-crop-img {
      display: block;
      max-width: 100%;
      max-height: 68vh;
      width: auto;
      height: auto;
      pointer-events: none;
    }
    .km-crop-svg {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .km-crop-hud {
      position: absolute;
      top: 8px;
      left: 8px;
      background: rgba(27, 38, 59, 0.86);
      color: #FFFFFF;
      font-size: 12px;
      line-height: 1.3;
      padding: 4px 9px;
      border-radius: 5px;
      pointer-events: none;
    }
    """
    js_tpl = """
    export default function(component) {
      const { data, setTriggerValue, parentElement } = component;
      if (!data) return;
      const vp = parentElement.querySelector('.km-crop-vp');
      const img = parentElement.querySelector('.km-crop-img');
      const svg = parentElement.querySelector('.km-crop-svg');
      const hud = parentElement.querySelector('.km-crop-hud');
      if (!vp || !img || !svg) return;

      const imgW = Number(data.img_w) || 1;
      const imgH = Number(data.img_h) || 1;
      if (img.getAttribute('data-sig') !== data.img_sig) {
        img.src = data.img_uri;
        img.setAttribute('data-sig', data.img_sig || '');
      }
      svg.setAttribute('viewBox', `0 0 ${imgW} ${imgH}`);
      while (svg.firstChild) svg.removeChild(svg.firstChild);

      const SVG_NS = 'http://www.w3.org/2000/svg';
      const mk = (tag, attrs) => {
        const el = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
        return el;
      };

      const evToFrac = (e) => {
        const rect = img.getBoundingClientRect();
        const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
        const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(rect.height, 1)));
        return { fx, fy };
      };

      const drawBox = (fx1, fy1, fx2, fy2) => {
        while (svg.firstChild) svg.removeChild(svg.firstChild);
        const x1 = Math.min(fx1, fx2) * imgW, x2 = Math.max(fx1, fx2) * imgW;
        const y1 = Math.min(fy1, fy2) * imgH, y2 = Math.max(fy1, fy2) * imgH;
        const bw = x2 - x1, bh = y2 - y1;
        if (bw < 2 || bh < 2) return;
        // Darkened outer mask using evenodd path
        const d = `M0,0 H${imgW} V${imgH} H0 Z M${x1},${y1} H${x2} V${y2} H${x1} Z`;
        svg.appendChild(mk('path', { d, fill: 'rgba(15, 23, 42, 0.36)', 'fill-rule': 'evenodd' }));
        svg.appendChild(mk('rect', {
          x: x1, y: y1, width: bw, height: bh, fill: 'none',
          stroke: '#00B4D8', 'stroke-width': 2.2, 'stroke-dasharray': '6,4',
          'vector-effect': 'non-scaling-stroke',
        }));
        if (hud) hud.textContent = `Selection: ${Math.round(bw)} × ${Math.round(bh)} px — release to crop`;
      };

      let drawing = false;
      let sFx = 0, sFy = 0, cFx = 0, cFy = 0;

      const onDown = (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        const p = evToFrac(e);
        drawing = true;
        sFx = cFx = p.fx;
        sFy = cFy = p.fy;
      };
      const onMove = (e) => {
        if (!drawing) return;
        const p = evToFrac(e);
        cFx = p.fx; cFy = p.fy;
        drawBox(sFx, sFy, cFx, cFy);
      };
      const onUp = () => {
        if (!drawing) return;
        drawing = false;
        const x1 = Math.min(sFx, cFx), x2 = Math.max(sFx, cFx);
        const y1 = Math.min(sFy, cFy), y2 = Math.max(sFy, cFy);
        if ((x2 - x1) >= 0.03 && (y2 - y1) >= 0.03) {
          setTriggerValue('crop_frac', {
            x1: Math.round(x1 * 10000) / 10000,
            y1: Math.round(y1 * 10000) / 10000,
            x2: Math.round(x2 * 10000) / 10000,
            y2: Math.round(y2 * 10000) / 10000,
            ts: Date.now(),
          });
        } else {
          while (svg.firstChild) svg.removeChild(svg.firstChild);
          if (hud) hud.textContent = 'Drag a larger rectangle (at least 3% width/height) to crop';
        }
      };

      vp.addEventListener('mousedown', onDown);
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
      return () => {
        vp.removeEventListener('mousedown', onDown);
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
      };
    }
    """
    _CROP_PICKER_COMPONENT = st.components.v2.component(
        "kmdigitize_crop_picker",
        html=html_tpl,
        css=css_tpl,
        js=js_tpl,
    )
    return _CROP_PICKER_COMPONENT


def _render_compact_summary_bar(state: DigitizationState, elapsed_s: float) -> str:
    """Build a crisp, compact HTML badge bar so run metadata fits cleanly on any screen without truncation."""
    cal = state.calibration
    cal_txt = (
        f"{cal.x_residual_px:.2f} / {cal.y_residual_px:.2f} px ({cal.y_scale})"
        if cal is not None
        else "Uncalibrated"
    )
    engine_txt = "Vector PDF" if state.source_kind == "vector_pdf" else "Offline Raster ML"
    status_bg = "#FFF3CD" if state.needs_review else "#D1E7DD"
    status_fg = "#664D03" if state.needs_review else "#0F5132"
    status_lbl = "Needs Review" if state.needs_review else "QC Passed"
    pills = [
        ("Status", status_lbl, status_bg, status_fg),
        ("Engine", engine_txt, "#EDF2F7", "#1B263B"),
        ("Mode", f"{_effective_curve_type(state)} (t₀={state.start_time:g})", "#EDF2F7", "#1B263B"),
        ("Arms", str(len(state.extracted_arms)), "#EDF2F7", "#1B263B"),
        ("Axis Calib", cal_txt, "#EDF2F7", "#1B263B"),
        ("Time", f"{elapsed_s:.1f}s", "#EDF2F7", "#1B263B"),
    ]
    html_parts = [
        "<div style='display:flex;flex-wrap:wrap;gap:8px;margin:4px 0 12px 0;align-items:center;'>"
    ]
    for k, v, bg, fg in pills:
        html_parts.append(
            f"<span style='background:{bg};color:{fg};padding:4px 10px;border-radius:6px;"
            f"font-size:13px;line-height:1.3;border:1px solid rgba(0,0,0,0.08);'>"
            f"<strong style='opacity:0.75;font-weight:600;'>{k}:</strong> {v}</span>"
        )
    html_parts.append("</div>")
    return "".join(html_parts)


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

    # Initialize session keys cleanly
    st.session_state.setdefault("uploader_nonce", 0)
    st.session_state.setdefault("km_source_sig", None)
    st.session_state.setdefault("km_pdf_page", 0)
    st.session_state.setdefault("km_crop_frac", None)
    st.session_state.setdefault("km_crop_nonce", 0)
    st.session_state.setdefault("km_pending_action", None)
    st.session_state.setdefault("km_seed_xy", None)
    st.session_state.setdefault("km_seed_nonce", 0)
    st.session_state.setdefault("km_seed_feedback", None)
    st.session_state.setdefault("km_edit_pins", [])
    st.session_state.setdefault("km_edit_target_arm_id", None)
    st.session_state.setdefault("km_curve_undo_stack", [])
    st.session_state.setdefault("km_pending_curve_edit", None)
    st.session_state.setdefault("km_ref_arm_id", None)
    st.session_state.setdefault("km_state_rev", 0)
    st.session_state.setdefault("km_figure_nonce", 0)
    st.session_state.setdefault("km_cal_edit_nonce", 0)
    st.session_state.setdefault("km_scan_candidates", None)
    st.session_state.setdefault("km_scan_meta", None)
    st.session_state.setdefault("km_scan_selected_id", None)
    st.session_state.setdefault("km_scan_sort", "page")
    st.session_state.setdefault("km_cal_picked_tick", None)
    st.session_state.setdefault("km_last_cal_pick_ts", None)
    st.session_state.setdefault("km_last_crop_ts", None)

    def _bump_state_rev() -> None:
        st.session_state["km_state_rev"] = int(st.session_state.get("km_state_rev", 0)) + 1

    def _clear_scan_state() -> None:
        st.session_state["km_scan_candidates"] = None
        st.session_state["km_scan_meta"] = None
        st.session_state["km_scan_selected_id"] = None

    def _clear_all_session(reset_uploader: bool = True) -> None:
        for k in (
            "km_state",
            "km_elapsed",
            "km_opts",
            "km_seed_feedback",
            "km_cached_qc_rev",
            "km_cached_qc_img",
            "km_cached_qc_layers",
            "km_cached_qc_payload_rev",
            "km_cached_qc_payload",
            "km_cached_cal_payload_rev",
            "km_cached_cal_payload",
            "km_cached_crop_uri_key",
            "km_cached_crop_uri",
            "km_cached_pdf_sig",
            "km_cached_pdf_bytes",
            "km_cached_zip_rev",
            "km_cached_zip_bundle",
            "km_cached_seed_base_key",
            "km_cached_seed_base_rev",
            "km_cached_seed_base_img",
            "km_cached_seed_base_uri",
            "km_cal_picked_tick",
        ):
            st.session_state.pop(k, None)
        st.session_state["km_crop_frac"] = None
        st.session_state["km_crop_nonce"] += 1
        st.session_state["km_seed_xy"] = None
        st.session_state["km_seed_nonce"] += 1
        st.session_state["km_edit_pins"] = []
        st.session_state["km_edit_target_arm_id"] = None
        st.session_state["km_curve_undo_stack"] = []
        st.session_state["km_pending_curve_edit"] = None
        st.session_state["km_pdf_page"] = 0
        st.session_state["km_pending_action"] = None
        st.session_state["km_ref_arm_id"] = None
        st.session_state["km_source_sig"] = None
        st.session_state["km_figure_nonce"] = int(st.session_state.get("km_figure_nonce", 0)) + 1
        _clear_scan_state()
        _bump_state_rev()
        if reset_uploader:
            st.session_state["uploader_nonce"] += 1

    @st.cache_resource(show_spinner="Loading offline ONNX models...")
    def _load_pipeline(weights_dir_str: str, _api_rev: int = 3) -> KMDigitizePipeline:
        return KMDigitizePipeline(weights_dir=Path(weights_dir_str))

    @st.cache_data(show_spinner=False, max_entries=32)
    def _cached_pdf_page_count(sig: str, _pdf_bytes: bytes) -> int:
        return get_pdf_page_count(_pdf_bytes)

    @st.cache_data(show_spinner=False, max_entries=24)
    def _cached_pdf_preview(sig: str, page_idx: int, dpi: int, _pdf_bytes: bytes) -> tuple[Image.Image, int]:
        return load_pdf_preview(_pdf_bytes, page_idx, dpi=dpi)

    is_busy = st.session_state.get("km_pending_action") is not None

    # --- Header + Clear/New Figure action ---
    hdr_l, hdr_r = st.columns([5.5, 1.5])
    with hdr_l:
        st.markdown("### KMDigitize")
        st.caption(
            "100% Offline Kaplan–Meier Digitization & Constrained IPD Reconstruction · "
            "All neural inference, OCR, and statistical modelling run strictly locally on your machine."
        )
    with hdr_r:
        if st.button(
            "Clear / New Figure",
            use_container_width=True,
            disabled=is_busy,
            help="Clear the current digitization, reset crop & uploader, and start fresh with a new figure.",
        ):
            _clear_all_session(reset_uploader=True)
            st.rerun()

    # --- Sidebar: Models, Input Source, Statistical Options, & Primary Action ---
    with st.sidebar:
        st.header("1. Figure Input")
        default_wdir = st.session_state.get("km_weights_dir_val", "weights")
        s1_ok_def = (Path(default_wdir) / "stage1_layout.onnx").exists()
        s3_ok_def = (Path(default_wdir) / "stage3_curves.onnx").exists()
        with st.expander("Model Weights (Advanced)", expanded=not (s1_ok_def and s3_ok_def)):
            weights_dir_str = st.text_input(
                "ONNX Weights Directory",
                value=default_wdir,
                key="km_weights_dir_val",
                disabled=is_busy,
            )
        wdir = Path(weights_dir_str)
        s1_ok = (wdir / "stage1_layout.onnx").exists()
        s3_ok = (wdir / "stage3_curves.onnx").exists()
        if s1_ok and s3_ok:
            st.caption("● Offline ONNX models ready (Stage 1 + Stage 3)")
        else:
            st.error(
                f"Missing ONNX weights in `{wdir}` — expected `stage1_layout.onnx` and `stage3_curves.onnx`."
            )

        avail_examples = {k: v for k, v in LOCAL_EXAMPLES.items() if Path(v).exists()}
        if avail_examples:
            input_mode = st.radio(
                "Figure Source",
                ["Upload Image / PDF", "Local Benchmark Example"],
                horizontal=True,
                disabled=is_busy,
            )
        else:
            input_mode = "Upload Image / PDF"

        source_bytes: Optional[bytes] = None
        source_name: Optional[str] = None
        source_local_path: Optional[Path] = None
        source_sig: Optional[str] = None
        is_pdf = False

        if input_mode == "Upload Image / PDF":
            uploaded = st.file_uploader(
                "Drop a KM figure (PNG, JPG, TIFF) or PDF",
                type=["png", "jpg", "jpeg", "tif", "tiff", "pdf"],
                key=f"km_uploader_{st.session_state['uploader_nonce']}",
                disabled=is_busy,
            )
            if uploaded is not None:
                source_bytes = uploaded.getvalue()
                source_name = uploaded.name
                is_pdf = source_name.lower().endswith(".pdf")
                h_dig = hashlib.md5(source_bytes[:65536]).hexdigest()[:12]
                source_sig = f"upload:{source_name}:{len(source_bytes)}:{h_dig}"
        else:
            chosen = st.selectbox(
                "Choose a local example",
                list(avail_examples.keys()),
                disabled=is_busy,
            )
            source_local_path = Path(avail_examples[chosen])
            source_name = source_local_path.name
            is_pdf = source_local_path.suffix.lower() == ".pdf"
            source_sig = f"local:{source_local_path}"

        # Automatically clear stale digitization/crop/scan when switching to a brand-new figure
        if source_sig != st.session_state.get("km_source_sig"):
            for k in (
                "km_state",
                "km_elapsed",
                "km_opts",
                "km_seed_feedback",
                "km_cal_picked_tick",
                "km_cached_cal_payload_rev",
                "km_cached_cal_payload",
                "km_cached_crop_uri_key",
                "km_cached_crop_uri",
            ):
                st.session_state.pop(k, None)
            st.session_state["km_crop_frac"] = None
            st.session_state["km_crop_nonce"] += 1
            st.session_state["km_seed_xy"] = None
            st.session_state["km_seed_nonce"] += 1
            st.session_state["km_edit_pins"] = []
            st.session_state["km_edit_target_arm_id"] = None
            st.session_state["km_curve_undo_stack"] = []
            st.session_state["km_pending_curve_edit"] = None
            st.session_state["km_pdf_page"] = 0
            st.session_state["km_ref_arm_id"] = None
            st.session_state["km_source_sig"] = source_sig
            st.session_state["km_figure_nonce"] = int(st.session_state.get("km_figure_nonce", 0)) + 1
            _clear_scan_state()
            _bump_state_rev()

        use_vector_fastpath = True
        if is_pdf:
            use_vector_fastpath = st.checkbox(
                "Try exact Vector PDF extraction first (uncropped page)",
                value=True,
                disabled=is_busy,
                help="Extracts exact vector coordinates directly when the PDF contains vector strokes; automatically falls back to offline raster ML on scanned PDFs or cropped regions.",
            )

        st.divider()
        st.header("2. Digitization Options")
        ct_choice = st.selectbox(
            "Curve Type",
            ["Auto-detect", "Survival S(t)", "Cumulative Incidence 1-S(t)"],
            disabled=is_busy,
            help="Leave on Auto-detect unless an unusual curve starts near the middle of the y-axis. Landmark times, Guyot comparison, and PAVA uncertainty are available in the Results & Export tab.",
        )
        ct_override = (
            "survival"
            if ct_choice == "Survival S(t)"
            else ("cuminc" if ct_choice == "Cumulative Incidence 1-S(t)" else None)
        )

        # Load current preview image (cached across reruns — zero redundant PDF reads/renders!)
        n_pdf_pages = 1
        raw_pdf_bytes: bytes = b""
        preview_img: Optional[Image.Image] = None
        if is_pdf:
            try:
                if source_bytes is not None:
                    raw_pdf_bytes = source_bytes
                elif source_local_path is not None:
                    if st.session_state.get("km_cached_pdf_sig") != source_sig:
                        st.session_state["km_cached_pdf_bytes"] = source_local_path.read_bytes()
                        st.session_state["km_cached_pdf_sig"] = source_sig
                    raw_pdf_bytes = st.session_state.get("km_cached_pdf_bytes", b"")
                if raw_pdf_bytes and source_sig:
                    n_pdf_pages = _cached_pdf_page_count(source_sig, raw_pdf_bytes)
                    cur_p = int(np.clip(st.session_state["km_pdf_page"], 0, max(0, n_pdf_pages - 1)))
                    st.session_state["km_pdf_page"] = cur_p
                    preview_img, _ = _cached_pdf_preview(source_sig, cur_p, 150, raw_pdf_bytes)
            except Exception as exc:
                st.error(f"Could not read PDF: {exc}")
        elif source_bytes is not None:
            preview_img = Image.open(io.BytesIO(source_bytes)).convert("RGB")
        elif source_local_path is not None:
            preview_img = Image.open(source_local_path).convert("RGB")

        st.divider()
        can_run = (preview_img is not None) and ((s1_ok and s3_ok) or (is_pdf and use_vector_fastpath))
        is_digitizing = st.session_state.get("km_pending_action") == "digitize"
        btn_label = "Digitizing figure..." if is_digitizing else "Digitize Figure"
        if st.button(
            btn_label,
            type="primary",
            use_container_width=True,
            disabled=(not can_run) or is_busy,
        ):
            st.session_state["km_pending_action"] = "digitize"
            st.rerun()

        # Visible progress/spinner slot directly underneath the Digitize button!
        sidebar_progress_slot = st.empty()
        if is_digitizing:
            sidebar_progress_slot.info("Running offline pipeline (typically 12–25s on CPU)...")

    # --- Top-of-window PDF Page Navigator & Offline KM Plot / Panel Scanner ---
    is_scanning_pdf = st.session_state.get("km_pending_action") == "scan_pdf"
    is_scanning_img = st.session_state.get("km_pending_action") == "scan_image"

    if is_pdf and preview_img is not None:
        cur_p = int(st.session_state["km_pdf_page"])
        if n_pdf_pages > 1:
            nav1, nav2, nav3, nav4, nav5 = st.columns([1.15, 1.55, 1.05, 1.05, 1.75])
            with nav1:
                if st.button("◀ Prev Page", use_container_width=True, disabled=(cur_p <= 0) or is_busy):
                    st.session_state["km_pdf_page"] = max(0, cur_p - 1)
                    st.session_state["km_crop_frac"] = None
                    st.session_state["km_crop_nonce"] += 1
                    st.session_state["km_scan_selected_id"] = None
                    st.session_state.pop("km_state", None)
                    st.rerun()
            with nav2:
                st.markdown(
                    f"<div style='text-align:center;padding-top:6px;font-weight:600;'>"
                    f"PDF Page {cur_p + 1} of {n_pdf_pages}</div>",
                    unsafe_allow_html=True,
                )
            with nav3:
                jump_p = int(
                    st.number_input(
                        "Jump to page",
                        min_value=1,
                        max_value=n_pdf_pages,
                        value=cur_p + 1,
                        step=1,
                        label_visibility="collapsed",
                        disabled=is_busy,
                    )
                ) - 1
                if jump_p != cur_p:
                    st.session_state["km_pdf_page"] = jump_p
                    st.session_state["km_crop_frac"] = None
                    st.session_state["km_crop_nonce"] += 1
                    st.session_state["km_scan_selected_id"] = None
                    st.session_state.pop("km_state", None)
                    st.rerun()
            with nav4:
                if st.button("Next Page ▶", use_container_width=True, disabled=(cur_p >= n_pdf_pages - 1) or is_busy):
                    st.session_state["km_pdf_page"] = min(n_pdf_pages - 1, cur_p + 1)
                    st.session_state["km_crop_frac"] = None
                    st.session_state["km_crop_nonce"] += 1
                    st.session_state["km_scan_selected_id"] = None
                    st.session_state.pop("km_state", None)
                    st.rerun()
            with nav5:
                scan_lbl = "Scanning PDF..." if is_scanning_pdf else "Scan PDF for KM Plots"
                if st.button(
                    scan_lbl,
                    type="secondary",
                    use_container_width=True,
                    disabled=(not s1_ok) or is_busy,
                    help=(
                        "Automatically scan the entire PDF offline, identify every potential Kaplan–Meier plot "
                        "(including its page number), and split multi-panel figures into separate selectable panels."
                    ),
                ):
                    st.session_state["km_pending_action"] = "scan_pdf"
                    st.rerun()
        else:
            sp_l, sp_r = st.columns([4.4, 2.1])
            sp_l.caption("Single-page PDF loaded. Multi-panel figure? Auto-split every KM panel into selectable crops.")
            scan_lbl = "Scanning PDF..." if is_scanning_pdf else "Detect / Split KM Panels"
            if sp_r.button(
                scan_lbl,
                type="secondary",
                use_container_width=True,
                disabled=(not s1_ok) or is_busy,
            ):
                st.session_state["km_pending_action"] = "scan_pdf"
                st.rerun()
    elif preview_img is not None:
        sp_l, sp_r = st.columns([4.4, 2.1])
        sp_l.caption(
            "Multi-panel composite figure (e.g. A/B/C)? Automatically detect and split each KM panel into selectable crops."
        )
        split_lbl = "Detecting panels..." if is_scanning_img else "Auto-Detect / Split Panels"
        if sp_r.button(
            split_lbl,
            type="secondary",
            use_container_width=True,
            disabled=(not s1_ok) or is_busy,
            help="Run offline Stage 1 layout detection (~0.6s) to separate individual KM panels inside a multi-panel figure.",
        ):
            st.session_state["km_pending_action"] = "scan_image"
            st.rerun()

    # --- Execute pending PDF or multi-panel image scan with live progress bar ---
    if st.session_state.get("km_pending_action") == "scan_pdf" and raw_pdf_bytes:
        with st.status(f"Scanning {n_pdf_pages}-page PDF for potential KM plots (100% offline)...", expanded=True) as scan_status:
            scan_prog = st.progress(0, text=f"Pre-screening {n_pdf_pages} PDF pages with PyMuPDF...")
            t0 = time.perf_counter()
            try:
                pipe = _load_pipeline(weights_dir_str)
                s1 = pipe.stage1

                def _on_scan_progress(done: int, total: int, page_1idx: int, found_so_far: int) -> None:
                    frac_p = int(round(100.0 * done / max(1, total)))
                    scan_prog.progress(
                        min(99, max(5, frac_p)),
                        text=(
                            f"Inspecting figure page {done}/{total} (PDF page {page_1idx}) — "
                            f"{found_so_far} potential KM panel(s) found so far..."
                        ),
                    )

                n_tot_p, n_pre_p, found_cands = scan_pdf_for_km_candidates(
                    raw_pdf_bytes,
                    stage1_detector=s1,
                    progress_cb=_on_scan_progress,
                )
            except Exception as exc:
                st.session_state["km_pending_action"] = None
                scan_status.update(label=f"PDF scan failed: {exc}", state="error")
                st.error(f"PDF scan error: {exc}")
                st.stop()

            dt_scan = time.perf_counter() - t0
            scan_prog.progress(100, text=f"Scan complete in {dt_scan:.1f}s — found {len(found_cands)} potential KM panel(s)!")
            scan_status.update(
                label=f"PDF scan complete ({dt_scan:.1f}s · {len(found_cands)} panel(s) across {n_pre_p} figure pages)",
                state="complete",
            )

        st.session_state["km_scan_candidates"] = found_cands
        st.session_state["km_scan_meta"] = {
            "total_pages": n_tot_p,
            "prescreened_pages": n_pre_p,
            "elapsed_s": dt_scan,
            "is_pdf": True,
        }
        if found_cands:
            ordered0 = sort_km_candidates(found_cands, st.session_state.get("km_scan_sort", "page"))
            first_c = ordered0[0]
            st.session_state["km_scan_selected_id"] = first_c.candidate_id
            st.session_state["km_pdf_page"] = first_c.page_index
            st.session_state["km_crop_frac"] = first_c.crop_box_frac
            st.session_state["km_crop_nonce"] += 1
            st.session_state.pop("km_state", None)
            _bump_state_rev()
        else:
            st.session_state["km_scan_selected_id"] = None
        st.session_state["km_pending_action"] = None
        st.rerun()

    if st.session_state.get("km_pending_action") == "scan_image" and preview_img is not None:
        with st.spinner("Detecting and splitting KM panels (100% offline)..."):
            t0 = time.perf_counter()
            try:
                pipe = _load_pipeline(weights_dir_str)
                s1 = pipe.stage1
                found_cands = detect_panel_candidates_on_image(preview_img, stage1_detector=s1, page_index=0)
            except Exception as exc:
                st.session_state["km_pending_action"] = None
                st.error(f"Panel detection error: {exc}")
                st.stop()
            dt_scan = time.perf_counter() - t0

        st.session_state["km_scan_candidates"] = found_cands
        st.session_state["km_scan_meta"] = {
            "total_pages": 1,
            "prescreened_pages": 1,
            "elapsed_s": dt_scan,
            "is_pdf": False,
        }
        if found_cands:
            first_c = found_cands[0]
            st.session_state["km_scan_selected_id"] = first_c.candidate_id
            st.session_state["km_crop_frac"] = first_c.crop_box_frac
            st.session_state["km_crop_nonce"] += 1
            st.session_state.pop("km_state", None)
            _bump_state_rev()
        else:
            st.session_state["km_scan_selected_id"] = None
        st.session_state["km_pending_action"] = None
        st.rerun()

    # --- Detected Potential KM Plots Cycler & Interactive Thumbnail Gallery ---
    scan_cands: Optional[list[CandidateKMFigure]] = st.session_state.get("km_scan_candidates")
    if scan_cands is not None:
        scan_meta: dict[str, Any] = st.session_state.get("km_scan_meta") or {}
        scan_is_pdf = bool(scan_meta.get("is_pdf", is_pdf))
        has_state_now = "km_state" in st.session_state

        if len(scan_cands) == 0:
            nc1, nc2 = st.columns([5.2, 1.2])
            nc1.info(
                "No potential Kaplan–Meier plots were automatically detected. "
                "You can still navigate pages manually and click-and-drag a crop box below."
            )
            if nc2.button("Dismiss", use_container_width=True, disabled=is_busy):
                _clear_scan_state()
                st.rerun()
        else:
            def _activate_candidate(cand: CandidateKMFigure) -> None:
                st.session_state["km_scan_selected_id"] = cand.candidate_id
                if scan_is_pdf:
                    st.session_state["km_pdf_page"] = int(cand.page_index)
                st.session_state["km_crop_frac"] = cand.crop_box_frac
                st.session_state["km_crop_nonce"] += 1
                st.session_state.pop("km_state", None)
                _bump_state_rev()
                st.rerun()

            with st.container(border=True):
                sort_mode = st.session_state.get("km_scan_sort", "page")
                ordered_cands = sort_km_candidates(scan_cands, mode=sort_mode)
                n_found = len(ordered_cands)
                n_pages_hit = len({c.page_index for c in ordered_cands})
                dt_s = float(scan_meta.get("elapsed_s", 0.0))

                # Summary & Sort Header
                sh1, sh2, sh3 = st.columns([3.7, 1.6, 1.1])
                if scan_is_pdf:
                    tot_p = int(scan_meta.get("total_pages", n_pdf_pages))
                    sh1.markdown(
                        f"**Detected Potential KM Plots:** {n_found} panel(s) across {n_pages_hit} page(s) of {tot_p} "
                        f"<span style='color:#6c757d;font-size:12px;'>({dt_s:.1f}s offline)</span>",
                        unsafe_allow_html=True,
                    )
                else:
                    sh1.markdown(
                        f"**Detected KM Panels:** {n_found} separate panel(s) found "
                        f"<span style='color:#6c757d;font-size:12px;'>({dt_s:.1f}s offline)</span>",
                        unsafe_allow_html=True,
                    )

                sort_labels = {"page": "Sort: Page order", "confidence": "Sort: Highest confidence"}
                sort_choice = sh2.selectbox(
                    "Sort detected plots",
                    ["page", "confidence"],
                    index=0 if sort_mode == "page" else 1,
                    format_func=lambda k: sort_labels[k],
                    label_visibility="collapsed",
                    accept_new_options=False,
                    disabled=is_busy,
                    key="km_scan_sort_sel",
                )
                if sort_choice != sort_mode:
                    st.session_state["km_scan_sort"] = sort_choice
                    st.rerun()
                if sh3.button("Clear Scan", use_container_width=True, disabled=is_busy):
                    _clear_scan_state()
                    st.rerun()

                # Locate currently selected candidate index (None if user manually navigated to another page)
                sel_id = st.session_state.get("km_scan_selected_id")
                cur_idx_opt: Optional[int] = next(
                    (i for i, c in enumerate(ordered_cands) if c.candidate_id == sel_id),
                    None,
                )

                # Click-only candidate cycler (Prev | Dropdown | Next)
                st.markdown(
                    "<style>"
                    "div[data-testid='stSelectbox'] div[aria-label='Select detected KM plot'] input,"
                    "div[data-testid='stSelectbox'] div[aria-label='Sort detected plots'] input"
                    "{caret-color:transparent !important;pointer-events:none !important;width:0px !important;opacity:0 !important;}"
                    "</style>",
                    unsafe_allow_html=True,
                )
                cy1, cy2, cy3 = st.columns([1.15, 4.1, 1.15])
                with cy1:
                    if st.button(
                        "◀ Prev Plot",
                        use_container_width=True,
                        disabled=(n_found <= 1 and cur_idx_opt is not None) or is_busy,
                    ):
                        prev_i = (cur_idx_opt - 1) % n_found if cur_idx_opt is not None else n_found - 1
                        _activate_candidate(ordered_cands[prev_i])
                with cy2:
                    labels = [format_candidate_label(c, i, n_found, is_pdf=scan_is_pdf) for i, c in enumerate(ordered_cands)]
                    if cur_idx_opt is None:
                        opts_idx = [-1] + list(range(n_found))
                        chosen_opt = st.selectbox(
                            "Select detected KM plot",
                            opts_idx,
                            index=0,
                            format_func=lambda i: "Choose a detected KM plot to jump..." if i == -1 else labels[i],
                            label_visibility="collapsed",
                            accept_new_options=False,
                            disabled=is_busy,
                            key=f"km_scan_cycler_{sort_mode}_{n_found}_none",
                        )
                        if int(chosen_opt) >= 0:
                            _activate_candidate(ordered_cands[int(chosen_opt)])
                    else:
                        chosen_idx = st.selectbox(
                            "Select detected KM plot",
                            list(range(n_found)),
                            index=cur_idx_opt,
                            format_func=lambda i: labels[i],
                            label_visibility="collapsed",
                            accept_new_options=False,
                            disabled=is_busy,
                            key=f"km_scan_cycler_{sort_mode}_{n_found}_{sel_id}",
                        )
                        if int(chosen_idx) != cur_idx_opt:
                            _activate_candidate(ordered_cands[int(chosen_idx)])
                with cy3:
                    if st.button(
                        "Next Plot ▶",
                        use_container_width=True,
                        disabled=(n_found <= 1 and cur_idx_opt is not None) or is_busy,
                    ):
                        next_i = (cur_idx_opt + 1) % n_found if cur_idx_opt is not None else 0
                        _activate_candidate(ordered_cands[next_i])

                # Expandable Visual Thumbnail Gallery (click any panel card to load & magnify it!)
                with st.expander(
                    f"Thumbnail Gallery — Click Any Plot to Load & Digitize ({n_found})",
                    expanded=not has_state_now,
                ):
                    n_cols = 4 if n_found >= 4 else (3 if n_found == 3 else 2)
                    for row_start in range(0, n_found, n_cols):
                        row_items = ordered_cands[row_start : row_start + n_cols]
                        cols = st.columns(n_cols)
                        for col_i, cand in enumerate(row_items):
                            is_sel = cand.candidate_id == sel_id
                            tier_bg, tier_fg = (
                                ("#D1E7DD", "#0F5132")
                                if cand.confidence_tier == "High"
                                else (("#FFF3CD", "#664D03") if cand.confidence_tier == "Medium" else ("#E9ECEF", "#495057"))
                            )
                            loc_badge = (
                                f"Page {cand.page_index + 1}" + (f" · Panel {cand.panel_index + 1}/{cand.n_panels_on_page}" if cand.n_panels_on_page > 1 else "")
                                if scan_is_pdf
                                else f"Panel {cand.panel_index + 1}/{cand.n_panels_on_page}"
                            )
                            rt_pill = (
                                "<span style='background:#E0F2FE;color:#075985;padding:1px 6px;border-radius:4px;font-size:11px;margin-left:4px;'>Risk table</span>"
                                if cand.has_risk_table
                                else ""
                            )
                            with cols[col_i]:
                                with st.container(border=True):
                                    st.markdown(
                                        f"<div style='display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin-bottom:6px;'>"
                                        f"<strong style='font-size:12.5px;'>{loc_badge}</strong>"
                                        f"<span style='background:{tier_bg};color:{tier_fg};padding:1px 6px;border-radius:4px;font-size:11px;font-weight:600;'>{cand.confidence_tier}</span>"
                                        f"{rt_pill}</div>",
                                        unsafe_allow_html=True,
                                    )
                                    st.image(cand.thumbnail, use_container_width=True)
                                    if cand.caption_snippet:
                                        snip = cand.caption_snippet[:64] + ("…" if len(cand.caption_snippet) > 64 else "")
                                        st.caption(snip)
                                    if st.button(
                                        "Selected ✓" if is_sel else "Select Plot",
                                        key=f"km_scan_card_{cand.candidate_id}",
                                        type="primary" if is_sel else "secondary",
                                        use_container_width=True,
                                        disabled=is_sel or is_busy,
                                    ):
                                        _activate_candidate(cand)

    # --- Execute pending digitization with live progress bar (button is already greyed out!) ---
    if st.session_state.get("km_pending_action") == "digitize" and preview_img is not None:
        crop_box_frac = st.session_state.get("km_crop_frac")
        page_index = int(st.session_state.get("km_pdf_page", 0))

        prog_bar = sidebar_progress_slot.progress(10, text="Loading offline ONNX models...")
        with st.status("Digitizing figure 100% offline...", expanded=True) as status_box:
            st.write("Loading Stage 1 layout & Stage 3 curve ONNX models...")
            pipe = _load_pipeline(weights_dir_str)
            prog_bar.progress(30, text="Running Stage 1–4 offline digitization...")
            st.write("Running Layout detection → Offline OCR & axis calibration → Curve tracing → Constrained IPD...")
            t0 = time.perf_counter()
            try:
                if source_local_path is not None:
                    state = pipe.digitize(
                        source_local_path,
                        page_index=page_index,
                        crop_box_frac=crop_box_frac,
                        use_vector_fastpath=use_vector_fastpath,
                        compare_guyot=False,
                        run_ensemble=False,
                        ensemble_samples=25,
                        landmark_times=None,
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
                            compare_guyot=False,
                            run_ensemble=False,
                            ensemble_samples=25,
                            landmark_times=None,
                            curve_type_override=ct_override,
                        )
                        state.source_path = Path(source_name or "uploaded_figure")
                    finally:
                        tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                st.session_state["km_pending_action"] = None
                prog_bar.empty()
                status_box.update(label=f"Digitization failed: {exc}", state="error")
                st.error(f"Digitization error: {exc}")
                st.stop()

            elapsed = time.perf_counter() - t0
            prog_bar.progress(100, text=f"Done in {elapsed:.1f}s!")
            status_box.update(label=f"Digitization complete ({elapsed:.1f}s)", state="complete")

        st.session_state["km_state"] = state
        st.session_state["km_elapsed"] = elapsed
        st.session_state["km_opts"] = {
            "compare_guyot": False,
            "run_ensemble": False,
            "ensemble_samples": 25,
            "landmark_times": None,
            "landmark_str": "",
            "weights_dir": weights_dir_str,
        }
        st.session_state["km_seed_xy"] = None
        st.session_state["km_seed_feedback"] = None
        st.session_state["km_edit_pins"] = []
        st.session_state["km_edit_target_arm_id"] = (
            state.extracted_arms[0].arm_id if state.extracted_arms else -1
        )
        st.session_state["km_curve_undo_stack"] = []
        st.session_state["km_pending_curve_edit"] = None
        st.session_state["km_ref_arm_id"] = (
            state.pairwise_comparisons[0].ref_arm_id if state.pairwise_comparisons else None
        )
        _bump_state_rev()
        st.session_state["km_pending_action"] = None
        st.rerun()

    # --- Pre-digitization Interactive Click-and-Drag Crop & Magnified Preview ---
    if preview_img is not None:
        has_state = "km_state" in st.session_state
        crop_frac = st.session_state.get("km_crop_frac")
        crop_label = (
            "Input Figure & Crop — Captured Region Active"
            if crop_frac is not None
            else "Input Figure & Interactive Click-and-Drag Crop"
        )
        with st.expander(crop_label, expanded=not has_state):
            if crop_frac is not None:
                # Show the captured crop MAGNIFIED to full viewer width (same scale as a normal JPEG!)
                cropped_im = crop_pil_by_frac(preview_img, crop_frac)
                cc1, cc2 = st.columns([4.5, 1.5])
                cc1.caption(
                    f"Captured crop: **{cropped_im.width}×{cropped_im.height} px** "
                    f"(X: {crop_frac[0]*100:.0f}%–{crop_frac[2]*100:.0f}%, "
                    f"Y: {crop_frac[1]*100:.0f}%–{crop_frac[3]*100:.0f}%). "
                    "Click **Digitize Figure** in the sidebar to run on this magnified crop."
                )
                if cc2.button("Reset / Re-crop", use_container_width=True, disabled=is_busy):
                    st.session_state["km_crop_frac"] = None
                    st.session_state["km_crop_nonce"] += 1
                    st.session_state.pop("km_state", None)
                    st.rerun()
                st.image(cropped_im, use_container_width=True)
            else:
                st.caption(
                    "**Optional crop:** Click and drag a rectangle directly over the figure below to capture a single "
                    "KM panel (including its y-axis labels, x-axis ticks, and risk table), or click **Digitize Figure** "
                    "immediately to run on the whole image."
                )
                try:
                    crop_uri_key = (source_sig, int(st.session_state.get("km_pdf_page", 0)), preview_img.size)
                    if st.session_state.get("km_cached_crop_uri_key") != crop_uri_key or "km_cached_crop_uri" not in st.session_state:
                        st.session_state["km_cached_crop_uri"] = pil_to_png_data_uri(preview_img)
                        st.session_state["km_cached_crop_uri_key"] = crop_uri_key

                    def _on_crop_selected() -> None:
                        cval = st.session_state.get("km_png_crop_picker")
                        cf = cval.get("crop_frac") if isinstance(cval, dict) else getattr(cval, "crop_frac", None)
                        if isinstance(cf, dict) and {"x1", "y1", "x2", "y2"}.issubset(cf.keys()):
                            ts = cf.get("ts")
                            if ts is not None and ts == st.session_state.get("km_last_crop_ts"):
                                return
                            st.session_state["km_last_crop_ts"] = ts
                            st.session_state["km_crop_frac"] = (
                                float(cf["x1"]),
                                float(cf["y1"]),
                                float(cf["x2"]),
                                float(cf["y2"]),
                            )
                            st.session_state["km_crop_nonce"] += 1
                            st.session_state.pop("km_state", None)

                    crop_comp = _get_crop_picker_component()
                    crop_comp(
                        data={
                            "img_uri": st.session_state["km_cached_crop_uri"],
                            "img_sig": f"crop_{crop_uri_key}",
                            "img_w": preview_img.width,
                            "img_h": preview_img.height,
                        },
                        key="km_png_crop_picker",
                        on_crop_frac_change=_on_crop_selected,
                    )
                except Exception:
                    st.image(preview_img, caption=f"{source_name or 'Figure'} ({preview_img.width}×{preview_img.height} px)", use_container_width=True)

            # Optional numeric fine-tune fallback tucked cleanly out of the way
            with st.expander("Manual numeric crop fine-tuning (optional)", expanded=False):
                cur_f = crop_frac or (0.0, 0.0, 1.0, 1.0)
                mc1, mc2, mc3, mc4, mc5 = st.columns([1, 1, 1, 1, 1.2])
                nl = mc1.number_input("Left %", 0, 95, int(round(cur_f[0] * 100)), step=1)
                nr = mc2.number_input("Right %", 5, 100, int(round(cur_f[2] * 100)), step=1)
                nt = mc3.number_input("Top %", 0, 95, int(round(cur_f[1] * 100)), step=1)
                nb = mc4.number_input("Bottom %", 5, 100, int(round(cur_f[3] * 100)), step=1)
                mc5.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if mc5.button("Apply Box", use_container_width=True, disabled=is_busy):
                    if nr > nl and nb > nt:
                        if nl == 0 and nr == 100 and nt == 0 and nb == 100:
                            st.session_state["km_crop_frac"] = None
                        else:
                            st.session_state["km_crop_frac"] = (nl / 100.0, nt / 100.0, nr / 100.0, nb / 100.0)
                        st.session_state["km_crop_nonce"] += 1
                        st.session_state.pop("km_state", None)
                        st.rerun()

    # --- Active Review Workspace ---
    if "km_state" not in st.session_state:
        if preview_img is None:
            st.info("Upload a Kaplan–Meier figure or pick a local NICE/NEJM example in the sidebar, then click **Digitize Figure**.")
        return

    state: DigitizationState = st.session_state["km_state"]
    opts: dict[str, Any] = st.session_state.get("km_opts", {})
    pipe = _load_pipeline(opts.get("weights_dir", weights_dir_str))
    cal = state.calibration

    # Compact, readable run-characteristics badge bar (zero clipping!)
    st.markdown(
        _render_compact_summary_bar(state, float(st.session_state.get("km_elapsed", 0.0))),
        unsafe_allow_html=True,
    )

    # Permanent container keeps DOM slot indices strictly stable when needs_review flips True <-> False
    # (prevents active-tab resets, QC zoom resets, and stale widget-tree shifts!)
    with st.container():
        if state.needs_review or state.warnings:
            with st.expander(f"Review Notices ({len(state.warnings)})", expanded=state.needs_review):
                for w in state.warnings:
                    st.warning(w)

    # Always-visible instant client-side PNG + SVG zoomable QC overlay (<1 ms layer toggles, 60 fps pan/zoom!)
    cur_rev = int(st.session_state.get("km_state_rev", 0))
    @st.fragment
    def _qc_overlay_fragment() -> None:
        if (
            st.session_state.get("km_cached_qc_payload_rev") != cur_rev
            or "km_cached_qc_payload" not in st.session_state
        ):
            st.session_state["km_cached_qc_payload"] = build_qc_viewer_payload(state, state_rev=cur_rev)
            st.session_state["km_cached_qc_payload_rev"] = cur_rev
        qc_payload = st.session_state["km_cached_qc_payload"]

        try:
            qc_comp = _get_qc_viewer_component()
            qc_comp(data=qc_payload, key="km_instant_qc_viewer")
        except Exception:
            # Graceful fallback for headless AppTest / non-v2 runtimes: cached crisp Matplotlib QC overlay
            tc1, tc2, tc3, tc4 = st.columns([1.4, 1.6, 1.4, 1.2])
            show_dig = tc1.checkbox("Digitized curves", value=True, key="qc_layer_dig")
            show_ipd = tc2.checkbox("Reconstructed IPD", value=True, key="qc_layer_ipd")
            show_cens = tc3.checkbox("Censoring marks (+)", value=True, key="qc_layer_cens", disabled=not show_dig)
            show_box = tc4.checkbox("Panel box", value=True, key="qc_layer_box")

            cache_dict = st.session_state.setdefault("km_cached_qc_layers", {})
            if st.session_state.get("km_cached_qc_rev") != cur_rev:
                cache_dict.clear()
                st.session_state["km_cached_qc_rev"] = cur_rev
            layer_key = (bool(show_dig), bool(show_ipd), bool(show_box), bool(show_cens))
            if layer_key not in cache_dict:
                cache_dict[layer_key] = render_qc_overlay(
                    state,
                    show_digitized=bool(show_dig),
                    show_reconstructed=bool(show_ipd),
                    show_panel_box=bool(show_box),
                    show_censor_marks=bool(show_cens),
                )
            st.image(cache_dict[layer_key], use_container_width=True)
        st.caption(
            "**How to inspect this QC plot:** Hold **Ctrl + Scroll** (or click **+ / −** or check **Wheel zoom**) to **zoom**, drag to **pan**, and double-click (or **Reset**) to return to 100%. "
            "Hover anywhere for live **(t, S/F)** coordinates; click **↗/↙** to move the legend."
        )

    _qc_overlay_fragment()

    # Execute pending curve fix / pin-snap / direct segment patch / new-arm trace (buttons already greyed out!)
    if st.session_state.get("km_pending_action") in ("seed_trace", "curve_edit"):
        req = st.session_state.get("km_pending_curve_edit")
        if req is None and st.session_state.get("km_pending_seed_xy") is not None:
            pxy = st.session_state["km_pending_seed_xy"]
            req = {"pins": [(float(pxy[0]), float(pxy[1]))], "fix_arm_id": None, "mode": "viterbi_snap"}
        if req and req.get("pins"):
            pins_req: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in req["pins"]]
            fix_aid: Optional[int] = req.get("fix_arm_id")
            pin_mode_req: str = str(req.get("mode", "viterbi_snap"))

            # Push Undo snapshot before modifying curves so user can revert in 1 click!
            undo_stack: list[dict[str, Any]] = list(st.session_state.get("km_curve_undo_stack") or [])
            undo_stack.append(
                {
                    "arms": copy.deepcopy(state.extracted_arms),
                    "matches": copy.deepcopy(state.arm_matches),
                    "n_init_overrides": dict(state.n_init_overrides),
                    "ref_arm_id": st.session_state.get("km_ref_arm_id"),
                }
            )
            st.session_state["km_curve_undo_stack"] = undo_stack[-10:]

            prev_n_arms = len(state.extracted_arms)
            target_lbl = get_arm_display_label(state, fix_aid) if fix_aid is not None else "New Arm"
            if "fix_arm_id" not in inspect.signature(pipe.recompute_from_edits).parameters:
                st.session_state["km_curve_undo_stack"].pop()
                st.session_state["km_pending_action"] = None
                st.session_state["km_pending_curve_edit"] = None
                st.error(
                    "The KMDigitize backend (`pipeline.py`) was updated while this Streamlit server was already running. "
                    "Please stop Streamlit (`Ctrl+C` in your terminal) and restart `streamlit run app.py` so Python loads the updated curve-fixing engine."
                )
                st.stop()
            status_title = (
                f"Patching segment on {target_lbl} ({len(pins_req)} pins)..."
                if pin_mode_req == "manual_patch"
                else (
                    f"Snapping & re-tracing {target_lbl} through {len(pins_req)} pin(s)..."
                    if fix_aid is not None
                    else f"Tracing new curve through {len(pins_req)} pin(s)..."
                )
            )
            with st.status(status_title, expanded=True) as sbox:
                t_ed = time.perf_counter()
                pipe.recompute_from_edits(
                    state,
                    fix_arm_id=fix_aid,
                    guide_pins_px=pins_req,
                    pin_mode=pin_mode_req,  # type: ignore[arg-type]
                    ref_arm_id=st.session_state.get("km_ref_arm_id"),
                    compare_guyot=bool(opts.get("compare_guyot", False)),
                    run_ensemble=bool(opts.get("run_ensemble", False)),
                    ensemble_samples=int(opts.get("ensemble_samples", 25)),
                    landmark_times=opts.get("landmark_times"),
                )
                dt_ed = time.perf_counter() - t_ed
                st.session_state["km_elapsed"] = dt_ed

                if fix_aid is not None:
                    upd = next((a for a in state.extracted_arms if a.arm_id == fix_aid), None)
                    if upd is not None and len(upd.steps_px) >= 2:
                        upd_lbl = get_arm_display_label(state, upd.arm_id)
                        action_word = "Patched segment on" if pin_mode_req == "manual_patch" else "Updated"
                        st.session_state["km_seed_feedback"] = (
                            "success",
                            f"{action_word} **{upd_lbl}** in place ({len(upd.steps_px)} step vertices, "
                            f"t = {float(np.min(upd.times)):.1f}–{float(np.max(upd.times)):.1f}) in {dt_ed:.2f}s. "
                            "Label & risk-table mapping preserved — click **Undo Last Curve Edit** anytime to revert.",
                        )
                        st.session_state["km_edit_pins"] = []
                    else:
                        # Revert automatically if Stage 3 failed to trace anything valid
                        snap = st.session_state["km_curve_undo_stack"].pop()
                        state.extracted_arms = snap["arms"]
                        state.arm_matches = snap["matches"]
                        state.n_init_overrides = snap["n_init_overrides"]
                        pipe.run_stage4(
                            state,
                            compare_guyot=bool(opts.get("compare_guyot", False)),
                            run_ensemble=bool(opts.get("run_ensemble", False)),
                            ensemble_samples=int(opts.get("ensemble_samples", 25)),
                            landmark_times=opts.get("landmark_times"),
                            ref_arm_id=snap["ref_arm_id"],
                        )
                        st.session_state["km_seed_feedback"] = (
                            "warning",
                            f"Could not trace a valid curve for **{target_lbl}** at those pins — original curve kept. "
                            "Try clicking directly on the curve or use **Patch Segment Directly**.",
                        )
                elif len(state.extracted_arms) > prev_n_arms:
                    new_arm = state.extracted_arms[-1]
                    if len(new_arm.steps_px) >= 2:
                        st.session_state["km_seed_feedback"] = (
                            "success",
                            f"Added **{new_arm.label}** ({len(new_arm.steps_px)} step vertices, "
                            f"t = {float(np.min(new_arm.times)):.1f}–{float(np.max(new_arm.times)):.1f}) in {dt_ed:.1f}s.",
                        )
                        st.session_state["km_edit_pins"] = []
                    else:
                        state.extracted_arms.pop()
                        st.session_state["km_curve_undo_stack"].pop()
                        st.session_state["km_seed_feedback"] = (
                            "warning",
                            "No curve pixels were traced through those pins — try clicking directly on a clean segment of the missed curve.",
                        )
                sbox.update(label=f"Curve update finished ({dt_ed:.2f}s)", state="complete")
        _bump_state_rev()
        st.session_state["km_pending_action"] = None
        st.session_state["km_pending_seed_xy"] = None
        st.session_state["km_pending_curve_edit"] = None
        st.rerun()

    # Versioned widget prefix isolates form/data_editor state per figure without unmounting widgets during fragment reruns
    src_hash = hashlib.md5(str(st.session_state.get("km_source_sig") or "mem").encode("utf-8")).hexdigest()[:6]
    fig_nonce = int(st.session_state.get("km_figure_nonce", 0))
    cal_nonce = int(st.session_state.get("km_cal_edit_nonce", 0))
    w_pfx = f"{src_hash}_{fig_nonce}"

    # Five staged interactive tabs
    tab_arms, tab_rt, tab_axes, tab_seed, tab_results = st.tabs(
        [
            "Arms & Labels",
            "Risk Table & Mode",
            "Axis Calibration",
            "Fix / Add Curves",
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

        with st.form(f"arms_edit_form_{w_pfx}"):
            new_labels: dict[int, str] = {}
            new_mapping: dict[int, Optional[int]] = {}
            new_n_overrides: dict[int, int] = {}
            drop_ids: list[int] = []

            for idx, arm in enumerate(state.extracted_arms):
                m = match_by_arm.get(arm.arm_id)
                cur_lbl = m.arm_label if m is not None else arm.label
                cur_row = m.risk_row_idx if m is not None else None
                color_hex = OVERLAY_PALETTE[idx % len(OVERLAY_PALETTE)]

                col_keep, col_chip, col_lbl, col_row, col_n = st.columns([0.6, 0.45, 2.2, 2.5, 1.25])
                keep_arm = col_keep.checkbox("Keep", value=True, key=f"keep_arm_{w_pfx}_{arm.arm_id}")
                col_chip.markdown(
                    f"<div style='width:22px;height:22px;border-radius:4px;background:{color_hex};margin-top:28px;border:1px solid #333;'></div>",
                    unsafe_allow_html=True,
                )
                lbl_val = col_lbl.text_input(
                    f"Arm {arm.arm_id + 1} Label",
                    value=cur_lbl,
                    key=f"lbl_arm_{w_pfx}_{arm.arm_id}",
                )
                opt_labels = [o[1] for o in rt_options]
                opt_keys = [o[0] for o in rt_options]
                default_opt_idx = opt_keys.index(cur_row) if cur_row in opt_keys else 0
                chosen_opt = col_row.selectbox(
                    f"Matched Risk Row ({m.match_reason if m else 'none'})",
                    options=opt_labels,
                    index=default_opt_idx,
                    key=f"row_arm_{w_pfx}_{arm.arm_id}",
                )
                chosen_row_idx = opt_keys[opt_labels.index(chosen_opt)]

                cur_n = state.n_init_overrides.get(arm.arm_id) or arm.n_init_hint or 0
                n_val = col_n.number_input(
                    "Override N (0=auto)",
                    min_value=0,
                    max_value=500000,
                    value=int(cur_n),
                    step=1,
                    key=f"n_arm_{w_pfx}_{arm.arm_id}",
                )

                if not keep_arm:
                    drop_ids.append(arm.arm_id)
                else:
                    new_labels[arm.arm_id] = lbl_val.strip() or f"Arm {arm.arm_id + 1}"
                    new_mapping[arm.arm_id] = chosen_row_idx
                    if n_val > 0:
                        new_n_overrides[arm.arm_id] = int(n_val)

            apply_arms = st.form_submit_button("Apply Arm & Label Edits (<1s)", type="primary")

        if apply_arms:
            t_ed = time.perf_counter()
            for aid in list(state.n_init_overrides.keys()):
                if aid not in new_n_overrides:
                    state.n_init_overrides.pop(aid, None)
            # Clear saved ref_arm_id if that arm was dropped; otherwise keep default/selected ref arm
            cur_ref = st.session_state.get("km_ref_arm_id")
            if cur_ref in drop_ids:
                cur_ref = None
                st.session_state["km_ref_arm_id"] = None
            pipe.recompute_from_edits(
                state,
                arm_labels=new_labels,
                arm_to_risk_row=new_mapping,
                n_init_overrides=new_n_overrides if new_n_overrides else None,
                drop_arm_ids=drop_ids if drop_ids else None,
                ref_arm_id=cur_ref,
                compare_guyot=bool(opts.get("compare_guyot", False)),
                run_ensemble=bool(opts.get("run_ensemble", False)),
                ensemble_samples=int(opts.get("ensemble_samples", 25)),
                landmark_times=opts.get("landmark_times"),
            )
            st.session_state["km_ref_arm_id"] = (
                state.pairwise_comparisons[0].ref_arm_id if state.pairwise_comparisons else None
            )
            _bump_state_rev()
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
            key=f"rt_ct_{w_pfx}",
        )
        edit_start = col_m2.number_input(
            "Start Time (t₀)",
            value=float(state.start_time),
            step=1.0,
            key=f"rt_start_{w_pfx}",
        )
        tp_str = col_m3.text_input(
            "Risk-Table Timepoints (comma-separated)",
            value=", ".join(f"{t:g}" for t in rt_tps),
            key=f"rt_tps_{w_pfx}",
        )

        opt_r1, opt_r2 = st.columns([2.2, 2.0])
        edit_use_cens = opt_r1.checkbox(
            "Use detected censoring marks (+) in Stage 4 IPD",
            value=bool(state.use_censoring_ticks),
            key=f"rt_use_cens_{w_pfx}",
            help="Uncheck if noisy gridlines or dense symbols produced spurious censoring ticks on this figure.",
        )
        cur_is_cumhaz = bool(state.calibration is not None and getattr(state.calibration, "is_cumhaz", False))
        edit_is_cumhaz = (
            opt_r1.checkbox(
                "Nelson-Aalen Cumulative Hazard Y-axis (S(t) = exp(-H(t)))",
                value=cur_is_cumhaz,
                key=f"rt_cumhaz_{w_pfx}",
                help="Enable when Y-axis plots cumulative hazard H(t) rather than cumulative incidence 1 - S(t).",
            )
            if edit_ct == "cuminc"
            else False
        )
        has_aux_mat = state.risk_table is not None and state.risk_table.aux_matrix is not None
        edit_aux_kind: Optional[str] = state.risk_table.aux_kind if state.risk_table is not None else None
        if has_aux_mat:
            aux_opts = [
                (None, "Ignore parenthetical counts"),
                ("cumevents", "Cumulative Events — e.g. at risk (events)"),
                ("cumcensor", "Cumulative Censored — e.g. at risk (censored)"),
            ]
            aux_keys = [o[0] for o in aux_opts]
            aux_lbls = [o[1] for o in aux_opts]
            cur_aux_i = aux_keys.index(edit_aux_kind) if edit_aux_kind in aux_keys else 0
            chosen_aux_lbl = opt_r2.selectbox(
                "Parenthetical numbers in risk table",
                options=aux_lbls,
                index=cur_aux_i,
                key=f"rt_aux_kind_{w_pfx}",
            )
            edit_aux_kind = aux_keys[aux_lbls.index(chosen_aux_lbl)]

        edited_rt_df = st.data_editor(
            rt_df,
            num_rows="dynamic",
            use_container_width=True,
            key=f"rt_data_editor_{w_pfx}",
        )
        if st.button("Apply Risk Table & Mode Edits (<1s)", type="primary", disabled=is_busy):
            try:
                parsed_tps = parse_landmark_text(tp_str) or rt_tps
            except ValueError:
                st.error("Timepoints must be comma-separated numbers.")
                st.stop()
            new_rt = dataframe_to_risk_table(edited_rt_df, parsed_tps)
            if new_rt is not None and state.risk_table is not None:
                if state.risk_table.aux_matrix is not None and len(state.risk_table.aux_matrix) == len(new_rt.n_risk_matrix):
                    new_rt.aux_matrix = state.risk_table.aux_matrix
                    new_rt.aux_kind = edit_aux_kind  # type: ignore[assignment]
                if (
                    state.risk_table.interval_events_matrix is not None
                    and len(state.risk_table.interval_events_matrix) == len(new_rt.n_risk_matrix)
                ):
                    new_rt.interval_events_matrix = state.risk_table.interval_events_matrix
            if state.calibration is not None:
                state.calibration.is_cumhaz = bool(edit_is_cumhaz and edit_ct == "cuminc")
            t_ed = time.perf_counter()
            pipe.recompute_from_edits(
                state,
                risk_table=new_rt,
                curve_type=edit_ct,  # type: ignore[arg-type]
                start_time=float(edit_start),
                use_censoring_ticks=bool(edit_use_cens),
                ref_arm_id=st.session_state.get("km_ref_arm_id"),
                compare_guyot=bool(opts.get("compare_guyot", False)),
                run_ensemble=bool(opts.get("run_ensemble", False)),
                ensemble_samples=int(opts.get("ensemble_samples", 25)),
                landmark_times=opts.get("landmark_times"),
            )
            _bump_state_rev()
            st.session_state["km_elapsed"] = time.perf_counter() - t_ed
            st.rerun()

    # ------------------------------------------------------------------
    # TAB 3: Visual Axis Calibration Check & Editor (Lightweight PNG+SVG + Click-to-Add Tick!)
    # ------------------------------------------------------------------
    with tab_axes:
        st.subheader("Visual Axis Calibration Check & Editor")
        st.markdown(
            "1. **Inspect ticks:** Orange markers show **X-ticks** and green markers show **Y-ticks** (grey = rejected OCR outlier). Hold **Ctrl+Scroll** (or click **+ / −**) to zoom.\n"
            "2. **Click to add a missing tick:** Select **+ Click to Add X-Tick** or **+ Click to Add Y-Tick**, click directly on the tick mark, enter its numeric value below, and click **Add Tick**.\n"
            "3. **Fix or remove any tick:** Edit values directly in the tables below, then click **Recalibrate Axes & Recompute**."
        )
        if (
            st.session_state.get("km_cached_cal_payload_rev") != cur_rev
            or "km_cached_cal_payload" not in st.session_state
        ):
            qc_cached = st.session_state.get("km_cached_qc_payload")
            reuse_uri = (
                qc_cached.get("img_uri")
                if (isinstance(qc_cached, dict) and st.session_state.get("km_cached_qc_payload_rev") == cur_rev)
                else None
            )
            st.session_state["km_cached_cal_payload"] = build_calibration_viewer_payload(
                state, state_rev=cur_rev, cached_img_uri=reuse_uri
            )
            st.session_state["km_cached_cal_payload_rev"] = cur_rev
        cal_payload = st.session_state["km_cached_cal_payload"]

        def _on_cal_tick_picked() -> None:
            cv = st.session_state.get("km_instant_cal_viewer")
            pk = cv.get("picked_tick") if isinstance(cv, dict) else getattr(cv, "picked_tick", None)
            if isinstance(pk, dict) and "axis" in pk and "px" in pk:
                ts = pk.get("ts")
                if ts is not None and ts == st.session_state.get("km_last_cal_pick_ts"):
                    return
                st.session_state["km_last_cal_pick_ts"] = ts
                st.session_state["km_cal_picked_tick"] = {
                    "axis": str(pk["axis"]),
                    "px": float(pk["px"]),
                }

        try:
            cal_comp = _get_calibration_viewer_component()
            cal_comp(
                data=cal_payload,
                key="km_instant_cal_viewer",
                on_picked_tick_change=_on_cal_tick_picked,
            )
        except Exception:
            st.image(render_calibration_overlay(state), use_container_width=True)

        picked_tk = st.session_state.get("km_cal_picked_tick")
        if isinstance(picked_tk, dict):
            pk_axis = str(picked_tk["axis"]).upper()
            pk_px = float(picked_tk["px"])
            qa1, qa2, qa3, qa4 = st.columns([2.2, 1.5, 1.3, 1.0])
            qa1.info(f"Picked **{pk_axis}-tick** at **`{pk_px:.1f} px`** — enter its axis label value:")
            pk_val_str = qa2.text_input(
                f"{pk_axis}-tick value (e.g. 12 or 50)",
                value="",
                key=f"cal_quick_val_{w_pfx}_{pk_axis}_{pk_px:.1f}",
            )
            qa3.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            qa4.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if qa3.button("Add Tick & Recalibrate", type="primary", use_container_width=True, disabled=is_busy):
                parsed_v, has_pct = parse_tick_number(pk_val_str)
                if parsed_v is None:
                    st.error("Enter a valid number (e.g. `0`, `12`, `50`, or `0.5`).")
                else:
                    new_obs = TickObservation(
                        px=pk_px,
                        raw_text=pk_val_str.strip(),
                        parsed_value=float(parsed_v),
                        has_percent=bool(has_pct),
                    )
                    upd_x = list(state.x_ticks_obs)
                    upd_y = list(state.y_ticks_obs)
                    if pk_axis == "X":
                        upd_x.append(new_obs)
                    else:
                        upd_y.append(new_obs)
                    st.session_state["km_cal_picked_tick"] = None
                    t_ed = time.perf_counter()
                    pipe.recompute_from_edits(
                        state,
                        x_ticks_obs=upd_x,
                        y_ticks_obs=upd_y,
                        ref_arm_id=st.session_state.get("km_ref_arm_id"),
                        compare_guyot=bool(opts.get("compare_guyot", False)),
                        run_ensemble=bool(opts.get("run_ensemble", False)),
                        ensemble_samples=int(opts.get("ensemble_samples", 25)),
                        landmark_times=opts.get("landmark_times"),
                    )
                    st.session_state["km_cal_edit_nonce"] = cal_nonce + 1
                    _bump_state_rev()
                    st.session_state["km_elapsed"] = time.perf_counter() - t_ed
                    st.rerun()
            if qa4.button("Cancel", use_container_width=True):
                st.session_state["km_cal_picked_tick"] = None
                st.rerun()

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
                key=f"x_ticks_editor_{w_pfx}_{cal_nonce}",
            )
        with col_ax2:
            st.markdown("**Y-Axis Ticks (Survival / Incidence)**")
            y_df = st.data_editor(
                ticks_to_dataframe(state.y_ticks_obs),
                num_rows="dynamic",
                use_container_width=True,
                key=f"y_ticks_editor_{w_pfx}_{cal_nonce}",
            )
        if st.button("Recalibrate Axes & Recompute (<1s)", type="primary", disabled=is_busy):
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
                    ref_arm_id=st.session_state.get("km_ref_arm_id"),
                    compare_guyot=bool(opts.get("compare_guyot", False)),
                    run_ensemble=bool(opts.get("run_ensemble", False)),
                    ensemble_samples=int(opts.get("ensemble_samples", 25)),
                    landmark_times=opts.get("landmark_times"),
                )
                _bump_state_rev()
                st.session_state["km_elapsed"] = time.perf_counter() - t_ed
                st.rerun()

    # ------------------------------------------------------------------
    # TAB 4: Fix / Add Curves via Multi-Pin Snapping, Direct Segment Patching, & Undo (@st.fragment)
    # ------------------------------------------------------------------
    with tab_seed:
        st.subheader("Fix a Drifted / Partial Curve or Add a Missed Curve")
        st.markdown(
            "1. Pick which arm to **fix in place** (keeps its label & risk-table row!) or select **+ Add New Curve**.\n"
            "2. **Left-click directly on the true curve** wherever it drifted, crossed wrongly, or stopped early "
            "(drop **1+ numbered pins**; right-click anywhere to undo the last pin).\n"
            "3. Choose **Snap / Re-trace through Pins** *(auto-snaps to plotted steps via Stage 3 + monotonic Viterbi)* "
            "or **Patch Segment Directly** *(instantly splices your exact step clicks only between your leftmost and rightmost pin, leaving the rest untouched)*."
        )

        fb = st.session_state.get("km_seed_feedback")
        if fb:
            if fb[0] == "success":
                st.success(fb[1])
            else:
                st.warning(fb[1])

        @st.fragment
        def _curve_editor_fragment() -> None:
            img_w, img_h = state.image.size
            arm_opts: list[int] = [a.arm_id for a in state.extracted_arms] + [-1]
            arm_lbl_map: dict[int, str] = {}
            for i, a in enumerate(state.extracted_arms):
                disp_name = get_arm_display_label(state, a.arm_id)
                col_name = OVERLAY_COLOR_NAMES[i % len(OVERLAY_COLOR_NAMES)]
                arm_lbl_map[a.arm_id] = f"Fix in place: {disp_name} ({col_name})"
            arm_lbl_map[-1] = "+ Add New Curve"

            saved_target = st.session_state.get("km_edit_target_arm_id")
            if saved_target not in arm_opts:
                saved_target = arm_opts[0]
                st.session_state["km_edit_target_arm_id"] = saved_target

            # Click-only target selector + Undo Last Curve Edit button
            st.markdown(
                "<style>"
                "div[data-testid='stSelectbox'] div[aria-label='Curve to fix or add'] input"
                "{caret-color:transparent !important;pointer-events:none !important;width:0px !important;opacity:0 !important;}"
                "</style>",
                unsafe_allow_html=True,
            )
            undo_stack = st.session_state.get("km_curve_undo_stack") or []
            top_l, top_r = st.columns([3.8, 1.8])
            chosen_target = top_l.selectbox(
                "Curve to fix or add",
                options=arm_opts,
                index=arm_opts.index(saved_target),
                format_func=lambda aid: arm_lbl_map[aid],
                accept_new_options=False,
                disabled=is_busy,
                key=f"km_curve_target_sel_{cur_rev}_{len(arm_opts)}",
            )
            if int(chosen_target) != int(saved_target):
                st.session_state["km_edit_target_arm_id"] = int(chosen_target)
                st.session_state["km_edit_pins"] = []
                saved_target = int(chosen_target)

            top_r.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            if top_r.button(
                f"Undo Last Curve Edit ({len(undo_stack)})" if undo_stack else "Undo Last Curve Edit",
                use_container_width=True,
                disabled=(not undo_stack) or is_busy,
                help="Revert the most recent curve snap, patch, or addition and immediately recompute IPD.",
            ):
                snap = undo_stack.pop()
                st.session_state["km_curve_undo_stack"] = undo_stack
                state.extracted_arms = snap["arms"]
                state.arm_matches = snap["matches"]
                state.n_init_overrides = snap["n_init_overrides"]
                st.session_state["km_ref_arm_id"] = snap["ref_arm_id"]
                t_u = time.perf_counter()
                pipe.run_stage4(
                    state,
                    compare_guyot=bool(opts.get("compare_guyot", False)),
                    run_ensemble=bool(opts.get("run_ensemble", False)),
                    ensemble_samples=int(opts.get("ensemble_samples", 25)),
                    landmark_times=opts.get("landmark_times"),
                    ref_arm_id=snap["ref_arm_id"],
                )
                st.session_state["km_elapsed"] = time.perf_counter() - t_u
                st.session_state["km_edit_pins"] = []
                st.session_state["km_seed_feedback"] = ("success", "Reverted the last curve edit.")
                _bump_state_rev()
                st.rerun(scope="app")

            focus_arm_id: Optional[int] = None if int(saved_target) == -1 else int(saved_target)

            # Colour-matched Arm Legend strip (identical labels & colours to Arms & Labels + QC Overlay!)
            if state.extracted_arms:
                chips = ["<div style='display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 8px 0;align-items:center;'>"]
                for i, a in enumerate(state.extracted_arms):
                    disp_name = get_arm_display_label(state, a.arm_id)
                    c_hex = OVERLAY_PALETTE[i % len(OVERLAY_PALETTE)]
                    is_f = focus_arm_id is not None and a.arm_id == focus_arm_id
                    is_dim = focus_arm_id is not None and not is_f
                    border_css = f"2px solid {c_hex}" if is_f else "1px solid rgba(0,0,0,0.12)"
                    bg_css = "#FFFFFF" if is_f else ("#F8F9FA" if is_dim else "#FFFFFF")
                    op_css = "0.55" if is_dim else "1.0"
                    sw_col = "#9BA5B2" if is_dim else c_hex
                    chips.append(
                        f"<span style='display:inline-flex;align-items:center;gap:6px;padding:3px 9px;"
                        f"border-radius:6px;border:{border_css};background:{bg_css};opacity:{op_css};font-size:12.5px;'>"
                        f"<span style='width:11px;height:11px;border-radius:3px;background:{sw_col};display:inline-block;'></span>"
                        f"<span>{'<strong>' + disp_name + '</strong> (editing)' if is_f else disp_name}</span></span>"
                    )
                chips.append("</div>")
                st.markdown("".join(chips), unsafe_allow_html=True)

            # Cache the focus-highlighted base image + PNG URI per (state_rev, focus_arm_id)
            cache_key = (cur_rev, focus_arm_id)
            if st.session_state.get("km_cached_seed_base_key") != cache_key or "km_cached_seed_base_img" not in st.session_state:
                sb_im = render_curve_edit_base(state, focus_arm_id=focus_arm_id)
                st.session_state["km_cached_seed_base_img"] = sb_im
                st.session_state["km_cached_seed_base_uri"] = pil_to_png_data_uri(sb_im)
                st.session_state["km_cached_seed_base_key"] = cache_key
            seed_base = st.session_state["km_cached_seed_base_img"]
            seed_uri = st.session_state["km_cached_seed_base_uri"]

            def _on_pin_add() -> None:
                val = st.session_state.get("km_curve_pin_picker")
                clicked = val.get("clicked_xy") if isinstance(val, dict) else getattr(val, "clicked_xy", None)
                if isinstance(clicked, dict) and "x" in clicked and "y" in clicked:
                    ts = clicked.get("ts")
                    if ts is not None and ts == st.session_state.get("km_last_pin_ts"):
                        return
                    st.session_state["km_last_pin_ts"] = ts
                    pins_cur = list(st.session_state.get("km_edit_pins") or [])
                    pins_cur.append((float(clicked["x"]), float(clicked["y"])))
                    st.session_state["km_edit_pins"] = pins_cur

            def _on_pin_remove() -> None:
                val = st.session_state.get("km_curve_pin_picker")
                rem_ts = val.get("remove_last") if isinstance(val, dict) else getattr(val, "remove_last", None)
                if rem_ts is not None and rem_ts != st.session_state.get("km_last_rem_ts"):
                    st.session_state["km_last_rem_ts"] = rem_ts
                    pins_cur = list(st.session_state.get("km_edit_pins") or [])
                    if pins_cur:
                        pins_cur.pop()
                        st.session_state["km_edit_pins"] = pins_cur

            cur_pins: list[tuple[float, float]] = list(st.session_state.get("km_edit_pins") or [])

            try:
                pin_comp = _get_exact_seed_picker_component()
                pin_comp(
                    data={
                        "img_uri": seed_uri,
                        "img_sig": f"rev_{cur_rev}_arm_{focus_arm_id}",
                        "img_w": img_w,
                        "img_h": img_h,
                        "curve_type": state.curve_type,
                        "pins": [{"x": p[0], "y": p[1]} for p in cur_pins],
                    },
                    key="km_curve_pin_picker",
                    on_clicked_xy_change=_on_pin_add,
                    on_remove_last_change=_on_pin_remove,
                )
            except Exception:
                st.image(render_multi_pin_preview(seed_base, cur_pins), use_container_width=True)

            # Compact pin summary + Remove Last / Clear controls
            p1, p2, p3 = st.columns([3.6, 1.1, 1.0])
            if cur_pins:
                coord_str = ", ".join(f"#{i + 1} ({p[0]:.0f}, {p[1]:.0f})" for i, p in enumerate(cur_pins[:6]))
                if len(cur_pins) > 6:
                    coord_str += f", … (+{len(cur_pins) - 6} more)"
                p1.caption(f"**{len(cur_pins)} pin(s) placed:** {coord_str}")
            else:
                hint_txt = (
                    "Selected arm is highlighted in bold above — click directly on the true curve where it drifted or stopped early."
                    if focus_arm_id is not None
                    else "Click 1 or more points along the missed curve above to guide tracing."
                )
                p1.caption(hint_txt)

            if p2.button("Remove Last Pin", use_container_width=True, disabled=(not cur_pins) or is_busy):
                st.session_state["km_edit_pins"] = cur_pins[:-1]
                st.rerun()
            if p3.button("Clear Pins", use_container_width=True, disabled=(not cur_pins) or is_busy):
                st.session_state["km_edit_pins"] = []
                st.rerun()

            # Primary & Secondary Action Buttons
            is_running_edit = st.session_state.get("km_pending_action") in ("seed_trace", "curve_edit")
            if focus_arm_id is not None:
                ac1, ac2 = st.columns([1.4, 1.4])
                snap_lbl = "Snapping curve..." if is_running_edit else "Snap / Re-trace Curve through Pins"
                if ac1.button(
                    snap_lbl,
                    type="primary",
                    use_container_width=True,
                    disabled=(not cur_pins) or is_busy,
                    help=(
                        "Runs one Stage 3 trace anchored on your deviated pin(s), blends with the already-accurate parts "
                        "of this arm, and locks the monotonic Viterbi decoder through every pin (~3–5 s)."
                    ),
                ):
                    st.session_state["km_pending_curve_edit"] = {
                        "pins": list(cur_pins),
                        "fix_arm_id": focus_arm_id,
                        "mode": "viterbi_snap",
                    }
                    st.session_state["km_pending_action"] = "curve_edit"
                    st.rerun(scope="app")

                patch_lbl = "Patching segment..." if is_running_edit else "Patch Segment Directly (<0.1s)"
                if ac2.button(
                    patch_lbl,
                    type="secondary",
                    use_container_width=True,
                    disabled=(len(cur_pins) < 2) or is_busy,
                    help=(
                        "Requires at least 2 pins. Instantly splices a clean monotonic step path through your pins "
                        "ONLY between your leftmost and rightmost click, leaving everything outside untouched — ideal "
                        "when a short chunk is hidden behind text or faint dashed lines."
                    ),
                ):
                    st.session_state["km_pending_curve_edit"] = {
                        "pins": list(cur_pins),
                        "fix_arm_id": focus_arm_id,
                        "mode": "manual_patch",
                    }
                    st.session_state["km_pending_action"] = "curve_edit"
                    st.rerun(scope="app")
            else:
                add_lbl = "Tracing new curve..." if is_running_edit else "Trace New Curve through Pins"
                if st.button(
                    add_lbl,
                    type="primary",
                    use_container_width=True,
                    disabled=(not cur_pins) or is_busy,
                    help="Runs one Stage 3 Pass-2 trace guided through all placed pins (~3–5 s) and adds a new arm.",
                ):
                    st.session_state["km_pending_curve_edit"] = {
                        "pins": list(cur_pins),
                        "fix_arm_id": None,
                        "mode": "viterbi_snap",
                    }
                    st.session_state["km_pending_action"] = "curve_edit"
                    st.rerun(scope="app")

            if is_running_edit:
                st.info("Updating curve and recomputing IPD...")

            # Collapsible manual coordinate entry for keyboard / exact numeric pinning
            with st.expander("Add a pin by exact (x, y) pixel coordinate (optional)", expanded=False):
                mc1, mc2, mc3 = st.columns([1.2, 1.2, 1.4])
                mx = mc1.number_input("Pin X (px)", min_value=0.0, max_value=float(img_w), value=round(img_w * 0.5, 1), step=1.0, disabled=is_busy)
                my = mc2.number_input("Pin Y (px)", min_value=0.0, max_value=float(img_h), value=round(img_h * 0.5, 1), step=1.0, disabled=is_busy)
                mc3.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
                if mc3.button("Add Coordinate Pin", use_container_width=True, disabled=is_busy):
                    st.session_state["km_edit_pins"] = cur_pins + [(float(mx), float(my))]
                    st.rerun()

        _curve_editor_fragment()

    # ------------------------------------------------------------------
    # TAB 5: Results, Statistical Summaries & Offline Downloads
    # ------------------------------------------------------------------
    with tab_results:
        st.subheader("Digitized Curve & Reconstructed IPD Summaries")

        # Landmark times selector right above Direct Digitized Curve Summaries
        cur_lm_str = str(opts.get("landmark_str", ""))
        if not cur_lm_str and opts.get("landmark_times"):
            cur_lm_str = ", ".join(f"{float(t):g}" for t in opts["landmark_times"])
        lm_c1, lm_c2 = st.columns([3.6, 1.3])
        new_lm_str = lm_c1.text_input(
            "Landmark times (optional, e.g. 12, 24)",
            value=cur_lm_str,
            disabled=is_busy,
            key=f"res_landmark_times_{cur_rev}",
            help=(
                "Specific timepoints (in x-axis units, e.g. '12, 24' for 12- and 24-month survival) where you want "
                "exact survival probabilities S(t) reported side-by-side across every arm so you can verify against "
                "published landmark numbers. Leave blank to auto-pick 3 shared clean timepoints."
            ),
        )
        lm_c2.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        apply_lm = lm_c2.button(
            "Apply Landmarks",
            use_container_width=True,
            disabled=is_busy,
            key=f"res_apply_landmarks_{cur_rev}",
        )
        if apply_lm or new_lm_str.strip() != cur_lm_str.strip():
            try:
                parsed_lms = parse_landmark_text(new_lm_str)
            except ValueError:
                st.error("Landmark times must be comma-separated numbers (e.g. `12, 24`).")
            else:
                opts["landmark_times"] = parsed_lms
                opts["landmark_str"] = new_lm_str.strip()
                st.session_state["km_opts"] = opts
                t_lm = time.perf_counter()
                if state.ipd_constrained is not None:
                    pipe.recompute_summaries_only(
                        state,
                        landmark_times=parsed_lms,
                        ref_arm_id=st.session_state.get("km_ref_arm_id"),
                    )
                else:
                    pipe.run_stage4(
                        state,
                        compare_guyot=bool(opts.get("compare_guyot", False)),
                        run_ensemble=bool(opts.get("run_ensemble", False)),
                        ensemble_samples=int(opts.get("ensemble_samples", 25)),
                        landmark_times=parsed_lms,
                        ref_arm_id=st.session_state.get("km_ref_arm_id"),
                    )
                st.session_state["km_elapsed"] = time.perf_counter() - t_lm
                _bump_state_rev()
                st.rerun()

        is_cuminc = state.curve_type == "cuminc"
        prob_sym = "F" if is_cuminc else "S"
        if is_cuminc:
            st.info(
                "**Cumulative Incidence mode (`F(t) = 1 − S(t)`):** Landmark values below are shown as cumulative incidence `F(t)`. "
                "Reconstructed IPD treats the curve as a 1-minus-Kaplan–Meier event curve; on competing-risks Aalen–Johansen CIF plots, "
                "this approximates competing events as independent censoring — interpret hazard ratios with caution."
            )

        if state.direct_curve_summaries:
            st.markdown("**Direct Digitized Curve Summaries** *(computed directly from step curves across shared timepoints; no N required)*")
            dir_rows = []
            for ds in state.direct_curve_summaries:
                row: dict[str, Any] = {
                    "Arm": ds.arm_label,
                    f"Median {prob_sym}(t)": "NR" if ds.median is None else f"{ds.median:.2f}",
                    f"RMST (τ={ds.rmst_tau:.1f})": f"{ds.rmst:.2f}",
                }
                for lt, lv in sorted(ds.landmarks.items()):
                    disp_v = (1.0 - lv) if is_cuminc else lv
                    row[f"{prob_sym}({lt:g})"] = f"{disp_v * 100.0:.1f}%"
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
                irow: dict[str, Any] = {
                    "Arm": s.arm_label,
                    "N": s.n,
                    "Events": s.events,
                    "Censored": s.censored,
                    f"Median {prob_sym}(t) (95% CI)": f"{med_str} ({ci_lo}–{ci_hi})",
                    f"RMST (τ={s.rmst_tau:.1f})": round(s.rmst, 2),
                }
                for lt, (sv, slo, shi) in sorted(s.landmarks.items()):
                    est = (1.0 - sv) if is_cuminc else sv
                    lo_v = (1.0 - shi) if is_cuminc else slo
                    hi_v = (1.0 - slo) if is_cuminc else shi
                    irow[f"{prob_sym}({lt:g}) (95% CI)"] = f"{est * 100.0:.1f}% ({lo_v * 100.0:.1f}–{hi_v * 100.0:.1f}%)"
                irow["Reconstructed IPD MAE"] = round(km_mae, 4)
                irow["Risk-Table MAE"] = "—" if rt_mae is None else round(rt_mae, 2)
                ipd_rows.append(irow)
            st.dataframe(pd.DataFrame(ipd_rows), use_container_width=True, hide_index=True)
        else:
            st.info(
                "No risk table or starting N was available for Stage 4 IPD reconstruction (KMDigitize never fabricates N). "
                "Enter starting N per arm in the **Arms & Labels** tab or add a risk table in **Risk Table & Mode** to unlock IPD."
            )

        if state.ipd_constrained is not None and len(state.arm_summaries) >= 2:
            # Make Reference Arm dropdown strictly click-only (no typing cursor or free-text entry)
            st.markdown(
                """
                <style>
                .st-key-km_ref_arm_dropdown_wrap [data-baseweb="select"] {
                    cursor: pointer !important;
                }
                .st-key-km_ref_arm_dropdown_wrap [data-baseweb="select"] input {
                    caret-color: transparent !important;
                    pointer-events: none !important;
                    width: 0px !important;
                    min-width: 0px !important;
                    opacity: 0 !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            pw_h1, pw_h2 = st.columns([3.2, 2.0])
            pw_h1.markdown("**Pairwise Hazard Ratios & Log-Rank Tests (Reconstructed IPD)**")
            arm_ref_opts = [(s.arm_id, f"{s.arm_label} (Arm {s.arm_id + 1})") for s in state.arm_summaries]
            arm_ref_ids = [o[0] for o in arm_ref_opts]
            arm_ref_lbls = [o[1] for o in arm_ref_opts]
            cur_ref_id = (
                state.pairwise_comparisons[0].ref_arm_id
                if state.pairwise_comparisons
                else arm_ref_ids[0]
            )
            default_ref_idx = arm_ref_ids.index(cur_ref_id) if cur_ref_id in arm_ref_ids else 0
            with pw_h2:
                with st.container(key="km_ref_arm_dropdown_wrap"):
                    chosen_ref_lbl = st.selectbox(
                        "Reference Arm (denominator)",
                        options=arm_ref_lbls,
                        index=default_ref_idx,
                        accept_new_options=False,
                        key=f"pairwise_ref_arm_{cur_rev}",
                        help="Select the reference (control) arm from the dropdown. Changing this immediately recomputes Cox HRs, 95% CIs, and Log-rank tests for every comparator arm.",
                    )
            chosen_ref_id = arm_ref_ids[arm_ref_lbls.index(chosen_ref_lbl)]
            if chosen_ref_id != cur_ref_id:
                update_pairwise_reference_arm(
                    state,
                    ref_arm_id=chosen_ref_id,
                    landmark_times=opts.get("landmark_times"),
                )
                st.session_state["km_ref_arm_id"] = chosen_ref_id
                _bump_state_rev()
                st.rerun()

            st.caption(
                "HR = hazard(first-named arm) / hazard(Reference Arm): **HR < 1.0** means lower hazard (better survival / lower incidence) in the first-named arm."
            )
            pw_rows = [format_pairwise_row(c, invert=False) for c in state.pairwise_comparisons]
            st.dataframe(pd.DataFrame(pw_rows), use_container_width=True, hide_index=True)

        # --- On-Demand Sensitivity & Uncertainty Checks (Guyot 2012 & PAVA Ensemble) ---
        st.divider()
        st.markdown("**Optional Comparison & Uncertainty Checks**")
        has_ipd_arms = bool(state.arm_summaries)
        if not has_ipd_arms:
            st.caption("Add a risk table or starting N per arm to enable Guyot (2012) comparison and PAVA ensemble uncertainty.")

        cur_guyot = bool(opts.get("compare_guyot", False))
        cur_ens = bool(opts.get("run_ensemble", False))
        cur_draws = int(opts.get("ensemble_samples", 25))

        opt_c1, opt_c2, opt_c3, opt_c4 = st.columns([1.7, 1.9, 1.4, 0.9])
        want_guyot = opt_c1.checkbox(
            "Compare side-by-side with Guyot (2012)",
            value=cur_guyot,
            disabled=(not has_ipd_arms) or is_busy,
            key=f"res_compare_guyot_{cur_rev}",
            help="Run classic Guyot (2012) IPD reconstruction alongside KMDigitize's censoring-aware constrained solver for methodological comparison.",
        )
        want_ens = opt_c2.checkbox(
            "Run PAVA admissible ensemble uncertainty",
            value=cur_ens,
            disabled=(not has_ipd_arms) or is_busy,
            key=f"res_run_ensemble_{cur_rev}",
            help=(
                "Because exact censoring times between risk-table columns are not uniquely identifiable from a published "
                "KM plot, this generates multiple plausible IPD datasets (jittering digitization uncertainty via unbiased "
                "Pool Adjacent Violators isotonic projection, PAVA) and reports empirical 5th–95th percentile intervals "
                "for Median, RMST, and Cox Hazard Ratios."
            ),
        )
        want_draws = (
            int(
                opt_c3.slider(
                    "Ensemble draws",
                    10,
                    100,
                    cur_draws,
                    step=5,
                    disabled=(not has_ipd_arms) or is_busy,
                    key=f"res_ens_draws_{cur_rev}",
                )
            )
            if want_ens
            else cur_draws
        )
        apply_draws = False
        if want_ens and want_draws != cur_draws:
            opt_c4.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            apply_draws = opt_c4.button(
                "Update Draws",
                type="primary",
                use_container_width=True,
                disabled=is_busy,
                key=f"res_apply_draws_{cur_rev}",
            )

        need_guyot_run = has_ipd_arms and want_guyot and (not cur_guyot or not state.arm_results_guyot)
        need_guyot_clear = (not want_guyot) and (cur_guyot or bool(state.arm_results_guyot))
        need_ens_run = has_ipd_arms and want_ens and (
            (not cur_ens or not state.ensemble_results) or apply_draws
        )
        need_ens_clear = (not want_ens) and (cur_ens or bool(state.ensemble_results))

        if need_guyot_run or need_guyot_clear or need_ens_run or need_ens_clear:
            opts["compare_guyot"] = bool(want_guyot)
            opts["run_ensemble"] = bool(want_ens)
            if apply_draws or not cur_ens:
                opts["ensemble_samples"] = int(want_draws)
            st.session_state["km_opts"] = opts
            if need_guyot_run or need_ens_run:
                run_draws = int(opts.get("ensemble_samples", cur_draws))
                spin_msg = (
                    f"Running PAVA admissible ensemble ({run_draws} draws)..."
                    if need_ens_run
                    else "Running Guyot (2012) comparison..."
                )
                with st.spinner(spin_msg):
                    t_opt = time.perf_counter()
                    pipe.run_stage4(
                        state,
                        compare_guyot=bool(want_guyot),
                        run_ensemble=bool(want_ens),
                        ensemble_samples=run_draws,
                        landmark_times=opts.get("landmark_times"),
                        ref_arm_id=st.session_state.get("km_ref_arm_id"),
                    )
                    st.session_state["km_elapsed"] = time.perf_counter() - t_opt
            else:
                if need_guyot_clear:
                    state.arm_results_guyot = []
                    state.ipd_guyot = None
                if need_ens_clear:
                    state.ensemble_results = {}
                    state.ensemble_pairwise_hrs = []
            _bump_state_rev()
            st.rerun()

        if want_guyot and state.arm_results_guyot:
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

        if want_ens and state.ensemble_results:
            st.markdown("**PAVA Admissible Ensemble Uncertainty (5th / 50th / 95th Percentiles)**")
            e_rows = []
            for _aid, ens in state.ensemble_results.items():
                lbl = ens.point_estimate.arm_label
                m50 = "NR" if ens.median_p50 is None else f"{ens.median_p50:.2f}"
                m05 = "NR" if ens.median_p05 is None else f"{ens.median_p05:.2f}"
                m95 = "NR" if ens.median_p95 is None else f"{ens.median_p95:.2f}"
                e_rows.append(
                    {
                        "Arm": lbl,
                        f"Median {prob_sym}(t) p50 [p05–p95]": f"{m50} [{m05}–{m95}]",
                        "RMST p50 [p05–p95]": f"{ens.rmst_p50:.2f} [{ens.rmst_p05:.2f}–{ens.rmst_p95:.2f}]",
                        "Exact RT Match": ens.exact_risk_table_match,
                    }
                )
            st.dataframe(pd.DataFrame(e_rows), use_container_width=True, hide_index=True)

            if state.ensemble_pairwise_hrs:
                st.markdown("**PAVA Ensemble Pairwise Hazard Ratio Uncertainty**")
                ehr_rows = [
                    {
                        "Contrast (Arm vs Ref)": f"{e.comp_arm_label} vs {e.ref_arm_label}",
                        "Reference Arm": e.ref_arm_label,
                        "Ensemble Cox HR p50 [p05–p95]": (
                            f"{e.hr_p50:.2f} [{e.hr_p05:.2f}–{e.hr_p95:.2f}]"
                            if np.isfinite(e.hr_p50)
                            else "—"
                        ),
                        "log-HR SD (digitization/censoring)": (
                            f"{e.log_hr_std:.4f}" if np.isfinite(e.log_hr_std) else "—"
                        ),
                    }
                    for e in state.ensemble_pairwise_hrs
                ]
                st.dataframe(pd.DataFrame(ehr_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Offline Downloads")
        if st.session_state.get("km_cached_zip_rev") != cur_rev or "km_cached_zip_bundle" not in st.session_state:
            st.session_state["km_cached_zip_bundle"] = build_export_zip_bytes(state)
            st.session_state["km_cached_zip_rev"] = cur_rev
        zip_bytes, files_map = st.session_state["km_cached_zip_bundle"]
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
        elif "ipd_weighted.csv" in files_map:
            dl_cols[1].download_button(
                "Download ipd_weighted.csv",
                data=files_map["ipd_weighted.csv"],
                file_name=f"{stem}_ipd_weighted.csv",
                mime="text/csv",
                use_container_width=True,
            )
        elif "ipd.csv.gz" in files_map:
            dl_cols[1].download_button(
                "Download ipd.csv.gz",
                data=files_map["ipd.csv.gz"],
                file_name=f"{stem}_ipd.csv.gz",
                mime="application/gzip",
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
