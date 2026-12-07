"""Pixel-exact Python matplotlib multi-style Kaplan-Meier figure renderer (v1.5).

Renders realistic journal, NICE TA, and specialty KM figures across 9 engines
AND extracts pixel-exact:
- Plot panel, axis strips, legend swatches, risk table cells, and inset bounding boxes
- Exact major tick-spine pixel intersections (ignoring minor unlabelled ticks!)
- Per-arm clean binary curve masks (K, H, W) via identical-layout multi-pass rendering
- Nuisance clutter mask (CI bands/steps, landmark drops, median lines, extrapolations, zoomed inset, inset boxes)
- Exact censoring keypoint pixel coordinates (px_x, px_y, arm_id)
"""

from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

from kmdigitize.data_gen.degradations import apply_realistic_degradations
from kmdigitize.data_gen.py_generator.simulate_survival import SimulatedStudy, simulate_study
from kmdigitize.data_gen.py_generator.styles import (
    DISTINCT_LINESTYLES,
    LINESTYLE_NAMES,
    PlotStyleConfig,
    sample_style_config,
)
from kmdigitize.schema import (
    ArmGroundTruth,
    AxisTick,
    BBox,
    CensoringPoint,
    DegradationParams,
    LayoutBoxes,
    RiskTableGroundTruth,
    RiskTableRow,
    SampleMetadata,
    save_sample_bundle,
)


def _hex_to_rgb(color_str: str) -> tuple[int, int, int]:
    r, g, b = mcolors.to_rgb(color_str)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def _linetype_name(ls: str | tuple) -> str:
    if isinstance(ls, str):
        return ls
    for idx, candidate in enumerate(DISTINCT_LINESTYLES):
        if candidate == ls:
            return LINESTYLE_NAMES[idx]
    return "dashed"


def _bbox_mpl_to_img(bbox, img_h: int) -> BBox:
    x1 = float(bbox.x0)
    x2 = float(bbox.x1)
    y1 = float(img_h - bbox.y1)
    y2 = float(img_h - bbox.y0)
    return BBox(x1=min(x1, x2), y1=min(y1, y2), x2=max(x1, x2), y2=max(y1, y2))


def _pt_mpl_to_img(x_disp: float, y_disp: float, img_h: int) -> tuple[float, float]:
    return float(x_disp), float(img_h - y_disp)


def _canvas_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def _canvas_pdf_roundtrip(
    fig: plt.Figure,
    dpi: int,
    target_h: Optional[int] = None,
    target_w: Optional[int] = None,
) -> Optional[np.ndarray]:
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found]
        except ImportError:
            return None
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    buf.seek(0)
    doc = fitz.open(stream=buf.read(), filetype="pdf")
    try:
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    finally:
        doc.close()

    if target_h is not None and target_w is not None and arr.shape[:2] != (target_h, target_w):
        dh = arr.shape[0] - target_h
        dw = arr.shape[1] - target_w
        # Matplotlib Agg floors int(in*dpi) while PyMuPDF ceils (+1 px at right/bottom edge);
        # cropping/padding by <=2 px preserves exact 0-px top-left coordinate alignment!
        if abs(dh) <= 2 and abs(dw) <= 2:
            out = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
            ch = min(target_h, arr.shape[0])
            cw = min(target_w, arr.shape[1])
            out[:ch, :cw] = arr[:ch, :cw]
            return out
        return None
    return arr


def _fmt_int(val: int, use_commas: bool, use_spaces: bool = False) -> str:
    if use_spaces:
        return f"{val:,}".replace(",", " ")
    return f"{val:,}" if use_commas else f"{val}"


def _draw_censor_marks(
    ax: plt.Axes,
    xs: np.ndarray,
    ys: np.ndarray,
    style: str,
    color: str,
    size: float,
    linewidth: float,
) -> list:
    artists = []
    if len(xs) == 0:
        return artists

    y_span = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
    tick_h = y_span * (0.011 + 0.0022 * size)

    if style == "up":
        for x0, y0 in zip(xs, ys):
            line, = ax.plot(
                [x0, x0], [y0, y0 + tick_h],
                color=color, linewidth=max(0.7, linewidth * 0.75),
                solid_capstyle="butt", zorder=5,
            )
            artists.append(line)
    elif style == "down":
        for x0, y0 in zip(xs, ys):
            line, = ax.plot(
                [x0, x0], [y0, y0 - tick_h],
                color=color, linewidth=max(0.7, linewidth * 0.75),
                solid_capstyle="butt", zorder=5,
            )
            artists.append(line)
    elif style == "o":
        line, = ax.plot(
            xs, ys, linestyle="None", marker="o", markersize=size * 0.72,
            markerfacecolor="none", markeredgecolor=color,
            markeredgewidth=max(0.8, linewidth * 0.65), zorder=5,
        )
        artists.append(line)
    else:
        marker_map = {"|": "|", "+": "+", ".": "."}
        line, = ax.plot(
            xs, ys, linestyle="None", marker=marker_map.get(style, "|"),
            markersize=size, color=color,
            markeredgewidth=max(0.8, linewidth * 0.75), zorder=5,
        )
        artists.append(line)
    return artists


def _transform_y(surv: np.ndarray, style: PlotStyleConfig) -> np.ndarray:
    if style.is_cumhaz:
        # Exact Nelson-Aalen cumulative hazard H(t) = -ln(S(t)), rising above 1.0 up to y_max
        return np.clip(-np.log(np.clip(surv, 1e-4, 1.0)), 0.0, float(style.y_max))
    y_mult = 100.0 if style.y_scale == "percent" else 1.0
    if style.curve_type == "cuminc":
        return (1.0 - surv) * y_mult
    return surv * y_mult


def _eval_step_at(times: np.ndarray, vals: np.ndarray, t_query: float) -> float:
    idx = int(np.searchsorted(times, t_query, side="right")) - 1
    idx = max(0, min(idx, len(vals) - 1))
    return float(vals[idx])


def _render_clean_layer_mask(
    fig: plt.Figure,
    ax: plt.Axes,
    draw_fn,
    img_h: int,
    img_w: int,
) -> np.ndarray:
    fig_m = plt.figure(figsize=fig.get_size_inches(), dpi=fig.dpi, facecolor="white")
    ax_m = fig_m.add_axes(ax.get_position().bounds)
    ax_m.set_xlim(ax.get_xlim())
    ax_m.set_ylim(ax.get_ylim())
    ax_m.set_axis_off()
    ax_m.set_facecolor("white")

    draw_fn(ax_m)
    rgb = _canvas_to_rgb(fig_m)
    plt.close(fig_m)

    if rgb.shape[0] != img_h or rgb.shape[1] != img_w:
        rgb = np.asarray(
            Image.fromarray(rgb).resize((img_w, img_h), resample=Image.Resampling.NEAREST)
        )
    return (np.min(rgb, axis=2) < 245).astype(np.uint8)


def generate_python_sample(
    sample_id: str,
    rng: np.random.Generator,
    out_dir: Optional[Path] = None,
    hard_case: bool = False,
    try_pdf_roundtrip: bool = True,
    exclude_engines: Optional[set[str]] = None,
    continuous_prob: float = 0.35,
    profile: str = "default",
    force_archetype: Optional[str] = None,
) -> tuple[Image.Image, SampleMetadata, np.ndarray, np.ndarray, np.ndarray]:
    """Generate one complete v1.5 / Sprint C pixel-exact synthetic KM sample bundle."""
    study: SimulatedStudy = simulate_study(
        rng,
        hard_case=hard_case,
        profile=profile,
        force_archetype=force_archetype,
    )
    min_surv = min(float(np.min(a.survival)) for a in study.arms)
    max_cuminc = max(float(np.max(1.0 - a.survival)) for a in study.arms)
    max_n_init = max(a.n_init for a in study.arms)

    style = sample_style_config(
        rng,
        study.n_arms,
        min_surv=min_surv,
        max_cuminc=max_cuminc,
        max_n_init=max_n_init,
        hard_case=hard_case,
        exclude_engines=exclude_engines,
        continuous_prob=continuous_prob,
        profile=profile,
        force_archetype=force_archetype,
    )

    if style.font_family in ("Times New Roman", "DejaVu Serif", "Georgia"):
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = [style.font_family, "DejaVu Serif"]
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [style.font_family, "DejaVu Sans"]
    plt.rcParams["font.size"] = style.font_size

    fig = plt.figure(
        figsize=(style.fig_width_in, style.fig_height_in),
        dpi=style.dpi,
        facecolor=style.bg_color,
    )

    # Compute fixed margins cleanly so labels/tables/legends never clip or collide
    max_lbl_len = max(len(a.label) for a in study.arms)
    has_below_tbl = style.has_risk_table and style.risk_table_placement == "below"
    has_inside_sas_tbl = style.has_risk_table and style.risk_table_placement == "inside_sas"

    if has_below_tbl:
        left_m = 0.27 if (max_lbl_len > 25 or style.risk_table_space_thousands) else (0.22 if max_lbl_len > 18 else 0.17)
    elif has_inside_sas_tbl:
        left_m = 0.16
    else:
        left_m = 0.13

    if style.legend_mode == "right":
        right_m = 0.70 if max_lbl_len > 18 else 0.76
    elif style.legend_mode == "direct_floating":
        right_m = 0.86
    else:
        right_m = 0.96

    if style.inset_style == "booktabs_table":
        top_m = 0.79
    elif (style.title or style.has_colored_top_banner) and style.legend_mode == "top":
        top_m = 0.81
    elif style.title or style.has_colored_top_banner or style.legend_mode == "top" or style.horizontal_y_title:
        top_m = 0.87
    else:
        top_m = 0.94

    if has_below_tbl:
        bottom_m = 0.11 if style.risk_table_dup_xaxis else 0.05
    elif style.legend_mode == "bottom":
        bottom_m = 0.19
    elif style.rotate_x_ticks == 90:
        bottom_m = 0.16
    else:
        bottom_m = 0.13

    if has_below_tbl:
        n_tbl_rows = study.n_arms * (2 if style.risk_table_style == "stacked_nrisk_events" else 1)
        table_frac = min(0.38, 0.11 + 0.044 * n_tbl_rows)
        hspace = 0.36 if style.rotate_x_ticks > 0 else 0.30
        gs = gridspec.GridSpec(
            2, 1,
            height_ratios=[1.0 - table_frac, table_frac],
            hspace=hspace,
            left=left_m, right=right_m, top=top_m, bottom=bottom_m,
            figure=fig,
        )
        ax = fig.add_subplot(gs[0])
        ax_tbl = fig.add_subplot(gs[1])
    else:
        ax = fig.add_axes([left_m, bottom_m, right_m - left_m, top_m - bottom_m])
        ax_tbl = None

    ax.set_facecolor(style.panel_bg_color)
    span_x = study.max_time - study.start_time
    if style.risk_table_space_thousands or style.risk_table_full_grid:
        x_pad_left = study.start_time - span_x * float(rng.uniform(0.055, 0.075))
    else:
        x_pad_left = study.start_time - span_x * float(rng.uniform(0.015, 0.035))
    x_pad_right = study.max_time + span_x * (
        float(rng.uniform(0.045, 0.070)) if style.risk_table_full_grid else float(rng.uniform(0.025, 0.065))
    )
    y_span = style.y_max - style.y_min

    # If SAS inside-panel risk table, expand y_lim downward to reserve clean space above x-axis!
    if has_inside_sas_tbl:
        extra_y_bot = y_span * (0.06 + 0.052 * study.n_arms)
    else:
        extra_y_bot = 0.03 * y_span
    # Reserve clean top headroom strictly above y_max when drawing a colored top banner inside the panel
    extra_y_top = (0.16 * y_span) if style.has_colored_top_banner else (0.04 * y_span)

    y_lo_lim = style.y_min - extra_y_bot
    y_hi_lim = style.y_max + extra_y_top
    y_lim_span = max(y_hi_lim - y_lo_lim, 1e-9)
    y_min_axes = (style.y_min - y_lo_lim) / y_lim_span
    y_max_axes = (style.y_max - y_lo_lim) / y_lim_span

    ax.set_xlim(x_pad_left, x_pad_right)
    ax.set_ylim(y_lo_lim, y_hi_lim)

    # Spines: spineless ggplot2/theme_minimal/BMJ modes OR traditional spines/detached axes!
    if style.spineless_mode in ("minimal_grid", "ggplot_grey_spineless"):
        for sp in ax.spines.values():
            sp.set_visible(False)
    elif style.spineless_mode == "bmj_horizontal_grid":
        for sp_name in ("top", "right", "left"):
            ax.spines[sp_name].set_visible(False)
        if rng.random() < 0.50:
            ax.spines["bottom"].set_visible(False)
        else:
            ax.spines["bottom"].set_linewidth(0.75)
            ax.spines["bottom"].set_color("#666666")
    else:
        if not style.spine_box:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        for sp in ax.spines.values():
            sp.set_linewidth(1.4 if style.engine == "py_prism" else 0.9)
            sp.set_color("#111111")
        if style.detached_axes:
            ax.spines["left"].set_bounds(style.y_min, style.y_max)
            ax.spines["bottom"].set_bounds(study.start_time, study.max_time)

    if style.spineless_mode == "minimal_grid":
        ax.tick_params(which="major", length=0.0, width=0.0, labelsize=style.font_size * 0.88, pad=4.0)
    elif style.spineless_mode == "ggplot_grey_spineless":
        stub_len = 0.0 if rng.random() < 0.45 else 2.8
        ax.tick_params(
            which="major", direction="out", length=stub_len, width=0.65,
            color="#555555", labelsize=style.font_size * 0.88,
        )
    elif style.spineless_mode == "bmj_horizontal_grid":
        ax.tick_params(axis="y", which="major", length=0.0, width=0.0, labelsize=style.font_size * 0.88, pad=4.0)
        ax.tick_params(axis="x", which="major", length=2.5 if ax.spines["bottom"].get_visible() else 0.0, width=0.7, color="#666666", labelsize=style.font_size * 0.88)
    else:
        ax.tick_params(
            which="major",
            direction=style.tick_direction,
            length=5.0 if style.engine == "py_prism" else 3.8,
            width=1.2 if style.engine == "py_prism" else 0.85,
            labelsize=style.font_size * 0.88,
        )

    # Major X ticks (may be coarser than study.risk_times when dense_subtick_rt is active!)
    x_tick_vals = [float(t) for t in (study.x_axis_ticks if study.x_axis_ticks else study.risk_times)]
    ax.set_xticks(x_tick_vals)
    x_tick_labels: list[str] = []
    for t in x_tick_vals:
        if style.spss_leading_dot:
            s = f"{t:.2f}"
            if s == "0.00":
                s = ".00"
            x_tick_labels.append(s)
        elif abs(t - round(t)) < 1e-6:
            x_tick_labels.append(f"{int(round(t))}")
        else:
            x_tick_labels.append(f"{t:g}")
    ax.set_xticklabels(
        x_tick_labels,
        rotation=style.rotate_x_ticks,
        ha="right" if style.rotate_x_ticks == 45 else "center",
    )

    # Major Y ticks (including Nelson-Aalen cumhaz > 1.0, Stata leading dot, sparse Prism & tight cuminc!)
    if style.is_cumhaz:
        if style.y_max <= 1.25:
            y_step = 0.20
        elif y_span <= 1.55:
            y_step = 0.25
        else:
            y_step = 0.50
        y_ticks_raw = np.arange(style.y_min, style.y_max + y_step * 0.01, y_step)
        y_tick_vals = [float(round(v, 4)) for v in y_ticks_raw if v <= style.y_max + 1e-6]
    elif style.sparse_3_yticks and style.y_min == 0.0 and style.y_max in (1.0, 100.0):
        y_tick_vals = [0.0, 0.5 * style.y_max, style.y_max]
    else:
        if y_span <= 0.06:
            y_step = 0.01
        elif y_span <= 0.16:
            y_step = 0.05 if style.y_scale == "proportion" else 5.0
        elif y_span <= 0.35:
            y_step = 0.05 if y_span <= 0.25 else 0.10
        elif y_span <= 0.60:
            y_step = 0.10
        elif y_span <= 1.05:
            y_step = 0.20 if rng.random() < 0.55 else 0.25
        elif y_span <= 25.0:
            y_step = 5.0
        elif y_span <= 55.0:
            y_step = 10.0
        else:
            y_step = 20.0 if rng.random() < 0.55 else 25.0
        y_ticks_raw = np.arange(style.y_min, style.y_max + y_step * 0.01, y_step)
        if len(y_ticks_raw) < 3:
            y_ticks_raw = np.linspace(style.y_min, style.y_max, 5)
        y_tick_vals = [float(round(v, 4)) for v in y_ticks_raw if v <= style.y_max + 1e-6]

    ax.set_yticks(y_tick_vals)
    y_tick_labels = []
    use_fixed_dec = (y_span < 0.5) or (rng.random() < 0.60)
    for v in y_tick_vals:
        if style.y_scale == "percent":
            txt = f"{int(round(v))}%" if style.percent_symbol else f"{int(round(v))}"
        elif style.stata_leading_dot_y:
            if abs(v) < 1e-9:
                txt = ".00" if (use_fixed_dec and rng.random() < 0.35) else "0"
            elif abs(v - 1.0) < 1e-6:
                txt = "1.00" if (use_fixed_dec and rng.random() < 0.35) else "1"
            elif 0.0 < v < 1.0:
                raw_s = f"{v:.2f}" if use_fixed_dec else f"{v:g}"
                txt = raw_s[1:] if raw_s.startswith("0.") else raw_s
            else:
                txt = f"{v:g}"
        else:
            txt = f"{v:.2f}" if (use_fixed_dec and not style.is_cumhaz) else f"{v:g}"
            if style.decimal_comma:
                txt = txt.replace(".", ",")
        y_tick_labels.append(txt)
    ax.set_yticklabels(y_tick_labels, rotation=style.rotate_y_ticks)

    # Minor unlabelled ticks (or faint ggplot minor gridlines in spineless mode!)
    if style.spineless_mode in ("minimal_grid", "ggplot_grey_spineless"):
        ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.tick_params(which="minor", length=0.0, width=0.0)
        minor_gc = "#FFFFFF" if style.spineless_mode == "ggplot_grey_spineless" else "#EEEEEE"
        ax.grid(which="minor", linestyle="-", color=minor_gc, alpha=0.65, linewidth=0.45, zorder=0)
    elif style.minor_ticks:
        ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.tick_params(which="minor", direction=style.tick_direction, length=2.2, width=0.6)

    # Broken y-axis glyph (//)
    if style.broken_y_axis and style.spineless_mode == "none":
        d = 0.014
        kw = dict(transform=ax.transAxes, color="#111111", clip_on=False, linewidth=1.1)
        ax.plot((-d, +d), (0.04 - d, 0.04 + d), **kw)
        ax.plot((-d, +d), (0.07 - d, 0.07 + d), **kw)

    # Gridlines (nuisance)
    if style.grid_mode == "y_only":
        ax.yaxis.grid(True, linestyle="-", color=style.grid_color, alpha=style.grid_alpha, linewidth=0.80 if style.spineless_mode != "none" else 0.65, zorder=0)
    elif style.grid_mode == "both":
        g_ls = "-" if style.spineless_mode != "none" else ("--" if rng.random() < 0.5 else "-")
        g_lw = 0.90 if style.spineless_mode == "ggplot_grey_spineless" else 0.65
        ax.grid(which="major", linestyle=g_ls, color=style.grid_color, alpha=style.grid_alpha, linewidth=g_lw, zorder=0)

    # Axis titles & panel letters
    xlab_text = "Age (years)" if study.is_age_axis else f"Time ({study.time_unit})"
    if style.engine == "py_prism" and rng.random() < 0.25:
        xlab_text = ""
    ax.set_xlabel(
        xlab_text,
        fontsize=style.font_size,
        fontweight="bold" if style.engine in ("py_prism", "py_nejm") else "normal",
        loc="right" if style.engine == "py_acta_ortho" else "center",
    )

    if style.is_cumhaz:
        ylab_text = str(rng.choice(["Cumulative Hazard", "Nelson-Aalen Cumulative Hazard", "Cumulative Event Hazard"]))
    elif style.curve_type == "survival":
        ylab_text = "Survival (%)" if style.y_scale == "percent" else "Survival Probability"
        if style.engine == "py_acta_ortho":
            ylab_text = "Prosthesis survival (%)" if style.y_scale == "percent" else "Revision-free survival"
    else:
        ylab_text = "Cumulative Incidence (%)" if style.y_scale == "percent" else "Cumulative Incidence"

    if style.horizontal_y_title:
        ax.set_ylabel("")
        ax.text(
            -0.06, 1.03, ylab_text, transform=ax.transAxes,
            fontsize=style.font_size * 0.96, fontweight="bold" if rng.random() < 0.5 else "normal",
            ha="left", va="bottom",
        )
    else:
        ax.set_ylabel(
            ylab_text,
            fontsize=style.font_size,
            fontweight="bold" if style.engine in ("py_prism", "py_nejm") else "normal",
        )

    if style.title:
        title_pad = 28 if style.legend_mode == "top" else (18 if style.horizontal_y_title else 8)
        ax.set_title(style.title, fontsize=style.font_size * 1.08, pad=title_pad)

    if style.panel_letter:
        if style.panel_letter_inside:
            ax.text(
                0.04, 0.08 if not has_inside_sas_tbl else 0.28,
                style.panel_letter, transform=ax.transAxes,
                fontsize=style.font_size * 1.35, fontweight="bold", ha="left", va="bottom", zorder=7,
            )
        else:
            fig.text(
                0.025, 0.955, style.panel_letter,
                fontsize=style.font_size * 1.35, fontweight="bold", ha="left", va="top",
            )

    nuisance_draw_fns = []

    # 0. Optional vertical shaded background season/time bands (NEJM 2025 style!)
    if style.has_vertical_bands and len(x_tick_vals) >= 4:
        band_edges = [study.start_time] + [
            study.start_time + span_x * f for f in (0.25, 0.50, 0.75)
        ] + [study.max_time]
        band_col = str(rng.choice(["#E2E2E2", "#D8DEE4", "#EAEAEA"]))
        for bi in range(0, len(band_edges) - 1, 2):
            ax.axvspan(band_edges[bi], band_edges[bi + 1], color=band_col, alpha=0.45, zorder=0)
        if rng.random() < 0.65:
            for bi in range(len(band_edges) - 1):
                mid_x = 0.5 * (band_edges[bi] + band_edges[bi + 1])
                ax.text(
                    mid_x, style.y_max + 0.01 * y_span, f"Period {bi + 1}",
                    fontsize=style.font_size * 0.70, color="#444444", ha="center", va="top", zorder=1,
                )

    # 1. Confidence intervals (ribbon, outlined, heavy translucent, hatched, or dashed/tight step lines)
    hatch_pool = ["///", "\\\\\\", "...", "xxx", "///", "\\\\\\"]
    if style.has_ci:
        for arm in study.arms:
            c = style.colors[arm.arm_id]
            y_lo = _transform_y(arm.ci_lower if style.curve_type == "survival" else arm.ci_upper, style)
            y_hi = _transform_y(arm.ci_upper if style.curve_type == "survival" else arm.ci_lower, style)
            if style.ci_style in ("ribbon", "ribbon_outlined", "ribbon_heavy"):
                edge_c = c if style.ci_style == "ribbon_heavy" else "none"
                edge_lw = 0.85 if style.ci_style == "ribbon_heavy" else 0.0
                ax.fill_between(arm.times, y_lo, y_hi, step="post", color=c, alpha=style.ci_alpha, edgecolor=edge_c, linewidth=edge_lw, zorder=1)
                nuisance_draw_fns.append(
                    lambda a_m, t=arm.times, lo=y_lo, hi=y_hi: a_m.fill_between(t, lo, hi, step="post", color="black", alpha=1.0, edgecolor="none")
                )
                if style.ci_style in ("ribbon_outlined", "ribbon_heavy"):
                    ol_lw = 0.80 if style.ci_style == "ribbon_heavy" else 0.55
                    ol_al = 0.72 if style.ci_style == "ribbon_heavy" else 0.55
                    ax.step(arm.times, y_lo, where="post", color=c, linewidth=ol_lw, alpha=ol_al, zorder=2)
                    ax.step(arm.times, y_hi, where="post", color=c, linewidth=ol_lw, alpha=ol_al, zorder=2)
                    nuisance_draw_fns.append(
                        lambda a_m, t=arm.times, lo=y_lo, hi=y_hi, lw=ol_lw: (
                            a_m.step(t, lo, where="post", color="black", linewidth=lw),
                            a_m.step(t, hi, where="post", color="black", linewidth=lw),
                        )
                    )
            elif style.ci_style == "ribbon_hatched":
                hp = hatch_pool[arm.arm_id % len(hatch_pool)]
                ax.fill_between(
                    arm.times, y_lo, y_hi, step="post",
                    facecolor=c, alpha=style.ci_alpha, edgecolor=c, hatch=hp, linewidth=0.55, zorder=1,
                )
                nuisance_draw_fns.append(
                    lambda a_m, t=arm.times, lo=y_lo, hi=y_hi: a_m.fill_between(t, lo, hi, step="post", color="black", alpha=1.0, edgecolor="none")
                )
            elif style.ci_style == "step_tight":
                lw_ci = max(0.75, style.linewidths[arm.arm_id] * 0.78)
                ls_ci = (0, (2.2, 1.8)) if arm.arm_id % 2 == 0 else (0, (1.2, 1.4))
                ax.step(arm.times, y_lo, where="post", color=c, linestyle=ls_ci, linewidth=lw_ci, alpha=0.88, zorder=2)
                ax.step(arm.times, y_hi, where="post", color=c, linestyle=ls_ci, linewidth=lw_ci, alpha=0.88, zorder=2)
                nuisance_draw_fns.append(
                    lambda a_m, t=arm.times, lo=y_lo, hi=y_hi, lw=lw_ci, ls=ls_ci: (
                        a_m.step(t, lo, where="post", color="black", linestyle=ls, linewidth=lw),
                        a_m.step(t, hi, where="post", color="black", linestyle=ls, linewidth=lw),
                    )
                )
            else:
                lw_ci = max(0.65, style.linewidths[arm.arm_id] * 0.62)
                ax.step(arm.times, y_lo, where="post", color=c, linestyle=(0, (4, 3)), linewidth=lw_ci, alpha=0.75, zorder=2)
                ax.step(arm.times, y_hi, where="post", color=c, linestyle=(0, (4, 3)), linewidth=lw_ci, alpha=0.75, zorder=2)
                nuisance_draw_fns.append(
                    lambda a_m, t=arm.times, lo=y_lo, hi=y_hi, lw=lw_ci: (
                        a_m.step(t, lo, where="post", color="black", linestyle=(0, (4, 3)), linewidth=lw),
                        a_m.step(t, hi, where="post", color="black", linestyle=(0, (4, 3)), linewidth=lw),
                    )
                )

    # 2. Vertical landmark drop lines + optional horizontal Y-axis guides + touching percentage callouts
    if style.has_landmark_drops and style.curve_type == "survival":
        lm_fracs = [0.25, 0.50, 0.75] if (style.arm_colored_ref_lines and rng.random() < 0.45) else ([0.30, 0.60] if rng.random() < 0.65 else [0.50])
        for lf in lm_fracs:
            t_lm = study.start_time + span_x * lf
            nearest_t = min(x_tick_vals, key=lambda xt: abs(xt - t_lm))
            if study.start_time < nearest_t < study.max_time:
                t_lm = nearest_t
            arm_ys_at_lm = [_eval_step_at(a.times, _transform_y(a.survival, style), t_lm) for a in study.arms]
            top_y = max(arm_ys_at_lm)
            lm_col = style.colors[0] if (style.arm_colored_ref_lines and rng.random() < 0.45) else "#333333"
            lm_ls = str(rng.choice(["--", ":", "-."])) if style.arm_colored_ref_lines else "--"
            lm_lw = float(rng.uniform(0.85, 1.30)) if style.arm_colored_ref_lines else 0.9
            ax.plot([t_lm, t_lm], [style.y_min, top_y], color=lm_col, linestyle=lm_ls, linewidth=lm_lw, zorder=2)
            nuisance_draw_fns.append(
                lambda a_m, tl=t_lm, ym=style.y_min, ty=top_y, lw=lm_lw: a_m.plot([tl, tl], [ym, ty], color="black", linestyle="-", linewidth=max(1.2, lw))
            )
            if style.arm_colored_ref_lines and rng.random() < 0.50:
                for a_idx in range(min(2, study.n_arms)):
                    val_y = arm_ys_at_lm[a_idx]
                    hcol = style.colors[a_idx]
                    ax.plot([study.start_time, t_lm], [val_y, val_y], color=hcol, linestyle=lm_ls, linewidth=lm_lw * 0.9, alpha=0.85, zorder=2)
                    nuisance_draw_fns.append(
                        lambda a_m, st=study.start_time, tl=t_lm, vy=val_y, lw=lm_lw: a_m.plot([st, tl], [vy, vy], color="black", linestyle="-", linewidth=max(1.2, lw))
                    )
            for a_idx in range(min(2, study.n_arms)):
                val_y = arm_ys_at_lm[a_idx]
                lbl_s = f"{val_y:.1f}" if style.y_scale == "percent" else f"{val_y:.2f}"
                dy = y_span * (0.03 if a_idx == 0 else -0.055)
                dx = span_x * (0.015 if a_idx == 0 else -0.075)
                ax.text(
                    t_lm + dx,
                    np.clip(val_y + dy, style.y_min + 0.04 * y_span, style.y_max - 0.03 * y_span),
                    lbl_s,
                    fontsize=style.font_size * 0.78,
                    color=style.colors[a_idx],
                    fontweight="bold",
                    zorder=6,
                )

    # 3. Median survival lines (dark or arm-colored dashed/dotted/solid axis-touching guides!) & 50% ref line
    if style.has_median_lines and style.curve_type == "survival":
        y_half = 50.0 if style.y_scale == "percent" else 0.5
        if style.y_min < y_half < style.y_max:
            med_ls = str(rng.choice(["--", ":", "-"])) if style.arm_colored_ref_lines else "--"
            med_lw = float(rng.uniform(0.85, 1.35)) if style.arm_colored_ref_lines else 0.8
            for arm in study.arms:
                if arm.median_true is not None and study.start_time < arm.median_true <= study.max_time:
                    m_col = style.colors[arm.arm_id] if style.arm_colored_ref_lines else "#555555"
                    if "h" in style.median_mode:
                        ax.plot([study.start_time, arm.median_true], [y_half, y_half], color=m_col, linestyle=med_ls, linewidth=med_lw, zorder=2)
                        nuisance_draw_fns.append(
                            lambda a_m, st=study.start_time, mt=arm.median_true, yh=y_half, lw=med_lw: a_m.plot([st, mt], [yh, yh], color="black", linestyle="-", linewidth=max(1.2, lw))
                        )
                    if "v" in style.median_mode:
                        ax.plot([arm.median_true, arm.median_true], [style.y_min, y_half], color=m_col, linestyle=med_ls, linewidth=med_lw, zorder=2)
                        nuisance_draw_fns.append(
                            lambda a_m, mt=arm.median_true, ym=style.y_min, yh=y_half, lw=med_lw: a_m.plot([mt, mt], [ym, yh], color="black", linestyle="-", linewidth=max(1.2, lw))
                        )
    elif style.has_full_h50_ref and style.curve_type == "survival":
        y_half = 50.0 if style.y_scale == "percent" else 0.5
        if style.y_min < y_half < style.y_max:
            ref_col = str(rng.choice(["#C62828", "#666666", "#888888"]))
            ref_ls = ":" if rng.random() < 0.65 else "--"
            ax.axhline(y_half, color=ref_col, linestyle=ref_ls, linewidth=1.0, alpha=0.85, zorder=2)
            nuisance_draw_fns.append(
                lambda a_m, yh=y_half: a_m.axhline(yh, color="black", linestyle="-", linewidth=1.4)
            )

    # 4. Smooth parametric extrapolation overlay (NICE HTA nuisance!)
    if style.has_extrapolation:
        t_ext = np.linspace(study.start_time, study.max_time, 120)
        for arm in study.arms[:2]:
            s_end = max(float(arm.survival[-1]), 0.12)
            lam = -np.log(s_end) / max(float(arm.times[-1] - study.start_time), 1e-3)
            s_ext = np.exp(-lam * (t_ext - study.start_time))
            y_ext = _transform_y(s_ext, style)
            ax.plot(t_ext, y_ext, color="#444444", linestyle="-.", linewidth=0.9, alpha=0.78, zorder=2)
            nuisance_draw_fns.append(lambda a_m, te=t_ext, ye=y_ext: a_m.plot(te, ye, color="black", linestyle="-.", linewidth=0.9))

    # 5. MAIN KM STEP CURVES & PER-ARM CENSORING MARKS
    legend_handles = []
    vintage_markers = ["o", "^", "s", "D", "v", "P"]
    for arm in study.arms:
        y_vals = _transform_y(arm.survival, style)
        c = style.colors[arm.arm_id]
        ls = style.linestyles[arm.arm_id]
        lw = style.linewidths[arm.arm_id]
        ax.step(
            arm.times, y_vals, where="post",
            color=c, linestyle=ls, linewidth=lw, zorder=4,
        )
        # Vintage 1990s monochrome geometric data markers placed at evenly spaced intervals along curve
        arm_data_marker = None
        if style.curve_data_markers:
            arm_data_marker = vintage_markers[arm.arm_id % len(vintage_markers)]
            m_fill = "white" if (arm.arm_id % 2 == 1) else c
            n_pts_m = int(rng.integers(5, 9))
            t_max_a = float(arm.times[-1])
            t_grid_m = np.linspace(study.start_time + 0.08 * (t_max_a - study.start_time), t_max_a, n_pts_m)
            y_grid_m = np.array([_eval_step_at(arm.times, y_vals, float(tm)) for tm in t_grid_m], dtype=np.float64)
            ax.plot(
                t_grid_m, y_grid_m, linestyle="None", marker=arm_data_marker,
                markersize=float(rng.uniform(4.2, 5.8)),
                markerfacecolor=m_fill, markeredgecolor=c, markeredgewidth=0.9, zorder=5,
            )

        c_style = style.censor_styles[arm.arm_id]
        # Build legend handle (with optional marker inside swatch like ggsurvplot/Prism/vintage!)
        marker_in_leg = arm_data_marker
        if marker_in_leg is None and style.legend_swatch_with_marker:
            marker_in_leg = "+" if c_style in ("+", "|", "up", "down") else ("o" if c_style == "o" else None)
        leg_lbl = (
            textwrap.fill(arm.label, width=18, max_lines=2, placeholder="...")
            if style.legend_mode == "right"
            else arm.label
        )
        handle = mlines.Line2D(
            [], [], color=c, linestyle=ls, linewidth=lw,
            marker=marker_in_leg, markersize=5.0,
            markerfacecolor=("white" if (arm_data_marker and arm.arm_id % 2 == 1) else ("none" if not arm_data_marker else c)),
            label=leg_lbl,
        )
        legend_handles.append(handle)

        if style.censor_drawn:
            cens_idx = np.where(arm.n_censor > 0)[0]
            if len(cens_idx) > 0:
                c_col = "#000000" if style.censor_black else c
                _draw_censor_marks(
                    ax,
                    arm.times[cens_idx],
                    y_vals[cens_idx],
                    style=c_style,
                    color=c_col,
                    size=style.censor_size,
                    linewidth=lw,
                )

    # Optional SPSS "+ Censored" extra legend entries (must NOT inflate arm count!)
    extra_leg_handles = list(legend_handles)
    if style.legend_include_spss_censored_rows and style.legend_mode in ("inside", "right", "top", "bottom"):
        for arm in study.arms:
            extra_leg_handles.append(
                mlines.Line2D(
                    [], [], color=style.colors[arm.arm_id], linestyle="None",
                    marker="+", markersize=6.0, label=f"{arm.label}-censored",
                )
            )

    # 6. Optional NEJM Zoomed Inset Sub-Plot (nuisance box inside main cuminc panel!)
    inset_artists = []
    zoom_inset_ax = None
    if style.has_zoomed_inset and style.curve_type == "cuminc":
        zoom_inset_ax = ax.inset_axes([0.16, 0.28, 0.74, 0.66])
        zoom_inset_ax.set_facecolor("white")
        zoom_cap = max(0.08, min(0.25, max_cuminc * 1.45)) * (100.0 if style.y_scale == "percent" else 1.0)
        zoom_inset_ax.set_xlim(study.start_time, study.max_time)
        zoom_inset_ax.set_ylim(0.0, zoom_cap)
        zoom_inset_ax.spines["top"].set_visible(False)
        zoom_inset_ax.spines["right"].set_visible(False)
        zoom_inset_ax.tick_params(labelsize=style.font_size * 0.72)
        for arm in study.arms:
            yv = _transform_y(arm.survival, style)
            zoom_inset_ax.step(arm.times, yv, where="post", color=style.colors[arm.arm_id], linewidth=style.linewidths[arm.arm_id] * 0.9)
            zoom_inset_ax.text(
                float(arm.times[-1]) + span_x * 0.015, float(yv[-1]), arm.label,
                fontsize=style.font_size * 0.72, color="#111111", va="center", ha="left",
            )
        # Mask out the whole zoomed inset region in nuisance_mask!
        nuisance_draw_fns.append(
            lambda a_m: a_m.add_patch(
                plt.Rectangle((0.14, 0.24), 0.80, 0.72, transform=a_m.transAxes, facecolor="black", edgecolor="none")
            )
        )

    # 7. Legends & Swatch-Free Labelling Modes
    legend_obj = None
    direct_label_artists = []
    inside_leg_corner: Optional[str] = None
    if style.legend_mode == "inside":
        loc = "upper right" if (style.curve_type == "survival" and style.inset_style != "booktabs_table") else (
            "lower left" if style.curve_type == "survival" else "upper left"
        )
        inside_leg_corner = loc.replace(" ", "_")
        leg_kwargs: dict = dict(
            handles=extra_leg_handles,
            loc=loc,
            frameon=style.legend_frame,
            fontsize=style.font_size * 0.84,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#888888",
        )
        if style.has_colored_top_banner and loc.startswith("upper"):
            leg_kwargs["bbox_to_anchor"] = (0.99 if "right" in loc else 0.01, max(0.55, y_max_axes - 0.01))
        legend_obj = ax.legend(**leg_kwargs)
    elif style.legend_mode == "top":
        legend_obj = ax.legend(
            handles=extra_leg_handles, loc="lower center",
            bbox_to_anchor=(0.5, 1.01), ncol=min(len(extra_leg_handles), 3),
            frameon=False, fontsize=style.font_size * 0.84,
        )
    elif style.legend_mode == "right":
        legend_obj = ax.legend(
            handles=extra_leg_handles, loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=style.legend_frame, fontsize=style.font_size * 0.82,
        )
    elif style.legend_mode == "bottom":
        legend_obj = ax.legend(
            handles=extra_leg_handles, loc="upper center",
            bbox_to_anchor=(0.5, -0.18), ncol=min(len(extra_leg_handles), 3),
            frameon=False, fontsize=style.font_size * 0.84,
        )
    elif style.legend_mode == "direct_floating" and not style.has_zoomed_inset:
        # CheckMate 816 / NEJM plain floating text near right endpoints (NO arrows!)
        for arm in study.arms:
            y_vals = _transform_y(arm.survival, style)
            tx = float(arm.times[-1])
            ty = float(y_vals[-1])
            txt_col = style.colors[arm.arm_id] if (style.engine != "py_monochrome" and rng.random() < 0.70) else "#111111"
            t_lbl = ax.text(
                min(x_pad_right - span_x * 0.01, tx + span_x * 0.015),
                np.clip(ty, style.y_min + 0.04 * y_span, style.y_max - 0.04 * y_span),
                textwrap.fill(arm.label, width=16),
                fontsize=style.font_size * 0.80, color=txt_col, va="center", ha="left", zorder=6,
            )
            direct_label_artists.append(t_lbl)
    elif style.legend_mode == "direct_arrow":
        for arm in study.arms:
            y_vals = _transform_y(arm.survival, style)
            idx_pt = min(len(arm.times) - 1, max(1, int(len(arm.times) * float(rng.uniform(0.55, 0.88)))))
            tx, ty = float(arm.times[idx_pt]), float(y_vals[idx_pt])
            dy = y_span * (0.09 if arm.arm_id % 2 == 0 else -0.09)
            ann = ax.annotate(
                arm.label, xy=(tx, ty),
                xytext=(min(study.max_time - span_x * 0.15, tx + span_x * 0.08), np.clip(ty + dy, style.y_min + 0.06 * y_span, style.y_max - 0.06 * y_span)),
                fontsize=style.font_size * 0.82, color=style.colors[arm.arm_id],
                arrowprops=dict(arrowstyle="->", color=style.colors[arm.arm_id], lw=0.8),
                zorder=6,
            )
            direct_label_artists.append(ann)
    elif style.legend_mode == "colored_text_only":
        # Neoplasia / Acta Orthop style: stacked coloured text lines with NO swatches!
        y0_ax = 0.28 if (style.curve_type == "survival" and not has_inside_sas_tbl) else 0.88
        step_ax = 0.065 if style.curve_type == "survival" else -0.065
        for idx, arm in enumerate(study.arms):
            t_art = ax.text(
                0.04, np.clip(y0_ax - idx * abs(step_ax), 0.18 if has_inside_sas_tbl else 0.05, 0.94),
                f"{arm.label} (n={arm.n_init})" if rng.random() < 0.5 else arm.label,
                transform=ax.transAxes, fontsize=style.font_size * 0.82, fontweight="bold",
                color=style.colors[arm.arm_id], va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85), zorder=7,
            )
            direct_label_artists.append(t_art)
    elif style.legend_mode == "text_linetype_only":
        # RMD Open SAS monochrome style: "Solid line = RA\nDashed line = PsA"
        lines_txt = []
        for idx, arm in enumerate(study.arms):
            ls_name = _linetype_name(style.linestyles[idx]).capitalize()
            lines_txt.append(f"{ls_name} line = {arm.label}")
        t_art = ax.text(
            0.96, 0.94, "\n".join(lines_txt), transform=ax.transAxes,
            fontsize=style.font_size * 0.82, fontweight="bold", color="#111111",
            va="top", ha="right", zorder=7,
        )
        direct_label_artists.append(t_art)

    # 8. Inset HR text OR CheckMate-816 Booktabs Summary Table
    if style.has_inset_box:
        hr = float(np.exp(rng.normal(-0.25, 0.35)))
        hr_lo = hr * float(rng.uniform(0.72, 0.88))
        hr_hi = hr * float(rng.uniform(1.12, 1.38))
        pval = float(rng.beta(1, 10))
        p_str = "P < 0.001" if pval < 0.001 else f"P = {pval:.3f}"

        if style.inset_style == "booktabs_table":
            # Crisp top-right booktabs clinical summary table above the plot!
            a0, a1 = study.arms[0], study.arms[1]
            m0 = f"{a0.median_true:.1f}" if a0.median_true is not None else "NR"
            m1 = f"{a1.median_true:.1f}" if a1.median_true is not None else "NR"
            tbl_txt = (
                f"                 {a0.label[:12]:>12s}  {a1.label[:12]:>12s}\n"
                f"Median (95% CI)  {m0:>12s}  {m1:>12s}\n"
                f"HR (95% CI)         {hr:.2f} ({hr_lo:.2f}–{hr_hi:.2f})   {p_str}"
            )
            t_art = fig.text(
                right_m - 0.01, 0.965, tbl_txt,
                family="monospace", fontsize=style.font_size * 0.72,
                va="top", ha="right",
                bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor="#444444", lw=0.6),
            )
            inset_artists.append(t_art)
        else:
            if study.n_arms >= 2 and rng.random() < 0.65:
                box_txt = f"Hazard ratio, {hr:.2f}\n(95% CI, {hr_lo:.2f}–{hr_hi:.2f})\n{p_str}"
            else:
                box_txt = f"Log-rank {p_str}"

            if style.inset_overlaps_curve:
                ix = float(rng.uniform(0.28, 0.56))
                iy = float(rng.uniform(0.38, 0.66))
            else:
                iy_base = 0.25 if has_inside_sas_tbl else 0.08
                ix = float(rng.uniform(0.05, 0.14)) if style.curve_type == "survival" else float(rng.uniform(0.52, 0.66))
                iy = float(rng.uniform(iy_base, iy_base + 0.14))

            bbox_props = (
                dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#666666", alpha=0.92, lw=0.7)
                if rng.random() < 0.60
                else None
            )
            t_art = ax.text(
                ix, iy, box_txt, transform=ax.transAxes,
                fontsize=style.font_size * 0.80, va="bottom", ha="left",
                bbox=bbox_props, zorder=7,
            )
            inset_artists.append(t_art)

    # 8b. Sprint C Bold In-Panel Negative Distractors (explicitly supervised in nuisance_mask + inset_boxes!)
    # (a) Embedded clinical HR / median / landmark summary table WITH horizontal rules INSIDE the plot panel!
    banner_artist_pairs: list[tuple] = []
    callout_nuisance_artists: list = []
    if style.has_in_panel_summary_table and study.n_arms >= 2:
        hr_t = float(np.exp(rng.normal(-0.22, 0.30)))
        hr_lo_t = hr_t * float(rng.uniform(0.74, 0.88))
        hr_hi_t = hr_t * float(rng.uniform(1.12, 1.36))
        tw = 0.44
        n_rows_t = min(3, study.n_arms)
        th = 0.068 * (n_rows_t + 2)
        safe_y_bot = float(max(0.04, y_min_axes + (0.04 if has_inside_sas_tbl else 0.02)))
        safe_y_top = float(min(0.96, (y_max_axes - 0.02) if style.has_colored_top_banner else 0.96))
        if safe_y_top - safe_y_bot < th + 0.02:
            th = max(0.18, safe_y_top - safe_y_bot - 0.02)

        # Evaluate all 4 corners dynamically and pick the emptiest corner so opaque tables never bury curves!
        pref_order = (
            ("upper_right", "lower_left", "lower_right", "upper_left")
            if style.curve_type == "survival"
            else ("upper_left", "lower_right", "upper_right", "lower_left")
        )
        corner_coords = {
            "upper_right": (0.97 - tw, safe_y_top - th),
            "lower_left": (0.03, safe_y_bot),
            "lower_right": (0.97 - tw, safe_y_bot),
            "upper_left": (0.03, safe_y_top - th),
        }
        x_lim_span = max(x_pad_right - x_pad_left, 1e-9)
        best_corner = None
        best_score = (10**9, 10**9)
        for rank_i, cname in enumerate(pref_order):
            if cname == inside_leg_corner:
                continue
            cx0, cy0 = corner_coords[cname]
            t_lo = x_pad_left + cx0 * x_lim_span
            t_hi = x_pad_left + (cx0 + tw) * x_lim_span
            t_probe = np.linspace(max(study.start_time, t_lo), min(study.max_time, t_hi), 25)
            hits = 0
            for arm_chk in study.arms:
                yv_chk = _transform_y(arm_chk.survival, style)
                for tp in t_probe:
                    yp_data = _eval_step_at(arm_chk.times, yv_chk, float(tp))
                    yp_ax = (yp_data - y_lo_lim) / y_lim_span
                    if (cy0 - 0.02) <= yp_ax <= (cy0 + th + 0.02):
                        hits += 1
            cand_score = (hits, rank_i)
            if cand_score < best_score:
                best_score = cand_score
                best_corner = (cx0, cy0)

        assert best_corner is not None
        tx0, ty0 = best_corner
        tx0 = float(np.clip(tx0, 0.02, 0.98 - tw))
        ty1 = float(min(safe_y_top, ty0 + th))
        ty0 = float(max(safe_y_bot, ty1 - th))
        # Outer white panel + shaded header + dark/colored horizontal booktabs divider rules!
        bg_rect = plt.Rectangle(
            (tx0, ty0), tw, ty1 - ty0, transform=ax.transAxes,
            facecolor="white", edgecolor="#333333", linewidth=0.8, alpha=0.95, zorder=7,
        )
        ax.add_patch(bg_rect)
        inset_artists.append(bg_rect)
        hdr_h = (ty1 - ty0) / float(n_rows_t + 2)
        hdr_col = str(rng.choice(["#E8EEF5", "#EFEFEF", "#DCE6F2"]))
        ax.add_patch(
            plt.Rectangle(
                (tx0, ty1 - hdr_h), tw, hdr_h, transform=ax.transAxes,
                facecolor=hdr_col, edgecolor="none", zorder=7.1,
            )
        )
        rule_col = style.colors[0] if rng.random() < 0.35 else "#222222"
        # Top, under-header, and bottom horizontal rules (classic source of false flat arms!)
        for ry_rule in (ty1, ty1 - hdr_h, ty0 + hdr_h, ty0):
            ax.plot(
                [tx0, tx0 + tw], [ry_rule, ry_rule], transform=ax.transAxes,
                color=rule_col, linewidth=1.1, zorder=7.3,
            )
        tbl_in_fs = style.font_size * 0.49
        ax.text(
            tx0 + 0.02, ty1 - 0.5 * hdr_h, "Arm         Med  Mid",
            transform=ax.transAxes, family="monospace", fontsize=tbl_in_fs,
            fontweight="bold", color="#111111", va="center", ha="left", clip_on=True, zorder=7.4,
        )
        for ri_t in range(n_rows_t):
            arm_t = study.arms[ri_t]
            ry_c = ty1 - (ri_t + 1.5) * hdr_h
            # Small colored swatch rule inside the embedded table
            ax.plot(
                [tx0 + 0.015, tx0 + 0.048], [ry_c, ry_c], transform=ax.transAxes,
                color=style.colors[arm_t.arm_id], linestyle=style.linestyles[arm_t.arm_id],
                linewidth=1.5, zorder=7.4,
            )
            med_s = f"{arm_t.median_true:.1f}" if arm_t.median_true is not None else "NR"
            lm_v = _eval_step_at(arm_t.times, arm_t.survival, study.start_time + 0.5 * span_x) * 100.0
            ax.text(
                tx0 + 0.058, ry_c, f"{arm_t.label[:9]:<9s} {med_s:>4s} {lm_v:3.0f}%",
                transform=ax.transAxes, family="monospace", fontsize=tbl_in_fs,
                color="#111111", va="center", ha="left", clip_on=True, zorder=7.4,
            )
        ax.text(
            tx0 + 0.02, ty0 + 0.5 * hdr_h,
            f"HR {hr_t:.2f} (95% CI {hr_lo_t:.2f}–{hr_hi_t:.2f})",
            transform=ax.transAxes, fontsize=tbl_in_fs * 1.02, fontweight="bold",
            color="#111111", va="center", ha="left", clip_on=True, zorder=7.4,
        )
        # Mask the entire embedded table & rules strictly into nuisance_mask!
        nuisance_draw_fns.append(
            lambda a_m, x0=tx0, y0=ty0, w0=tw, h0=(ty1 - ty0): a_m.add_patch(
                plt.Rectangle((x0, y0), w0, h0, transform=a_m.transAxes, facecolor="black", edgecolor="black", linewidth=1.5)
            )
        )

    # (b) Bold colored top banner / subgroup header strictly ABOVE y_max inside top headroom of panel!
    if style.has_colored_top_banner:
        if style.is_cumhaz:
            banner_pool = [
                "Cumulative Hazard — Intention-to-Treat Cohort",
                "Nelson-Aalen Analysis: Primary Endpoint",
                "Subgroup Analysis: High-Risk Population",
            ]
        elif style.curve_type == "cuminc":
            banner_pool = [
                "Cumulative Incidence — Primary Endpoint",
                "Subgroup Analysis: High-Risk Cohort",
                "Kaplan-Meier Failure Analysis (ITT)",
            ]
        else:
            banner_pool = [
                "Overall Survival — PD-L1 TC3 or IC3 Population",
                "Progression-Free Survival (Intention-to-Treat)",
                "Subgroup Analysis: Non-Squamous Histology",
                "Primary Endpoint: Event-Free Survival",
                "Kaplan-Meier Analysis — High-Risk Cohort",
            ]
        banner_txt = str(rng.choice(banner_pool))
        b_col = style.colors[int(rng.integers(0, len(style.colors)))] if rng.random() < 0.70 else "#1B365D"
        # Place bar and text strictly in the reserved headroom [y_max_axes + 0.02, 0.99] so:
        # 1) survival curves at S(t)=1.0 are NEVER overwritten,
        # 2) nuisance_mask stays 100% disjoint from arm_masks, and
        # 3) text never spills above y_axes=1.0 into horizontal_y_title!
        bar_y = float(min(0.915, y_max_axes + 0.024))
        b_y = float(min(0.985, bar_y + 0.014))
        bar_line, = ax.plot(
            [0.02, 0.98], [bar_y, bar_y], transform=ax.transAxes,
            color=b_col, linewidth=float(rng.uniform(1.5, 2.6)), alpha=0.90, zorder=7.2,
        )
        b_art = ax.text(
            0.03, b_y, banner_txt, transform=ax.transAxes,
            fontsize=style.font_size * 0.84, fontweight="bold", color=b_col,
            va="bottom", ha="left", clip_on=True, zorder=7.3,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.82),
        )
        banner_artist_pairs.append((b_art, bar_line))
        nuis_y0 = float(min(0.96, y_max_axes + 0.014))
        nuis_h = float(max(0.02, 0.995 - nuis_y0))
        nuisance_draw_fns.append(
            lambda a_m, ny0=nuis_y0, nh=nuis_h: a_m.add_patch(
                plt.Rectangle((0.01, ny0), 0.98, nh, transform=a_m.transAxes, facecolor="black", edgecolor="none")
            )
        )

    # (c) Floating callout box + arrow pointing to inter-arm separation gap
    if style.has_panel_callout_arrows and study.n_arms >= 2:
        t_call = study.start_time + span_x * float(rng.uniform(0.40, 0.72))
        y0_c = _eval_step_at(study.arms[0].times, _transform_y(study.arms[0].survival, style), t_call)
        y1_c = _eval_step_at(study.arms[1].times, _transform_y(study.arms[1].survival, style), t_call)
        y_mid_c = 0.5 * (y0_c + y1_c)
        if style.is_cumhaz:
            call_txt = f"ΔH = {abs(y0_c - y1_c):.2f}" if rng.random() < 0.55 else "Log-rank P = 0.004"
        else:
            diff_pct = abs(y0_c - y1_c) * (1.0 if style.y_scale == "percent" else 100.0)
            call_txt = f"Δ = {diff_pct:.1f}%" if rng.random() < 0.55 else "Log-rank P = 0.004"
        tx_c = float(np.clip(t_call + span_x * (0.14 if t_call < study.start_time + 0.55 * span_x else -0.22), study.start_time + 0.05 * span_x, study.max_time - 0.12 * span_x))
        ty_c = float(np.clip(y_mid_c + y_span * (0.14 if y_mid_c < style.y_min + 0.65 * y_span else -0.14), style.y_min + 0.12 * y_span, style.y_max - 0.12 * y_span))
        c_ann = ax.annotate(
            call_txt, xy=(t_call, y_mid_c), xytext=(tx_c, ty_c),
            fontsize=style.font_size * 0.76, fontweight="bold", color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFDE7", edgecolor="#555555", lw=0.7),
            arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
            zorder=7.2,
        )
        inset_artists.append(c_ann)
        callout_nuisance_artists.append(c_ann)
        nuisance_draw_fns.append(
            lambda a_m, tc=t_call, ym=y_mid_c, x2=tx_c, y2=ty_c: a_m.plot([tc, x2], [ym, y2], color="black", linewidth=2.5)
        )

    # 9. Risk Table (Below X-axis OR SAS Inside-Panel!)
    risk_cell_artists: dict[int, list] = {}
    risk_label_artists: dict[int, object] = {}
    risk_cell_texts: dict[int, list[str]] = {}
    risk_extra_artists: list = []

    if has_inside_sas_tbl:
        # SAS PROC LIFETEST / NEJM inside-panel style: counts INSIDE bottom of plot!
        row_step = (extra_y_bot * 0.84) / max(study.n_arms, 1)
        if style.risk_table_label_mode == "none_colored":
            hdr_art = ax.text(
                study.start_time, style.y_min - row_step * 0.02, "Numbers at risk",
                fontsize=style.font_size * 0.74, fontweight="bold", color="#111111",
                va="bottom", ha="left", zorder=7,
            )
            risk_extra_artists.append(hdr_art)
        for idx, arm in enumerate(study.arms):
            row_y = style.y_min - row_step * (idx + 0.65)
            if style.risk_table_label_mode == "text":
                lbl_art = ax.text(
                    x_pad_left - span_x * 0.02, row_y, arm.label[:18],
                    fontsize=style.font_size * 0.74, color="#111111",
                    va="center", ha="right", clip_on=False, zorder=7,
                )
                risk_label_artists[arm.arm_id] = lbl_art
            num_col = style.colors[arm.arm_id] if style.risk_table_colored_numbers else "#111111"
            row_arts, row_txts = [], []
            for j, rt in enumerate(study.risk_times):
                txt = _fmt_int(
                    study.risk_counts[arm.arm_id][j],
                    style.risk_table_comma_thousands,
                    style.risk_table_space_thousands,
                )
                ca = ax.text(
                    rt, row_y, txt, fontsize=style.font_size * 0.72,
                    color=num_col, va="center", ha="center", zorder=7,
                )
                row_arts.append(ca)
                row_txts.append(txt)
            risk_cell_artists[arm.arm_id] = row_arts
            risk_cell_texts[arm.arm_id] = row_txts

    elif has_below_tbl and ax_tbl is not None:
        is_stacked = style.risk_table_style == "stacked_nrisk_events"
        is_excel = style.risk_table_style == "excel_blue_shaded"
        is_interleaved = style.risk_table_style == "interleaved_events"
        total_rows = study.n_arms * (2 if is_stacked else 1) + (1 if is_stacked else 0)
        ax_tbl.set_xlim(ax.get_xlim())
        ax_tbl.set_ylim(-0.7, total_rows + 0.45)
        ax_tbl.set_facecolor(style.bg_color)

        if style.risk_table_dup_xaxis:
            # ggsurvplot duplicate x-axis below risk table (#46, #64, #66) — intentionally NOT in x_ticks_meta!
            for sp_name in ("top", "right", "left"):
                ax_tbl.spines[sp_name].set_visible(False)
            ax_tbl.spines["bottom"].set_linewidth(0.85)
            ax_tbl.spines["bottom"].set_color("#111111")
            ax_tbl.set_yticks([])
            ax_tbl.set_xticks(x_tick_vals)
            ax_tbl.set_xticklabels(x_tick_labels, fontsize=style.font_size * 0.80)
            ax_tbl.tick_params(axis="x", which="major", direction="out", length=3.0, width=0.8)
            if xlab_text:
                ax_tbl.set_xlabel(xlab_text, fontsize=style.font_size * 0.84)
        else:
            ax_tbl.set_axis_off()

        if not is_excel:
            header = (
                "No. at Risk"
                if style.risk_table_style in ("absolute", "stacked_nrisk_events")
                else (
                    "Number at risk (events)"
                    if style.risk_table_style in ("nrisk_cumevents", "interleaved_events")
                    else "No. at Risk (Censored)"
                )
            )
            hdr_y = -0.60 if style.risk_table_header_bottom else (total_rows + 0.08)
            hdr_art = ax_tbl.text(
                x_pad_left, hdr_y, header,
                fontsize=style.font_size * 0.82, fontweight="bold",
                va="top" if style.risk_table_header_bottom else "bottom", ha="left",
            )
            risk_extra_artists.append(hdr_art)

        if style.risk_table_bordered:
            ax_tbl.axhline(total_rows - 0.08, color="#333333", linewidth=0.7)
            ax_tbl.axhline(-0.45, color="#333333", linewidth=0.7)
        elif style.risk_table_full_grid:
            # Boxed full-grid Word/Excel risk table (#53, #59)
            for gy in range(total_rows + 1):
                ax_tbl.axhline(gy - 0.5, color="#444444", linewidth=0.6)
            col_mids = [x_pad_left] + [
                0.5 * (study.risk_times[j] + study.risk_times[j + 1])
                for j in range(len(study.risk_times) - 1)
            ] + [x_pad_right]
            for gx in col_mids:
                ax_tbl.plot([gx, gx], [-0.5, total_rows - 0.5], color="#444444", linewidth=0.55)

        # Compact font when dense 12-17 columns or wide EHR 6-7 digit space-grouped counts!
        n_rt_cols = len(study.risk_times)
        tbl_fsize = style.font_size * (
            0.60 if (n_rt_cols >= 12 or style.risk_table_space_thousands) else (0.70 if n_rt_cols >= 9 else 0.78)
        )

        for idx, arm in enumerate(study.arms):
            row_y = total_rows - 1 - idx
            if is_excel:
                fill_col = "#CBD8EE" if idx % 2 == 0 else "#F2F4F8"
                ax_tbl.axhspan(row_y - 0.46, row_y + 0.46, color=fill_col, zorder=0)
            elif style.risk_table_shaded and idx % 2 == 1:
                ax_tbl.axhspan(row_y - 0.44, row_y + 0.44, color="#EFEFEF", zorder=0)

            if style.risk_table_label_mode == "text":
                lbl_color = style.colors[arm.arm_id] if (style.engine != "py_monochrome" and rng.random() < 0.55) else "#111111"
                wrapped_lbl = textwrap.fill(arm.label, width=22, max_lines=2, placeholder="...")
                lbl_x_gap = span_x * (0.058 if style.risk_table_space_thousands else 0.036)
                lbl_fs = tbl_fsize * (0.90 if "\n" in wrapped_lbl else 1.0)
                lbl_art = ax_tbl.text(
                    x_pad_left - lbl_x_gap, row_y, wrapped_lbl,
                    fontsize=lbl_fs, color=lbl_color,
                    va="center", ha="right", clip_on=False,
                )
                risk_label_artists[arm.arm_id] = lbl_art
            elif style.risk_table_label_mode == "swatch_only":
                # Swatch-only row icon (#66 Frontiers): short coloured line + '+' marker, no text!
                sx0 = x_pad_left - span_x * 0.075
                sx1 = x_pad_left - span_x * 0.025
                sw_l1, = ax_tbl.plot(
                    [sx0, sx1], [row_y, row_y],
                    color=style.colors[arm.arm_id], linestyle=style.linestyles[arm.arm_id],
                    linewidth=style.linewidths[arm.arm_id], clip_on=False,
                )
                sw_l2, = ax_tbl.plot(
                    [0.5 * (sx0 + sx1)], [row_y],
                    marker="+", markersize=4.5, color=style.colors[arm.arm_id], clip_on=False,
                )
                risk_extra_artists.extend([sw_l1, sw_l2])

            num_color = style.colors[arm.arm_id] if style.risk_table_colored_numbers else "#111111"
            row_arts, row_txts = [], []
            for j, rt in enumerate(study.risk_times):
                nr_s = _fmt_int(
                    study.risk_counts[arm.arm_id][j],
                    style.risk_table_comma_thousands,
                    style.risk_table_space_thousands,
                )
                if style.risk_table_style == "nrisk_cumevents":
                    txt = f"{nr_s} ({study.cum_events_at_risk[arm.arm_id][j]})"
                elif style.risk_table_style == "nrisk_cumcensor":
                    txt = f"{nr_s} ({study.cum_censor_at_risk[arm.arm_id][j]})"
                else:
                    txt = nr_s
                ca = ax_tbl.text(rt, row_y, txt, fontsize=tbl_fsize, color=num_color, va="center", ha="center")
                row_arts.append(ca)
                row_txts.append(txt)
                # Interleaved interval events centered midway between x-ticks (#23 NEJM / #35 BMJ Open)
                if is_interleaved and j + 1 < len(study.risk_times):
                    mid_t = 0.5 * (study.risk_times[j] + study.risk_times[j + 1])
                    d_int = max(0, study.cum_events_at_risk[arm.arm_id][j + 1] - study.cum_events_at_risk[arm.arm_id][j])
                    iv_art = ax_tbl.text(
                        mid_t, row_y, f"({d_int})",
                        fontsize=tbl_fsize * 0.88, color=num_color, va="center", ha="center",
                    )
                    risk_extra_artists.append(iv_art)
            risk_cell_artists[arm.arm_id] = row_arts
            risk_cell_texts[arm.arm_id] = row_txts

        # Optional stacked "No. of Events" block (NEJM vaccine style — kept outside risk_table_box!)
        if is_stacked:
            ev_hdr_y = study.n_arms - 0.15
            ax_tbl.text(x_pad_left, ev_hdr_y, "No. of Events", fontsize=tbl_fsize, fontweight="bold", va="bottom", ha="left")
            for idx, arm in enumerate(study.arms):
                ry_ev = study.n_arms - 1 - idx - 0.35
                ax_tbl.text(x_pad_left - span_x * 0.02, ry_ev, arm.label[:18], fontsize=tbl_fsize, color="#111111", va="center", ha="right", clip_on=False)
                for j, rt in enumerate(study.risk_times):
                    ev_s = _fmt_int(
                        study.cum_events_at_risk[arm.arm_id][j],
                        style.risk_table_comma_thousands,
                        style.risk_table_space_thousands,
                    )
                    ax_tbl.text(rt, ry_ev, ev_s, fontsize=tbl_fsize, color="#111111", va="center", ha="center")

    # Render full figure
    rgb = _canvas_to_rgb(fig)
    img_h, img_w = rgb.shape[:2]
    pdf_used = False
    if try_pdf_roundtrip and rng.random() < 0.35:
        pdf_rgb = _canvas_pdf_roundtrip(fig, dpi=style.dpi, target_h=img_h, target_w=img_w)
        if pdf_rgb is not None and pdf_rgb.shape[:2] == (img_h, img_w):
            rgb = pdf_rgb
            pdf_used = True

    renderer = fig.canvas.get_renderer()
    panel_bbox = _bbox_mpl_to_img(ax.get_window_extent(renderer=renderer), img_h)

    # Extract EXACT major tick-spine intersections (ignoring minor unlabelled ticks!)
    x_ticks_meta: list[AxisTick] = []
    x_label_boxes: list[BBox] = []
    _, spine_y_disp = ax.transAxes.transform((0.0, 0.0))
    for val, lbl_text, tick_lbl in zip(x_tick_vals, x_tick_labels, ax.get_xticklabels()):
        disp_x, _ = ax.transData.transform((val, style.y_min))
        px_x, px_y = _pt_mpl_to_img(disp_x, spine_y_disp, img_h)
        lb = _bbox_mpl_to_img(tick_lbl.get_window_extent(renderer=renderer), img_h)
        x_label_boxes.append(lb)
        x_ticks_meta.append(AxisTick(value=val, label=lbl_text, tick_px_x=px_x, tick_px_y=px_y, label_box=lb))

    y_ticks_meta: list[AxisTick] = []
    y_label_boxes: list[BBox] = []
    spine_x_disp, _ = ax.transAxes.transform((0.0, 0.0))
    for val, lbl_text, tick_lbl in zip(y_tick_vals, y_tick_labels, ax.get_yticklabels()):
        _, disp_y = ax.transData.transform((study.start_time, val))
        px_x, px_y = _pt_mpl_to_img(spine_x_disp, disp_y, img_h)
        lb = _bbox_mpl_to_img(tick_lbl.get_window_extent(renderer=renderer), img_h)
        y_label_boxes.append(lb)
        y_ticks_meta.append(AxisTick(value=val, label=lbl_text, tick_px_x=px_x, tick_px_y=px_y, label_box=lb))

    x_axis_region = BBox(
        x1=max(0.0, min(b.x1 for b in x_label_boxes + [panel_bbox])),
        y1=max(0.0, panel_bbox.y2 - 6.0),
        x2=min(float(img_w), max(b.x2 for b in x_label_boxes + [panel_bbox])),
        y2=min(float(img_h), max(b.y2 for b in x_label_boxes) + 4.0),
    )
    y_axis_region = BBox(
        x1=max(0.0, min(b.x1 for b in y_label_boxes) - 4.0),
        y1=max(0.0, min(b.y1 for b in y_label_boxes + [panel_bbox])),
        x2=min(float(img_w), panel_bbox.x1 + 6.0),
        y2=min(float(img_h), max(b.y2 for b in y_label_boxes + [panel_bbox])),
    )

    def _clip_box(b: BBox) -> BBox:
        x1c = float(np.clip(b.x1, 0.0, float(img_w)))
        y1c = float(np.clip(b.y1, 0.0, float(img_h)))
        x2c = float(np.clip(b.x2, x1c, float(img_w)))
        y2c = float(np.clip(b.y2, y1c, float(img_h)))
        return BBox(x1=x1c, y1=y1c, x2=x2c, y2=y2c)

    legend_box = _clip_box(_bbox_mpl_to_img(legend_obj.get_window_extent(renderer=renderer), img_h)) if legend_obj is not None else None
    inset_boxes = [_clip_box(_bbox_mpl_to_img(art.get_window_extent(renderer=renderer), img_h)) for art in inset_artists]
    for b_txt_art, b_bar_art in banner_artist_pairs:
        bt_b = _clip_box(_bbox_mpl_to_img(b_txt_art.get_window_extent(renderer=renderer), img_h))
        bl_b = _clip_box(_bbox_mpl_to_img(b_bar_art.get_window_extent(renderer=renderer), img_h))
        inset_boxes.append(
            _clip_box(
                BBox(
                    x1=min(bt_b.x1, bl_b.x1),
                    y1=min(bt_b.y1, bl_b.y1),
                    x2=max(bt_b.x2, bl_b.x2),
                    y2=max(bt_b.y2, bl_b.y2),
                )
            )
        )
    callout_nuis_boxes = [
        _clip_box(_bbox_mpl_to_img(ca.get_window_extent(renderer=renderer), img_h))
        for ca in callout_nuisance_artists
    ]
    for ann in direct_label_artists:
        inset_boxes.append(_clip_box(_bbox_mpl_to_img(ann.get_window_extent(renderer=renderer), img_h)))
    if zoom_inset_ax is not None:
        inset_boxes.append(_clip_box(_bbox_mpl_to_img(zoom_inset_ax.get_window_extent(renderer=renderer), img_h)))

    # Per-arm step coords, censoring keypoints, and legend swatch boxes (ignoring SPSS censored rows!)
    arms_meta: list[ArmGroundTruth] = []
    censor_kp_rows: list[list[float]] = []

    legend_handles_drawn = getattr(legend_obj, "legend_handles", []) if legend_obj is not None else []
    legend_texts_drawn = legend_obj.get_texts() if legend_obj is not None else []

    for arm in study.arms:
        y_vals = _transform_y(arm.survival, style)
        steps_data = [(float(t), float(y)) for t, y in zip(arm.times, y_vals)]
        disp_pts = ax.transData.transform(np.column_stack([arm.times, y_vals]))
        steps_px = [_pt_mpl_to_img(dx, dy, img_h) for dx, dy in disp_pts]

        cens_pts: list[CensoringPoint] = []
        if style.censor_drawn:
            cens_idx = np.where(arm.n_censor > 0)[0]
            for ci in cens_idx:
                dx, dy = disp_pts[ci]
                px_x, px_y = _pt_mpl_to_img(dx, dy, img_h)
                cens_pts.append(
                    CensoringPoint(
                        time=float(arm.times[ci]),
                        survival=float(y_vals[ci]),
                        n_censor=int(arm.n_censor[ci]),
                        px_x=px_x,
                        px_y=px_y,
                    )
                )
                censor_kp_rows.append([px_x, px_y, float(arm.arm_id)])

        swatch_box: Optional[BBox] = None
        text_box: Optional[BBox] = None
        if arm.arm_id < len(legend_handles_drawn):
            h_art = legend_handles_drawn[arm.arm_id]
            try:
                sb = h_art.get_window_extent(renderer=renderer)
                if sb.width > 1 and sb.height >= 0:
                    sb_img = _bbox_mpl_to_img(sb, img_h)
                    swatch_box = BBox(
                        x1=max(0.0, sb_img.x1 - 2.0),
                        y1=max(0.0, sb_img.y1 - 4.0),
                        x2=min(float(img_w), sb_img.x2 + 2.0),
                        y2=min(float(img_h), sb_img.y2 + 4.0),
                    )
            except Exception:
                swatch_box = None
        if arm.arm_id < len(legend_texts_drawn):
            text_box = _bbox_mpl_to_img(legend_texts_drawn[arm.arm_id].get_window_extent(renderer=renderer), img_h)

        arms_meta.append(
            ArmGroundTruth(
                arm_id=arm.arm_id,
                label=arm.label,
                color_rgb=_hex_to_rgb(style.colors[arm.arm_id]),
                linetype=_linetype_name(style.linestyles[arm.arm_id]),
                linewidth_pt=round(style.linewidths[arm.arm_id], 2),
                censor_marker=style.censor_styles[arm.arm_id] if style.censor_drawn else None,
                legend_swatch_box=swatch_box,
                legend_text_box=text_box,
                n_init=arm.n_init,
                median_true=arm.median_true,
                steps_data=steps_data,
                steps_px=steps_px,
                censoring=cens_pts,
            )
        )

    # Risk table bounding boxes
    risk_rows_meta: list[RiskTableRow] = []
    risk_table_box: Optional[BBox] = None
    if style.has_risk_table and risk_cell_artists:
        all_tbl_boxes: list[BBox] = [
            _bbox_mpl_to_img(ea.get_window_extent(renderer=renderer), img_h) for ea in risk_extra_artists
        ]
        for arm in study.arms:
            l_art = risk_label_artists.get(arm.arm_id)
            lbox = _bbox_mpl_to_img(l_art.get_window_extent(renderer=renderer), img_h) if l_art is not None else None  # type: ignore[union-attr]
            cboxes = [_bbox_mpl_to_img(ca.get_window_extent(renderer=renderer), img_h) for ca in risk_cell_artists[arm.arm_id]]
            if lbox is not None:
                all_tbl_boxes.append(lbox)
            all_tbl_boxes.extend(cboxes)
            aux = None
            if style.risk_table_style in ("nrisk_cumevents", "stacked_nrisk_events", "interleaved_events"):
                aux = study.cum_events_at_risk[arm.arm_id]
            elif style.risk_table_style == "nrisk_cumcensor":
                aux = study.cum_censor_at_risk[arm.arm_id]
            risk_rows_meta.append(
                RiskTableRow(
                    arm_id=arm.arm_id,
                    label=arm.label,
                    n_risk=study.risk_counts[arm.arm_id],
                    aux_counts=aux,
                    cell_texts=risk_cell_texts[arm.arm_id],
                    cell_boxes=cboxes,
                    label_box=lbox,
                )
            )
        if all_tbl_boxes:
            risk_table_box = BBox(
                x1=max(0.0, min(b.x1 for b in all_tbl_boxes) - 4.0),
                y1=max(0.0, min(b.y1 for b in all_tbl_boxes) - 4.0),
                x2=min(float(img_w), max(b.x2 for b in all_tbl_boxes) + 4.0),
                y2=min(float(img_h), max(b.y2 for b in all_tbl_boxes) + 4.0),
            )

    # MULTI-PASS EXACT PIXEL MASKS (solid connected backbone per arm even for dashed curves!)
    arm_masks = np.zeros((study.n_arms, img_h, img_w), dtype=np.uint8)
    for arm in study.arms:
        y_vals = _transform_y(arm.survival, style)
        lw_m = max(1.3, style.linewidths[arm.arm_id])
        arm_masks[arm.arm_id] = _render_clean_layer_mask(
            fig, ax,
            lambda a_m, t=arm.times, y=y_vals, lw=lw_m: a_m.step(
                t, y, where="post", color="black", linestyle="solid", linewidth=lw
            ),
            img_h=img_h, img_w=img_w,
        )

    if nuisance_draw_fns:
        nuisance_mask = _render_clean_layer_mask(
            fig, ax,
            lambda a_m: [fn(a_m) for fn in nuisance_draw_fns],
            img_h=img_h, img_w=img_w,
        )
    else:
        nuisance_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    if callout_nuis_boxes:
        any_arm = np.max(arm_masks, axis=0) > 0
        for cb in callout_nuis_boxes:
            cx0, cy0 = max(0, int(np.floor(cb.x1))), max(0, int(np.floor(cb.y1)))
            cx1, cy1 = min(img_w, int(np.ceil(cb.x2))), min(img_h, int(np.ceil(cb.y2)))
            if cx1 > cx0 and cy1 > cy0:
                sub_nuis = nuisance_mask[cy0:cy1, cx0:cx1]
                sub_nuis[~any_arm[cy0:cy1, cx0:cx1]] = 1

    plt.close(fig)

    censor_kp_arr = (
        np.asarray(censor_kp_rows, dtype=np.float32)
        if censor_kp_rows
        else np.zeros((0, 3), dtype=np.float32)
    )

    meta = SampleMetadata(
        sample_id=sample_id,
        engine=style.engine,
        difficulty_tags=sorted(set(study.difficulty_tags + style.difficulty_tags)),
        image_file="image.jpg",
        image_width=img_w,
        image_height=img_h,
        curve_type=style.curve_type,
        y_scale=style.y_scale,
        x_limits=(float(x_pad_left), float(x_pad_right)),
        y_limits=(float(style.y_min), float(style.y_max)),
        broken_y_axis=style.broken_y_axis,
        has_ci=style.has_ci,
        ci_style=style.ci_style,
        has_median_lines=style.has_median_lines,
        has_extrapolation=style.has_extrapolation,
        has_grid=style.grid_mode != "none",
        censor_ticks_drawn=style.censor_drawn,
        layout=LayoutBoxes(
            plot_panel=panel_bbox,
            x_axis_region=x_axis_region,
            y_axis_region=y_axis_region,
            legend_box=legend_box,
            risk_table_box=risk_table_box,
            inset_boxes=inset_boxes,
        ),
        x_ticks=x_ticks_meta,
        y_ticks=y_ticks_meta,
        arms=arms_meta,
        risk_table=RiskTableGroundTruth(
            present=style.has_risk_table,
            style=f"{style.risk_table_placement}:{style.risk_table_style}" if style.has_risk_table else "none",
            timepoints=study.risk_times,
            rows=risk_rows_meta,
            table_box=risk_table_box,
        ),
        degradation=DegradationParams(dpi=float(style.dpi), pdf_roundtrip=pdf_used),
    )

    img = Image.fromarray(rgb, mode="RGB")
    img, arm_masks, nuisance_mask_opt, meta = apply_realistic_degradations(
        img,
        arm_masks,
        nuisance_mask,
        meta,
        rng=rng,
        hard_case=hard_case,
        vintage_scan=style.vintage_scan_degradation,
    )
    nuisance_final = (
        nuisance_mask_opt
        if nuisance_mask_opt is not None
        else np.zeros((meta.image_height, meta.image_width), dtype=np.uint8)
    )

    post_kps = [
        [cp.px_x, cp.px_y, float(arm.arm_id)]
        for arm in meta.arms
        for cp in arm.censoring
    ]
    censor_kp_arr = np.asarray(post_kps, dtype=np.float32) if post_kps else np.zeros((0, 3), dtype=np.float32)

    if out_dir is not None:
        sample_dir = Path(out_dir) / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        # Avoid destructive double low-Q JPEG compression when apply_realistic_degradations already compressed img!
        save_q = 92 if meta.degradation.jpeg_quality is not None else 92
        img.save(sample_dir / meta.image_file, format="JPEG", quality=save_q)
        save_sample_bundle(
            sample_dir=sample_dir,
            meta=meta,
            arm_masks=arm_masks,
            censor_keypoints=censor_kp_arr,
            nuisance_mask=nuisance_final,
            ipd_df=study.ipd,
        )

    return img, meta, arm_masks, censor_kp_arr, nuisance_final
