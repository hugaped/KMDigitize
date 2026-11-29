"""Journal & statistical software visual presets (v1.5) grounded in 35-figure real-world & NICE TA audit.

Supports 9 engines:
- py_nejm, py_lancet, py_jco, py_sas, py_stata, py_prism, py_monochrome, py_spss, py_acta_ortho
And incorporates all P0/P1 real-world patterns discovered in our NICE TA876 + PMC specialty audit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass
class PlotStyleConfig:
    """Complete visual specification controlling one rendered KM figure."""

    engine: str
    curve_type: Literal["survival", "cuminc"]
    y_scale: Literal["proportion", "percent"]
    percent_symbol: bool
    decimal_comma: bool
    spss_leading_dot: bool
    sparse_3_yticks: bool
    y_min: float
    y_max: float
    broken_y_axis: bool
    detached_axes: bool
    horizontal_y_title: bool
    minor_ticks: bool
    rotate_x_ticks: int
    rotate_y_ticks: int
    colors: list[str]
    linestyles: list[str | tuple]
    linewidths: list[float]
    font_family: str
    font_size: float
    fig_width_in: float
    fig_height_in: float
    dpi: int
    bg_color: str
    panel_bg_color: str
    spine_box: bool
    tick_direction: Literal["out", "in"]
    grid_mode: Literal["none", "y_only", "both"]
    grid_color: str
    grid_alpha: float
    censor_drawn: bool
    censor_styles: list[str]  # Per-arm! Supports heterogeneous o vs + (CheckMate 816!)
    censor_black: bool
    censor_size: float
    has_ci: bool
    ci_style: Literal["none", "ribbon", "ribbon_outlined", "step"]
    ci_alpha: float
    has_median_lines: bool
    median_mode: Literal["none", "hv", "h", "v"]
    has_full_h50_ref: bool
    has_vertical_bands: bool
    has_landmark_drops: bool
    has_extrapolation: bool
    has_zoomed_inset: bool
    legend_mode: Literal[
        "inside",
        "top",
        "right",
        "bottom",
        "direct_floating",
        "direct_arrow",
        "colored_text_only",
        "text_linetype_only",
        "none",
    ]
    legend_frame: bool
    legend_include_spss_censored_rows: bool
    legend_swatch_with_marker: bool
    has_inset_box: bool
    inset_style: Literal["none", "hr_text", "booktabs_table"]
    inset_overlaps_curve: bool
    has_risk_table: bool
    risk_table_placement: Literal["below", "inside_sas"]
    risk_table_style: Literal[
        "none",
        "absolute",
        "nrisk_cumevents",
        "nrisk_cumcensor",
        "interleaved_events",
        "stacked_nrisk_events",
        "excel_blue_shaded",
    ]
    risk_table_label_mode: Literal["text", "none_colored", "swatch_only"]
    risk_table_dup_xaxis: bool
    risk_table_full_grid: bool
    risk_table_header_bottom: bool
    risk_table_colored_numbers: bool
    risk_table_bordered: bool
    risk_table_shaded: bool
    risk_table_comma_thousands: bool
    panel_letter: str  # "", "A", "(a)", "B.", etc.
    panel_letter_inside: bool
    title: str
    difficulty_tags: list[str] = field(default_factory=list)


PALETTES: dict[str, list[str]] = {
    "py_nejm": ["#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD"],
    "py_lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#AD002A"],
    "py_jco": ["#0073C2", "#D9A300", "#6E6E6E", "#CD534C", "#4A7BB7", "#003C67"],
    "py_sas": ["#1F4E79", "#C00000", "#2E7D32", "#7B1FA2", "#E65100", "#00838F"],
    "py_stata": ["#1A476F", "#90353B", "#55752F", "#E37E00", "#6E8E84", "#C10534"],
    "py_prism": ["#000000", "#D32F2F", "#1976D2", "#388E3C", "#F57C00", "#7B1FA2"],
    "py_spss": ["#2E6DA4", "#C9302C", "#449D44", "#8A2BE2", "#D58512", "#222222"],
    "py_acta_ortho": ["#005B96", "#D9381E", "#1E8449", "#111111", "#8E44AD", "#D4AC0D"],
    "py_monochrome": ["#000000", "#1A1A1A", "#333333", "#4D4D4D", "#262626", "#595959"],
}

DISTINCT_LINESTYLES: list[str | tuple] = [
    "solid",
    (0, (5, 2.5)),       # dashed
    (0, (1.5, 1.5)),     # dotted
    (0, (5, 2, 1.5, 2)), # dash-dot
    (0, (8, 2.5)),       # long dash
    (0, (3, 1.5, 1, 1.5, 1, 1.5)),
]

LINESTYLE_NAMES: list[str] = [
    "solid",
    "dashed",
    "dotted",
    "dashdot",
    "longdash",
    "dashdotdot",
]

FONT_POOL: list[str] = [
    "DejaVu Sans",
    "DejaVu Serif",
    "Arial",
    "Times New Roman",
    "Calibri",
    "Verdana",
    "Georgia",
]

SURVIVAL_TITLES: list[str] = [
    "",
    "",
    "Overall Survival",
    "Progression-Free Survival",
    "Disease-Free Survival",
    "Event-Free Survival",
    "Kaplan-Meier Estimates of Overall Survival",
    "Product-Limit Survival Estimates",
    "KM Revision-Free Survival",
]

CUMINC_TITLES: list[str] = [
    "",
    "",
    "Cumulative Incidence",
    "Cumulative Incidence of Primary Outcome",
    "Kaplan-Meier Failure Function",
    "Cumulative Mortality",
]


def _sample_continuous_palette(rng: np.random.Generator, n_arms: int) -> list[str]:
    """Generate n_arms well-separated readable colours from continuous HSV space (anti-preset memorization)."""
    import colorsys
    base_h = float(rng.uniform(0.0, 1.0))
    cols: list[str] = []
    for i in range(n_arms):
        h = (base_h + i * (1.0 / max(n_arms, 2)) + float(rng.uniform(-0.07, 0.07))) % 1.0
        s = float(rng.uniform(0.45, 0.95))
        v = float(rng.uniform(0.20, 0.78))  # Guarantees strong contrast on light backgrounds
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        cols.append(f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}")
    return cols


def sample_style_config(
    rng: np.random.Generator,
    n_arms: int,
    min_surv: float,
    max_cuminc: float,
    max_n_init: int,
    hard_case: bool = False,
    exclude_engines: set[str] | None = None,
    continuous_prob: float = 0.35,
) -> PlotStyleConfig:
    """Sample a diverse v1.5 style mixing empirical presets + continuous domain randomization."""
    excluded = exclude_engines or set()
    all_engines = [
        ("py_nejm", 0.18),
        ("py_lancet", 0.14),
        ("py_jco", 0.13),
        ("py_sas", 0.13),
        ("py_stata", 0.09),
        ("py_prism", 0.09),
        ("py_spss", 0.09),
        ("py_acta_ortho", 0.08),
        ("py_monochrome", 0.07),
    ]
    avail = [(e, w) for e, w in all_engines if e not in excluded]
    if not avail:
        avail = [("py_continuous", 1.0)]

    if rng.random() < continuous_prob and "py_continuous" not in excluded:
        engine = "py_continuous"
    elif hard_case and "py_monochrome" not in excluded and rng.random() < 0.22:
        engine = "py_monochrome"
    else:
        names = [e for e, _ in avail]
        weights = np.array([w for _, w in avail], dtype=np.float64)
        weights /= weights.sum()
        engine = str(rng.choice(names, p=weights))

    curve_type: Literal["survival", "cuminc"] = "cuminc" if rng.random() < 0.24 else "survival"
    y_scale: Literal["proportion", "percent"] = "percent" if rng.random() < 0.45 else "proportion"
    percent_symbol = (y_scale == "percent") and (rng.random() < 0.45)
    decimal_comma = (y_scale == "proportion") and (rng.random() < 0.07)
    spss_leading_dot = (engine == "py_spss") and (rng.random() < 0.45)
    sparse_3_yticks = (engine == "py_prism") and (rng.random() < 0.45)
    y_mult = 100.0 if y_scale == "percent" else 1.0

    # Truncated y-axes for BOTH survival (orthopaedics 80-100%, cardio 50-100%, transplant 40-100%)
    # AND cumulative incidence (JACC 0-15%, MedComm 0-0.20, NEJM 0-0.05/0-30%)!
    broken_y = False
    has_zoomed_inset = False
    if curve_type == "survival":
        if min_surv > 0.78 and (engine == "py_acta_ortho" or rng.random() < 0.45):
            y_min = 0.70 * y_mult if min_surv < 0.84 else 0.80 * y_mult
            broken_y = bool(rng.random() < 0.30)
        elif min_surv > 0.45 and rng.random() < 0.32:
            y_min = float(np.floor(min_surv * 10.0) / 10.0 - 0.1) * y_mult
            y_min = max(0.3 * y_mult, min(y_min, 0.6 * y_mult))
            broken_y = bool(rng.random() < 0.35)
        else:
            y_min = 0.0
        y_max = 1.0 * y_mult
    else:
        y_min = 0.0
        if max_cuminc < 0.12 and rng.random() < 0.35:
            # Classic NEJM 0-100% main panel with zoomed 0-15% inset sub-plot!
            y_max = 1.0 * y_mult
            has_zoomed_inset = True
        elif max_cuminc < 0.45 and rng.random() < 0.65:
            # Tight upper y-axis zoom matching JACC / MedComm / NEJM / Nutrients!
            nice_caps = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
            valid_caps = [c for c in nice_caps if c >= max_cuminc * 1.12]
            cap = valid_caps[0] if valid_caps else 0.60
            y_max = cap * y_mult
        else:
            y_max = 1.0 * y_mult

    # Colours, linetypes, and per-arm linewidths (continuous HSV or preset + 2x2 subgroup mode!)
    if engine == "py_continuous":
        pal = _sample_continuous_palette(rng, max(n_arms, 4))
    else:
        pal = list(PALETTES[engine])
        if engine != "py_monochrome" and rng.random() < 0.55:
            rng.shuffle(pal)

    is_2x2_subgroup = (n_arms == 4) and (engine != "py_monochrome") and (rng.random() < (0.45 if hard_case else 0.25))
    if is_2x2_subgroup:
        colors = [pal[0], pal[1], pal[0], pal[1]]
        linestyles = ["solid", "solid", DISTINCT_LINESTYLES[1], DISTINCT_LINESTYLES[1]]
    elif engine == "py_monochrome":
        colors = [pal[i % len(pal)] for i in range(n_arms)]
        linestyles = [DISTINCT_LINESTYLES[i % len(DISTINCT_LINESTYLES)] for i in range(n_arms)]
    elif engine == "py_continuous" and rng.random() < 0.35:
        # Continuous random dash lengths so network can't memorize fixed matplotlib dash tuples!
        colors = [pal[i % len(pal)] for i in range(n_arms)]
        linestyles = [
            "solid" if i == 0 else (0, (float(rng.uniform(2.0, 8.0)), float(rng.uniform(1.5, 4.0))))
            for i in range(n_arms)
        ]
    elif (hard_case and rng.random() < 0.35) or rng.random() < 0.20:
        colors = [pal[i % len(pal)] for i in range(n_arms)]
        linestyles = [DISTINCT_LINESTYLES[i % len(DISTINCT_LINESTYLES)] for i in range(n_arms)]
    else:
        colors = [pal[i % len(pal)] for i in range(n_arms)]
        linestyles = ["solid"] * n_arms

    base_lw = float(rng.uniform(0.7, 2.7)) if engine == "py_continuous" else float(rng.uniform(1.0, 2.2))
    if engine == "py_prism":
        base_lw = float(rng.uniform(1.6, 2.5))
    elif engine == "py_sas":
        base_lw = float(rng.uniform(1.0, 1.5))

    # Monochrome stroke-thickness variation (Osteoporosis International style!)
    if engine == "py_monochrome" and n_arms >= 2 and rng.random() < 0.45:
        lw_pool = [0.9, 1.2, 1.7, 2.4, 1.4, 2.0]
        linewidths = [lw_pool[i % len(lw_pool)] for i in range(n_arms)]
    else:
        linewidths = [base_lw] * n_arms

    font_family = str(rng.choice(FONT_POOL))
    font_size = float(rng.uniform(8.5, 11.5))
    fig_width_in = float(rng.uniform(6.2, 9.6))
    aspect = float(rng.uniform(0.64, 0.90))
    fig_height_in = fig_width_in * aspect
    dpi = int(rng.integers(115, 220))

    bg_color = "#EAF2F3" if (engine == "py_stata" and rng.random() < 0.72) else "#FFFFFF"
    is_ggplot_grey = False
    if engine == "py_acta_ortho" and rng.random() < 0.70:
        panel_bg_color = "#FDF3D7"  # Warm cream panel (Acta Orthopaedica)
    elif engine != "py_stata" and rng.random() < 0.14:
        panel_bg_color = str(rng.choice(["#EBEBEB", "#E2E2E2"]))  # Classic ggplot2 grey panel
        is_ggplot_grey = True
    elif rng.random() < 0.08:
        panel_bg_color = "#F7F7F7"
    else:
        panel_bg_color = "#FFFFFF"

    spine_box = (engine in ("py_sas", "py_stata", "py_acta_ortho") and rng.random() < 0.65) or (rng.random() < 0.25)
    detached_axes = (not spine_box) and (engine == "py_acta_ortho" or rng.random() < 0.10)
    horizontal_y_title = (engine == "py_acta_ortho" and rng.random() < 0.65) or (rng.random() < 0.08)
    minor_ticks = bool(rng.random() < (0.35 if hard_case else 0.20))
    tick_direction: Literal["out", "in"] = "in" if (engine == "py_sas" and rng.random() < 0.45) else "out"

    rotate_x_ticks = 90 if rng.random() < 0.08 else (45 if rng.random() < 0.08 else 0)
    rotate_y_ticks = 90 if (engine == "py_stata" and rng.random() < 0.55) or (rng.random() < 0.07) else 0

    if is_ggplot_grey:
        grid_mode: Literal["none", "y_only", "both"] = "both"
        grid_color = "#FFFFFF"
        grid_alpha = 0.92
    elif engine in ("py_lancet", "py_stata", "py_spss"):
        grid_mode = str(rng.choice(["y_only", "both", "none"], p=[0.48, 0.25, 0.27]))  # type: ignore[assignment]
        grid_color = str(rng.choice(["#DCDCDC", "#CCCCCC", "#E5E5E5"]))
        grid_alpha = float(rng.uniform(0.5, 0.9))
    else:
        grid_mode = str(rng.choice(["none", "y_only", "both"], p=[0.62, 0.24, 0.14]))  # type: ignore[assignment]
        grid_color = str(rng.choice(["#DCDCDC", "#CCCCCC", "#E5E5E5"]))
        grid_alpha = float(rng.uniform(0.5, 0.9))

    # Censoring marks — including per-arm heterogeneous markers (CheckMate 816: o vs +!)
    censor_drawn = bool(rng.random() < 0.78)
    hetero_censor = censor_drawn and n_arms >= 2 and (engine == "py_nejm" or rng.random() < 0.25)
    if hetero_censor:
        hetero_pool = ["o", "+", "|", "up", "o", "+"]
        censor_styles = [hetero_pool[i % len(hetero_pool)] for i in range(n_arms)]
    else:
        single_cs = str(rng.choice(["|", "up", "down", "+", "o", "."], p=[0.26, 0.20, 0.10, 0.26, 0.12, 0.06]))
        censor_styles = [single_cs] * n_arms
    censor_black = bool(engine in ("py_sas", "py_prism") and rng.random() < 0.30)
    censor_size = float(rng.uniform(3.4, 6.2))

    # Confidence intervals (ribbon, outlined ribbon like Acta Orthop 2025, monochrome dark-grey ribbon, or dashed step)
    ci_prob = 0.48 if n_arms == 1 else (0.40 if hard_case else 0.26)
    has_ci = bool((not has_zoomed_inset) and rng.random() < ci_prob)
    if has_ci:
        if engine == "py_acta_ortho" and rng.random() < 0.55:
            ci_style: Literal["none", "ribbon", "ribbon_outlined", "step"] = "ribbon_outlined"
        else:
            ci_style = str(
                rng.choice(["ribbon", "ribbon_outlined", "step"], p=[0.45, 0.20, 0.35] if hard_case else [0.55, 0.15, 0.30])
            )  # type: ignore[assignment]
    else:
        ci_style = "none"
    ci_alpha = float(rng.uniform(0.22, 0.34)) if engine == "py_monochrome" else float(rng.uniform(0.14, 0.30))

    # Median lines, full-width 50% horizontal reference line, vertical season bands, landmark drops, and extrapolations
    has_landmark_drops = bool((not has_zoomed_inset) and curve_type == "survival" and rng.random() < (0.30 if hard_case else 0.18))
    has_median = bool((not has_landmark_drops) and (not has_zoomed_inset) and curve_type == "survival" and rng.random() < 0.22)
    median_mode: Literal["none", "hv", "h", "v"] = (
        str(rng.choice(["hv", "h", "v"], p=[0.65, 0.20, 0.15])) if has_median else "none"  # type: ignore[assignment]
    )
    has_full_h50_ref = bool(
        (not has_median) and (not has_zoomed_inset) and curve_type == "survival"
        and (y_min < 0.5 * y_mult < y_max)
        and rng.random() < (0.20 if hard_case else 0.12)
    )
    has_vertical_bands = bool((not has_zoomed_inset) and (not is_ggplot_grey) and rng.random() < (0.16 if hard_case else 0.10))
    has_extrap = bool((not has_zoomed_inset) and hard_case and rng.random() < 0.18)

    # Legend modes — now including swatch-free pharma/NEJM/NICE modes!
    if has_zoomed_inset:
        legend_mode: Literal[
            "inside", "top", "right", "bottom", "direct_floating", "direct_arrow", "colored_text_only", "text_linetype_only", "none"
        ] = "direct_floating"
    elif engine == "py_monochrome" and n_arms == 2 and rng.random() < 0.35:
        legend_mode = "text_linetype_only"
    elif engine == "py_spss":
        legend_mode = "right"
    else:
        legend_mode = str(
            rng.choice(
                ["inside", "top", "right", "bottom", "direct_floating", "direct_arrow", "colored_text_only", "none"],
                p=[0.26, 0.15, 0.13, 0.07, 0.18, 0.06, 0.09, 0.06],
            )
        )  # type: ignore[assignment]

    legend_frame = bool(rng.random() < 0.45)
    legend_include_spss_cens = bool(engine == "py_spss" and censor_drawn and rng.random() < 0.65)
    legend_swatch_with_marker = bool(censor_drawn and legend_mode in ("inside", "top", "right", "bottom") and rng.random() < 0.35)

    # Inset HR text vs booktabs clinical summary table (CheckMate 816!)
    has_inset = bool((not has_zoomed_inset) and rng.random() < (0.62 if hard_case else 0.45))
    if has_inset:
        inset_style: Literal["none", "hr_text", "booktabs_table"] = (
            "booktabs_table" if (n_arms >= 2 and rng.random() < 0.32) else "hr_text"
        )
    else:
        inset_style = "none"
    inset_overlaps = bool(inset_style == "hr_text" and hard_case and rng.random() < 0.40)

    # Risk table (below x-axis OR SAS inside-panel above x-axis!)
    has_risk_table = bool(rng.random() < 0.72)
    if legend_mode == "none":
        has_risk_table = True  # Must have risk table if arms are only named there

    if has_risk_table:
        if (engine == "py_sas" or (engine == "py_monochrome" and legend_mode == "text_linetype_only") or rng.random() < 0.08) and rng.random() < 0.55:
            rt_place: Literal["below", "inside_sas"] = "inside_sas"
            risk_style: Literal[
                "none", "absolute", "nrisk_cumevents", "nrisk_cumcensor", "interleaved_events", "stacked_nrisk_events", "excel_blue_shaded"
            ] = "absolute"
        else:
            rt_place = "below"
            risk_style = str(
                rng.choice(
                    ["absolute", "nrisk_cumevents", "nrisk_cumcensor", "interleaved_events", "stacked_nrisk_events", "excel_blue_shaded"],
                    p=[0.40, 0.13, 0.10, 0.15, 0.11, 0.11],
                )
            )  # type: ignore[assignment]
    else:
        rt_place = "below"
        risk_style = "none"

    if rt_place == "below" and legend_mode == "bottom":
        legend_mode = "top"

    # Risk-table label mode: standard text, label-free colour-only (#27 NEJM / #65 JCM), or swatch-only icon (#66 Frontiers)
    if has_risk_table and legend_mode != "none":
        if rt_place == "inside_sas":
            rt_label_mode: Literal["text", "none_colored", "swatch_only"] = (
                "none_colored" if rng.random() < 0.45 else "text"
            )
        else:
            rt_label_mode = str(
                rng.choice(["text", "none_colored", "swatch_only"], p=[0.74, 0.14, 0.12])
            )  # type: ignore[assignment]
    else:
        rt_label_mode = "text"

    # ggsurvplot duplicate x-axis below risk table (#46, #64, #66) — NOT labelled as x_tick_spine!
    rt_dup_xaxis = bool(
        has_risk_table and rt_place == "below"
        and risk_style not in ("stacked_nrisk_events", "excel_blue_shaded")
        and rng.random() < 0.25
    )
    rt_full_grid = bool(
        has_risk_table and rt_place == "below"
        and risk_style not in ("stacked_nrisk_events", "excel_blue_shaded")
        and (not rt_dup_xaxis)
        and rng.random() < 0.14
    )
    rt_header_bottom = bool(rt_place == "below" and risk_style == "absolute" and (not rt_dup_xaxis) and rng.random() < 0.12)
    rt_colored_nums = bool(
        has_risk_table
        and risk_style != "excel_blue_shaded"
        and engine != "py_monochrome"
        and (rt_label_mode == "none_colored" or rng.random() < 0.18)
    )
    rt_bordered = bool(rt_place == "below" and risk_style != "excel_blue_shaded" and (not rt_full_grid) and (engine == "py_sas" or rng.random() < 0.25))
    rt_shaded = bool(rt_place == "below" and risk_style != "excel_blue_shaded" and rng.random() < 0.20)
    rt_commas = bool(max_n_init >= 1000 and rng.random() < 0.75)

    # Occasional panel letter (from multi-panel user screenshots!)
    if rng.random() < 0.35:
        panel_letter = str(rng.choice(["A", "B", "C", "A.", "(a)", "(b)", "G."]))
        panel_letter_inside = bool(rng.random() < 0.25)
    else:
        panel_letter = ""
        panel_letter_inside = False

    title = str(rng.choice(CUMINC_TITLES if curve_type == "cuminc" else SURVIVAL_TITLES))
    if inset_style == "booktabs_table":
        title = ""  # Booktabs table sits at top-right cleanly without fighting a title

    tags: list[str] = []
    if engine == "py_monochrome":
        tags.append("monochrome")
    if is_2x2_subgroup:
        tags.append("2x2_color_linetype")
    if curve_type == "cuminc":
        tags.append("cuminc")
    if y_min > 0 or y_max < y_mult:
        tags.append("truncated_y")
    if broken_y:
        tags.append("broken_y")
    if detached_axes:
        tags.append("detached_axes")
    if has_ci:
        tags.append(f"ci_{ci_style}")
    if has_landmark_drops:
        tags.append("landmark_drops")
    if has_extrap:
        tags.append("extrapolation")
    if has_zoomed_inset:
        tags.append("zoomed_inset")
    if inset_overlaps:
        tags.append("text_occlusion")
    if legend_mode in ("direct_floating", "direct_arrow", "colored_text_only", "text_linetype_only", "none"):
        tags.append("swatch_free_legend")
    if hetero_censor:
        tags.append("hetero_censor_markers")
    if rt_place == "inside_sas":
        tags.append("sas_inside_risk_table")
    if decimal_comma:
        tags.append("decimal_comma")
    if minor_ticks:
        tags.append("minor_ticks")
    if not censor_drawn:
        tags.append("no_censor_ticks")
    if is_ggplot_grey:
        tags.append("ggplot2_grey_bg")
    if has_full_h50_ref:
        tags.append("full_h50_ref")
    if has_vertical_bands:
        tags.append("vertical_season_bands")
    if rt_dup_xaxis:
        tags.append("dup_xaxis_below_rt")
    if rt_full_grid:
        tags.append("boxed_grid_rt")
    if rt_label_mode != "text":
        tags.append(f"rt_label_{rt_label_mode}")
    if risk_style == "interleaved_events":
        tags.append("interleaved_events_rt")

    return PlotStyleConfig(
        engine=engine,
        curve_type=curve_type,
        y_scale=y_scale,
        percent_symbol=percent_symbol,
        decimal_comma=decimal_comma,
        spss_leading_dot=spss_leading_dot,
        sparse_3_yticks=sparse_3_yticks,
        y_min=y_min,
        y_max=y_max,
        broken_y_axis=broken_y,
        detached_axes=detached_axes,
        horizontal_y_title=horizontal_y_title,
        minor_ticks=minor_ticks,
        rotate_x_ticks=rotate_x_ticks,
        rotate_y_ticks=rotate_y_ticks,
        colors=colors,
        linestyles=linestyles,
        linewidths=linewidths,
        font_family=font_family,
        font_size=font_size,
        fig_width_in=fig_width_in,
        fig_height_in=fig_height_in,
        dpi=dpi,
        bg_color=bg_color,
        panel_bg_color=panel_bg_color,
        spine_box=spine_box,
        tick_direction=tick_direction,
        grid_mode=grid_mode,
        grid_color=grid_color,
        grid_alpha=grid_alpha,
        censor_drawn=censor_drawn,
        censor_styles=censor_styles,
        censor_black=censor_black,
        censor_size=censor_size,
        has_ci=has_ci,
        ci_style=ci_style,
        ci_alpha=ci_alpha,
        has_median_lines=has_median,
        median_mode=median_mode,
        has_full_h50_ref=has_full_h50_ref,
        has_vertical_bands=has_vertical_bands,
        has_landmark_drops=has_landmark_drops,
        has_extrapolation=has_extrap,
        has_zoomed_inset=has_zoomed_inset,
        legend_mode=legend_mode,
        legend_frame=legend_frame,
        legend_include_spss_censored_rows=legend_include_spss_cens,
        legend_swatch_with_marker=legend_swatch_with_marker,
        has_inset_box=has_inset,
        inset_style=inset_style,
        inset_overlaps_curve=inset_overlaps,
        has_risk_table=has_risk_table,
        risk_table_placement=rt_place,
        risk_table_style=risk_style,
        risk_table_label_mode=rt_label_mode,
        risk_table_dup_xaxis=rt_dup_xaxis,
        risk_table_full_grid=rt_full_grid,
        risk_table_header_bottom=rt_header_bottom,
        risk_table_colored_numbers=rt_colored_nums,
        risk_table_bordered=rt_bordered,
        risk_table_shaded=rt_shaded,
        risk_table_comma_thousands=rt_commas,
        panel_letter=panel_letter,
        panel_letter_inside=panel_letter_inside,
        title=title,
        difficulty_tags=tags,
    )
