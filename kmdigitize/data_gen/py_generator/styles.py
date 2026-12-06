"""Journal & statistical software visual presets (v1.5 + Sprint C) grounded in 207-figure real-world validation.

Supports 12 engines:
- py_nejm, py_lancet, py_jco, py_sas, py_stata, py_prism, py_monochrome, py_spss, py_acta_ortho
- Sprint C additions: py_ggplot_minimal, py_bmj, py_vintage_scan
Plus targeted Sprint C archetypes addressing every verified remaining Stage 1 & Stage 3 bottleneck:
- Spineless/borderless ggplot2/theme_minimal/BMJ panels
- Heavy translucent & hatched 95% CI ribbons occluding dashed/dotted curves
- Vintage 1990s monochrome/grayscale scans with geometric curve markers & zoomed CumInc
- In-panel negative distractors (colored top banners, embedded HR/summary tables with horizontal rules,
  arm-colored median/landmark drop-lines, and floating callout arrows)
- Hard Stage 1 risk tables (dense sub-tick columns, space-grouped EHR mega-cohorts, wrapped labels)
- Nelson-Aalen Cumulative Hazard (H(t) > 1.0) & Stata leading-decimal Y-axis ticks (.2, .4, .6, .8, 1)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np


SPRINT_C_ARCHETYPES: tuple[str, ...] = (
    "spineless_ggplot",
    "heavy_hatched_ci",
    "vintage_scan",
    "in_panel_distractors",
    "hard_risk_table",
    "cumhaz_stata",
)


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
    ci_style: Literal["none", "ribbon", "ribbon_outlined", "ribbon_heavy", "ribbon_hatched", "step", "step_tight"]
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
    spineless_mode: Literal["none", "minimal_grid", "ggplot_grey_spineless", "bmj_horizontal_grid"] = "none"
    is_cumhaz: bool = False
    stata_leading_dot_y: bool = False
    has_in_panel_summary_table: bool = False
    has_colored_top_banner: bool = False
    has_panel_callout_arrows: bool = False
    arm_colored_ref_lines: bool = False
    curve_data_markers: bool = False
    risk_table_space_thousands: bool = False
    vintage_scan_degradation: bool = False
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
    "py_ggplot_minimal": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"],
    "py_bmj": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"],
    "py_vintage_scan": ["#111111", "#262626", "#3D3D3D", "#1E1E1E", "#525252", "#2F2F2F"],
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

CUMHAZ_TITLES: list[str] = [
    "Cumulative Hazard",
    "Nelson-Aalen Cumulative Hazard Estimates",
    "Cumulative Hazard Function",
    "Cumulative Event Hazard",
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
    profile: str = "default",
    force_archetype: Optional[str] = None,
) -> PlotStyleConfig:
    """Sample a diverse v1.5 / Sprint C style mixing empirical presets + continuous domain randomization."""
    excluded = exclude_engines or set()

    # In Sprint C profile, sample one of the 6 high-leverage failure archetypes on ~72% of samples
    # (while preserving 28% pure broad baseline diversity so nothing regresses!).
    archetype = force_archetype
    if archetype is None and profile == "sprint_c" and rng.random() < 0.72:
        archetype = str(
            rng.choice(
                list(SPRINT_C_ARCHETYPES),
                p=[0.18, 0.18, 0.16, 0.20, 0.14, 0.14],
            )
        )

    all_engines = [
        ("py_nejm", 0.15),
        ("py_lancet", 0.12),
        ("py_jco", 0.11),
        ("py_sas", 0.11),
        ("py_stata", 0.08),
        ("py_prism", 0.08),
        ("py_spss", 0.07),
        ("py_acta_ortho", 0.07),
        ("py_monochrome", 0.06),
        ("py_ggplot_minimal", 0.06),
        ("py_bmj", 0.05),
        ("py_vintage_scan", 0.04),
    ]
    avail = [(e, w) for e, w in all_engines if e not in excluded]
    if not avail:
        avail = [("py_continuous", 1.0)]

    if archetype == "spineless_ggplot":
        cands = [e for e in ("py_ggplot_minimal", "py_bmj", "py_lancet", "py_continuous") if e not in excluded]
        engine = str(rng.choice(cands)) if cands else avail[0][0]
    elif archetype == "vintage_scan":
        cands = [e for e in ("py_vintage_scan", "py_monochrome") if e not in excluded]
        engine = str(rng.choice(cands)) if cands else avail[0][0]
    elif archetype == "cumhaz_stata":
        cands = [e for e in ("py_stata", "py_nejm", "py_ggplot_minimal", "py_continuous") if e not in excluded]
        engine = str(rng.choice(cands)) if cands else avail[0][0]
    elif rng.random() < continuous_prob and "py_continuous" not in excluded:
        engine = "py_continuous"
    elif hard_case and "py_monochrome" not in excluded and rng.random() < 0.18:
        engine = "py_monochrome"
    else:
        names = [e for e, _ in avail]
        weights = np.array([w for _, w in avail], dtype=np.float64)
        weights /= weights.sum()
        engine = str(rng.choice(names, p=weights))

    is_mono_engine = engine in ("py_monochrome", "py_vintage_scan")

    # Curve type + optional Nelson-Aalen Cumulative Hazard (H(t) > 1.0)
    is_cumhaz = False
    if archetype == "cumhaz_stata":
        if rng.random() < 0.58:
            curve_type: Literal["survival", "cuminc"] = "cuminc"
            is_cumhaz = True
        else:
            curve_type = "cuminc" if rng.random() < 0.35 else "survival"
    elif archetype == "vintage_scan":
        curve_type = "cuminc" if rng.random() < 0.55 else "survival"
    else:
        cuminc_p = 0.28 if profile == "sprint_c" else 0.24
        curve_type = "cuminc" if rng.random() < cuminc_p else "survival"
        if curve_type == "cuminc" and rng.random() < (0.14 if profile == "sprint_c" else 0.04):
            is_cumhaz = True

    if is_cumhaz:
        y_scale: Literal["proportion", "percent"] = "proportion"
    elif archetype == "cumhaz_stata":
        y_scale = "proportion"
    else:
        y_scale = "percent" if rng.random() < 0.45 else "proportion"

    percent_symbol = (y_scale == "percent") and (rng.random() < 0.45)
    decimal_comma = (y_scale == "proportion") and (not is_cumhaz) and (rng.random() < 0.07)
    spss_leading_dot = (engine == "py_spss") and (rng.random() < 0.45)
    stata_leading_dot_y = bool(
        y_scale == "proportion"
        and (not is_cumhaz)
        and (not decimal_comma)
        and (
            (archetype == "cumhaz_stata")
            or (engine == "py_stata" and rng.random() < 0.65)
            or (profile == "sprint_c" and rng.random() < 0.08)
        )
    )
    sparse_3_yticks = (engine == "py_prism") and (rng.random() < 0.45)
    y_mult = 100.0 if y_scale == "percent" else 1.0

    # Truncated y-axes for survival, zoomed cuminc (incl. vintage 0-10%/0-15%), and Nelson-Aalen cumhaz (>1.0)
    broken_y = False
    has_zoomed_inset = False
    if is_cumhaz:
        y_min = 0.0
        max_h_est = float(-np.log(max(min_surv, 0.04)))
        cap_choices = [c for c in (1.2, 1.5, 2.0, 2.5, 3.0) if c >= max(1.15, max_h_est * 1.08)]
        y_max = float(cap_choices[0]) if cap_choices else 3.0
    elif curve_type == "survival":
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
        if archetype == "vintage_scan" and max_cuminc < 0.30 and rng.random() < 0.75:
            # Classic 1990s osteoporosis zoomed 0-5% / 0-10% / 0-15% / 0-20% monochrome CumInc!
            nice_caps = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
            valid_caps = [c for c in nice_caps if c >= max_cuminc * 1.12]
            y_max = (valid_caps[0] if valid_caps else 0.35) * y_mult
        elif max_cuminc < 0.12 and rng.random() < 0.35:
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
        if (not is_mono_engine) and rng.random() < 0.55:
            rng.shuffle(pal)

    is_2x2_subgroup = (n_arms == 4) and (not is_mono_engine) and (rng.random() < (0.45 if hard_case else 0.25))
    if is_2x2_subgroup:
        colors = [pal[0], pal[1], pal[0], pal[1]]
        linestyles = ["solid", "solid", DISTINCT_LINESTYLES[1], DISTINCT_LINESTYLES[1]]
    elif is_mono_engine:
        colors = [pal[i % len(pal)] for i in range(n_arms)]
        linestyles = [DISTINCT_LINESTYLES[i % len(DISTINCT_LINESTYLES)] for i in range(n_arms)]
    elif archetype == "heavy_hatched_ci" and rng.random() < 0.60:
        # Pair heavy/hatched CI bands frequently with dashed & dotted curves!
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
    elif engine == "py_vintage_scan":
        base_lw = float(rng.uniform(0.95, 1.55))

    # Monochrome stroke-thickness variation (Osteoporosis International style!)
    if is_mono_engine and n_arms >= 2 and rng.random() < 0.45:
        lw_pool = [0.9, 1.2, 1.7, 2.4, 1.4, 2.0]
        linewidths = [lw_pool[i % len(lw_pool)] for i in range(n_arms)]
    else:
        linewidths = [base_lw] * n_arms

    if engine == "py_vintage_scan":
        font_family = str(rng.choice(["Times New Roman", "DejaVu Serif", "Georgia"]))
    else:
        font_family = str(rng.choice(FONT_POOL))
    font_size = float(rng.uniform(8.2, 10.6)) if engine == "py_vintage_scan" else float(rng.uniform(8.5, 11.5))
    fig_width_in = float(rng.uniform(6.2, 9.6))
    aspect = float(rng.uniform(0.64, 0.90))
    fig_height_in = fig_width_in * aspect
    dpi = int(rng.integers(100, 160)) if engine == "py_vintage_scan" else int(rng.integers(115, 220))

    # Spineless / borderless ggplot2 / theme_minimal / BMJ panel modes
    spineless_mode: Literal["none", "minimal_grid", "ggplot_grey_spineless", "bmj_horizontal_grid"] = "none"
    if archetype == "spineless_ggplot":
        if engine == "py_bmj":
            spineless_mode = "bmj_horizontal_grid"
        else:
            spineless_mode = str(
                rng.choice(["minimal_grid", "ggplot_grey_spineless", "bmj_horizontal_grid"], p=[0.42, 0.34, 0.24])
            )  # type: ignore[assignment]
    elif engine == "py_ggplot_minimal":
        spineless_mode = str(rng.choice(["minimal_grid", "ggplot_grey_spineless"], p=[0.55, 0.45]))  # type: ignore[assignment]
    elif engine == "py_bmj":
        spineless_mode = "bmj_horizontal_grid"
    elif profile == "sprint_c" and (not is_mono_engine) and rng.random() < 0.14:
        spineless_mode = str(
            rng.choice(["minimal_grid", "ggplot_grey_spineless", "bmj_horizontal_grid"], p=[0.45, 0.35, 0.20])
        )  # type: ignore[assignment]

    bg_color = "#EAF2F3" if (engine == "py_stata" and rng.random() < 0.72) else "#FFFFFF"
    is_ggplot_grey = spineless_mode == "ggplot_grey_spineless"
    if spineless_mode == "ggplot_grey_spineless":
        panel_bg_color = str(rng.choice(["#EBEBEB", "#E5E5E5"]))
    elif spineless_mode == "bmj_horizontal_grid":
        panel_bg_color = str(rng.choice(["#F2F6FA", "#F5F8FB", "#FFFFFF"]))
    elif spineless_mode == "minimal_grid":
        panel_bg_color = "#FFFFFF"
    elif engine == "py_acta_ortho" and rng.random() < 0.70:
        panel_bg_color = "#FDF3D7"  # Warm cream panel (Acta Orthopaedica)
    elif engine != "py_stata" and (not is_mono_engine) and rng.random() < 0.14:
        panel_bg_color = str(rng.choice(["#EBEBEB", "#E2E2E2"]))  # Classic ggplot2 grey panel
        is_ggplot_grey = True
    elif rng.random() < 0.08:
        panel_bg_color = "#F7F7F7"
    else:
        panel_bg_color = "#FFFFFF"

    spine_box = (
        spineless_mode == "none"
        and ((engine in ("py_sas", "py_stata", "py_acta_ortho") and rng.random() < 0.65) or (rng.random() < 0.25))
    )
    detached_axes = (spineless_mode == "none") and (not spine_box) and (engine == "py_acta_ortho" or rng.random() < 0.10)
    horizontal_y_title = (engine == "py_acta_ortho" and rng.random() < 0.65) or (spineless_mode == "bmj_horizontal_grid" and rng.random() < 0.45) or (rng.random() < 0.08)
    minor_ticks = bool((spineless_mode == "none") and rng.random() < (0.35 if hard_case else 0.20))
    tick_direction: Literal["out", "in"] = "in" if (engine == "py_sas" and rng.random() < 0.45) else "out"

    rotate_x_ticks = 90 if rng.random() < 0.08 else (45 if rng.random() < 0.08 else 0)
    rotate_y_ticks = 90 if (engine == "py_stata" and rng.random() < 0.55) or (rng.random() < 0.07) else 0

    if spineless_mode == "ggplot_grey_spineless" or is_ggplot_grey:
        grid_mode: Literal["none", "y_only", "both"] = "both"
        grid_color = "#FFFFFF"
        grid_alpha = 0.95
    elif spineless_mode == "minimal_grid":
        grid_mode = "both"
        grid_color = str(rng.choice(["#DCDCDC", "#D4D4D4", "#E2E2E2"]))
        grid_alpha = float(rng.uniform(0.75, 0.95))
    elif spineless_mode == "bmj_horizontal_grid":
        grid_mode = "y_only"
        grid_color = "#FFFFFF" if panel_bg_color != "#FFFFFF" else "#D8DFE6"
        grid_alpha = 0.92
    elif engine in ("py_lancet", "py_stata", "py_spss"):
        grid_mode = str(rng.choice(["y_only", "both", "none"], p=[0.48, 0.25, 0.27]))  # type: ignore[assignment]
        grid_color = str(rng.choice(["#DCDCDC", "#CCCCCC", "#E5E5E5"]))
        grid_alpha = float(rng.uniform(0.5, 0.9))
    else:
        grid_mode = str(rng.choice(["none", "y_only", "both"], p=[0.62, 0.24, 0.14]))  # type: ignore[assignment]
        grid_color = str(rng.choice(["#DCDCDC", "#CCCCCC", "#E5E5E5"]))
        grid_alpha = float(rng.uniform(0.5, 0.9))

    # Vintage geometric curve markers (o, ^, s, D) along monochrome 1990s curves
    curve_data_markers = bool(
        is_mono_engine and (archetype == "vintage_scan" or engine == "py_vintage_scan") and rng.random() < 0.65
    )

    # Censoring marks — including per-arm heterogeneous markers (CheckMate 816: o vs +!)
    censor_drawn = bool(rng.random() < (0.40 if curve_data_markers else 0.78))
    hetero_censor = censor_drawn and n_arms >= 2 and (engine == "py_nejm" or rng.random() < 0.25)
    if hetero_censor:
        hetero_pool = ["o", "+", "|", "up", "o", "+"]
        censor_styles = [hetero_pool[i % len(hetero_pool)] for i in range(n_arms)]
    else:
        single_cs = str(rng.choice(["|", "up", "down", "+", "o", "."], p=[0.26, 0.20, 0.10, 0.26, 0.12, 0.06]))
        censor_styles = [single_cs] * n_arms
    censor_black = bool((engine in ("py_sas", "py_prism") or is_mono_engine) and rng.random() < 0.30)
    censor_size = float(rng.uniform(3.4, 6.2))

    # Confidence intervals — expanded in Sprint C with heavy translucent, hatched, & tight step CIs!
    if archetype == "heavy_hatched_ci":
        has_ci = not has_zoomed_inset
    else:
        ci_prob = 0.48 if n_arms == 1 else (0.44 if (hard_case or profile == "sprint_c") else 0.26)
        has_ci = bool((not has_zoomed_inset) and rng.random() < ci_prob)

    if has_ci:
        if archetype == "heavy_hatched_ci":
            ci_style: Literal["none", "ribbon", "ribbon_outlined", "ribbon_heavy", "ribbon_hatched", "step", "step_tight"] = str(
                rng.choice(["ribbon_heavy", "ribbon_hatched", "ribbon_outlined", "step_tight"], p=[0.40, 0.30, 0.15, 0.15])
            )  # type: ignore[assignment]
        elif engine == "py_acta_ortho" and rng.random() < 0.55:
            ci_style = "ribbon_outlined"
        elif profile == "sprint_c":
            ci_style = str(
                rng.choice(
                    ["ribbon", "ribbon_outlined", "ribbon_heavy", "ribbon_hatched", "step", "step_tight"],
                    p=[0.26, 0.14, 0.20, 0.14, 0.16, 0.10],
                )
            )  # type: ignore[assignment]
        else:
            ci_style = str(
                rng.choice(["ribbon", "ribbon_outlined", "step"], p=[0.45, 0.20, 0.35] if hard_case else [0.55, 0.15, 0.30])
            )  # type: ignore[assignment]
    else:
        ci_style = "none"

    if ci_style == "ribbon_heavy":
        ci_alpha = float(rng.uniform(0.30, 0.46))
    elif ci_style == "ribbon_hatched":
        ci_alpha = float(rng.uniform(0.14, 0.26))
    elif is_mono_engine:
        ci_alpha = float(rng.uniform(0.22, 0.34))
    else:
        ci_alpha = float(rng.uniform(0.14, 0.30))

    # Median lines, full-width 50% ref line, vertical bands, landmark drops, extrapolations, and arm-colored guides
    in_panel_dist_mode = archetype == "in_panel_distractors"
    has_landmark_drops = bool(
        (not has_zoomed_inset)
        and curve_type == "survival"
        and rng.random() < (0.50 if in_panel_dist_mode else (0.30 if hard_case else 0.18))
    )
    has_median = bool(
        (not has_landmark_drops)
        and (not has_zoomed_inset)
        and curve_type == "survival"
        and rng.random() < (0.75 if in_panel_dist_mode else (0.28 if profile == "sprint_c" else 0.22))
    )
    median_mode: Literal["none", "hv", "h", "v"] = (
        str(rng.choice(["hv", "h", "v"], p=[0.65, 0.20, 0.15])) if has_median else "none"  # type: ignore[assignment]
    )
    arm_colored_ref_lines = bool(
        (has_median or has_landmark_drops)
        and (not is_mono_engine)
        and rng.random() < (0.65 if in_panel_dist_mode else (0.35 if profile == "sprint_c" else 0.12))
    )
    has_full_h50_ref = bool(
        (not has_median) and (not has_zoomed_inset) and curve_type == "survival"
        and (y_min < 0.5 * y_mult < y_max)
        and rng.random() < (0.35 if in_panel_dist_mode else (0.20 if hard_case else 0.12))
    )
    has_vertical_bands = bool((not has_zoomed_inset) and (not is_ggplot_grey) and rng.random() < (0.16 if hard_case else 0.10))
    has_extrap = bool((not has_zoomed_inset) and hard_case and rng.random() < 0.18)

    # Sprint C bold in-panel negative distractors (anti-spurious-arm supervision in nuisance_mask!)
    has_in_panel_summary_table = bool(
        (not has_zoomed_inset)
        and n_arms >= 2
        and rng.random() < (0.75 if in_panel_dist_mode else (0.24 if profile == "sprint_c" else 0.06))
    )
    has_colored_top_banner = bool(
        (not has_zoomed_inset)
        and rng.random() < (0.65 if in_panel_dist_mode else (0.22 if profile == "sprint_c" else 0.05))
    )
    has_panel_callout_arrows = bool(
        (not has_zoomed_inset)
        and n_arms >= 2
        and rng.random() < (0.50 if in_panel_dist_mode else (0.18 if profile == "sprint_c" else 0.05))
    )

    # Legend modes — now including swatch-free pharma/NEJM/NICE modes!
    if has_zoomed_inset:
        legend_mode: Literal[
            "inside", "top", "right", "bottom", "direct_floating", "direct_arrow", "colored_text_only", "text_linetype_only", "none"
        ] = "direct_floating"
    elif is_mono_engine and n_arms == 2 and rng.random() < 0.35:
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
    has_inset = bool((not has_zoomed_inset) and (not has_in_panel_summary_table) and rng.random() < (0.62 if hard_case else 0.45))
    if has_inset:
        inset_style: Literal["none", "hr_text", "booktabs_table"] = (
            "booktabs_table"
            if (n_arms >= 2 and (not has_colored_top_banner) and rng.random() < 0.32)
            else "hr_text"
        )
    else:
        inset_style = "none"
    inset_overlaps = bool(inset_style == "hr_text" and hard_case and rng.random() < 0.40)

    # Risk table (below x-axis OR SAS inside-panel above x-axis!)
    has_risk_table = True if archetype == "hard_risk_table" else bool(rng.random() < 0.72)
    if legend_mode == "none":
        has_risk_table = True  # Must have risk table if arms are only named there

    if has_risk_table:
        if (
            archetype != "hard_risk_table"
            and (engine == "py_sas" or (is_mono_engine and legend_mode == "text_linetype_only") or rng.random() < 0.08)
            and rng.random() < 0.55
        ):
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
        elif archetype == "hard_risk_table":
            rt_label_mode = "text"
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
        and (not is_mono_engine)
        and (rt_label_mode == "none_colored" or rng.random() < 0.18)
    )
    rt_bordered = bool(rt_place == "below" and risk_style != "excel_blue_shaded" and (not rt_full_grid) and (engine == "py_sas" or rng.random() < 0.25))
    rt_shaded = bool(rt_place == "below" and risk_style != "excel_blue_shaded" and rng.random() < 0.20)
    # Space-grouped thousands (e.g., "215 814", "1 030 088") for European/NEJM/EHR mega-cohorts vs comma-grouped
    rt_space_thousands = bool(
        max_n_init >= 10000
        and rng.random() < (0.75 if (archetype == "hard_risk_table" or profile == "sprint_c") else 0.35)
    )
    rt_commas = bool((not rt_space_thousands) and max_n_init >= 1000 and rng.random() < 0.75)

    vintage_scan_degradation = bool(
        archetype == "vintage_scan"
        or engine == "py_vintage_scan"
        or (engine == "py_monochrome" and profile == "sprint_c" and rng.random() < 0.50)
    )

    # Occasional panel letter (from multi-panel user screenshots!)
    if rng.random() < 0.35:
        panel_letter = str(rng.choice(["A", "B", "C", "A.", "(a)", "(b)", "G."]))
        panel_letter_inside = bool(rng.random() < 0.25)
    else:
        panel_letter = ""
        panel_letter_inside = False

    if is_cumhaz:
        title = str(rng.choice(CUMHAZ_TITLES))
    else:
        title = str(rng.choice(CUMINC_TITLES if curve_type == "cuminc" else SURVIVAL_TITLES))
    if inset_style == "booktabs_table" or has_colored_top_banner:
        title = ""  # Avoid double-title clutter when booktabs table or in-panel colored top banner is drawn

    tags: list[str] = []
    if is_mono_engine:
        tags.append("monochrome")
    if is_2x2_subgroup:
        tags.append("2x2_color_linetype")
    if curve_type == "cuminc":
        tags.append("cuminc")
    if is_cumhaz:
        tags.append("cumhaz_gt1")
    if stata_leading_dot_y:
        tags.append("stata_leading_dot_y")
    if spineless_mode != "none":
        tags.append(f"spineless_{spineless_mode}")
    if y_min > 0 or (not is_cumhaz and y_max < y_mult):
        tags.append("truncated_y")
    if broken_y:
        tags.append("broken_y")
    if detached_axes:
        tags.append("detached_axes")
    if has_ci:
        tags.append(f"ci_{ci_style}")
    if has_landmark_drops:
        tags.append("landmark_drops")
    if arm_colored_ref_lines:
        tags.append("arm_colored_ref_lines")
    if has_in_panel_summary_table:
        tags.append("in_panel_summary_table")
    if has_colored_top_banner:
        tags.append("colored_top_banner")
    if has_panel_callout_arrows:
        tags.append("panel_callout_arrows")
    if curve_data_markers:
        tags.append("curve_data_markers")
    if rt_space_thousands:
        tags.append("space_grouped_thousands")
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
    if archetype:
        tags.append(f"sprint_c_{archetype}")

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
        spineless_mode=spineless_mode,
        is_cumhaz=is_cumhaz,
        stata_leading_dot_y=stata_leading_dot_y,
        has_in_panel_summary_table=has_in_panel_summary_table,
        has_colored_top_banner=has_colored_top_banner,
        has_panel_callout_arrows=has_panel_callout_arrows,
        arm_colored_ref_lines=arm_colored_ref_lines,
        curve_data_markers=curve_data_markers,
        risk_table_space_thousands=rt_space_thousands,
        vintage_scan_degradation=vintage_scan_degradation,
        difficulty_tags=tags,
    )
