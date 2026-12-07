"""Closed-loop QC overlay rendering and R/Stata-ready bundle export."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.ml.stage2_ocr.calibration import y_scale_divisor
from kmdigitize.stages.state import DigitizationState, _effective_curve_type


def render_qc_overlay(
    state: DigitizationState,
    show_digitized: bool = True,
    show_reconstructed: bool = True,
    show_panel_box: bool = True,
    show_censor_marks: bool = True,
) -> Image.Image:
    """Render closed-loop QC overlay re-plotting digitized & reconstructed IPD curves over the original figure.

    Canvas geometry (figsize, dpi, limits, title, margins) stays strictly identical across all layer
    toggles so toggling layers on/off in the UI performs an exact pixel-locked A/B comparison.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_arr = np.asarray(state.image.convert("RGB"))
    h, w = img_arr.shape[:2]
    fig, ax = plt.subplots(figsize=(max(7.0, w / 120.0), max(5.0, h / 120.0)), dpi=140)
    ax.imshow(img_arr)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    palette = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#7B2CBF", "#264653"]
    refit_styles = ["--", "-.", ":", (0, (5, 2, 1, 2)), (0, (3, 1, 1, 1)), "--"]
    if show_panel_box and state.layout is not None:
        p = state.layout.plot_panel
        ax.add_patch(
            plt.Rectangle((p.x1, p.y1), p.width, p.height, fill=False, edgecolor="#00B4D8", linewidth=1.2, linestyle=":")
        )

    match_by_arm = {m.arm_id: m for m in state.arm_matches}
    color_by_arm_id: dict[int, str] = {}
    style_by_arm_id: dict[int, object] = {}

    # Plot digitized step curves + censoring ticks using matched display labels
    for idx, arm in enumerate(state.extracted_arms):
        col = palette[idx % len(palette)]
        color_by_arm_id[arm.arm_id] = col
        style_by_arm_id[arm.arm_id] = refit_styles[idx % len(refit_styles)]
        m = match_by_arm.get(arm.arm_id)
        disp_lbl = m.arm_label if m is not None else arm.label
        if show_digitized and arm.steps_px:
            xs = [pt[0] for pt in arm.steps_px]
            ys = [pt[1] for pt in arm.steps_px]
            ax.step(xs, ys, where="post", color=col, linewidth=2.6, alpha=0.65, label=f"Digitized: {disp_lbl}")
        if show_digitized and show_censor_marks and arm.censor_px:
            cxs = [pt[0] for pt in arm.censor_px]
            cys = [pt[1] for pt in arm.censor_px]
            ax.scatter(cxs, cys, marker="+", s=34, color=col, linewidths=1.2, zorder=5)

    # Overlay Reconstructed IPD Kaplan-Meier curves in matching arm colours with distinct dashed/dash-dot styles!
    if show_reconstructed and state.calibration is not None and state.arm_results_constrained:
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
            arm_col = color_by_arm_id.get(res.arm_id, palette[idx % len(palette)])
            arm_ls = style_by_arm_id.get(res.arm_id, refit_styles[idx % len(refit_styles)])
            ax.step(px_x, px_y, where="post", color="white", linewidth=2.4, linestyle="-", alpha=0.55, zorder=6)
            ax.step(
                px_x,
                px_y,
                where="post",
                color=arm_col,
                linewidth=1.5,
                linestyle=arm_ls,
                alpha=0.98,
                zorder=7,
                label=f"Reconstructed IPD: {res.arm_label} (MAE={res.km_mae:.4f})",
            )

    status_tag = "NEEDS REVIEW" if state.needs_review else "OK"
    title = f"KMDigitize QC [{state.source_kind} | {_effective_curve_type(state)} | {status_tag}]"
    ax.set_title(title, fontsize=10, pad=6)
    handles, _labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.8)

    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf, mode="RGB")


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None so JSON output is strictly RFC-8259 valid (m15)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _surv_to_display_scale(val: float, eff_curve_type: str) -> float:
    """Map survival probability S in [0, 1] to display scale: S (survival), 1-S (cuminc), or -ln(S) (cumhaz)."""
    if not math.isfinite(val):
        return float("nan")
    if eff_curve_type == "cumhaz":
        return float(-math.log(max(val, 1e-12)))
    if eff_curve_type == "cuminc":
        return float(1.0 - val)
    return float(val)


def export_outputs(state: DigitizationState, out_dir: Path | str) -> dict[str, Path]:
    """Export digitized curves, R/Stata-ready IPD CSV, summary stats JSON/CSVs, and QC overlay PNG."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # 1. Digitized step curves CSV
    curve_rows: list[dict[str, object]] = []
    match_by_arm = {m.arm_id: m for m in state.arm_matches}
    for arm in state.extracted_arms:
        m = match_by_arm.get(arm.arm_id)
        lbl = m.arm_label if m is not None else arm.label
        for idx in range(len(arm.times)):
            px_x, px_y = arm.steps_px[idx] if idx < len(arm.steps_px) else (float("nan"), float("nan"))
            curve_rows.append(
                {
                    "arm_id": arm.arm_id,
                    "arm_label": lbl,
                    "time": float(arm.times[idx]),
                    "value": float(arm.values[idx]),
                    "pixel_x": px_x,
                    "pixel_y": px_y,
                }
            )
    curves_path = out / "curves.csv"
    pd.DataFrame(curve_rows).to_csv(curves_path, index=False)
    written["curves_csv"] = curves_path

    # 2. Reconstructed IPD CSV (directly ready for R survival::survfit, Stata stset, or Python lifelines)
    # For mega-cohorts (> 200,000 rows, e.g. national EHR studies), export an exact grouped-weight CSV
    # (`ipd_weighted.csv`, ~20 KB) plus gzip-compressed row-level `ipd.csv.gz` (~4 MB vs >200 MB uncompressed).
    _LARGE_IPD_ROWS = 200_000
    if state.ipd_constrained is not None:
        if len(state.ipd_constrained) > _LARGE_IPD_ROWS:
            ipd_gz_path = out / "ipd.csv.gz"
            state.ipd_constrained.to_csv(ipd_gz_path, index=False, compression="gzip")
            written["ipd_csv_gz"] = ipd_gz_path
            grp_cols = [c for c in ("arm_id", "arm_label", "time", "status") if c in state.ipd_constrained.columns]
            weighted_df = (
                state.ipd_constrained.groupby(grp_cols, sort=True, dropna=False)
                .size()
                .reset_index(name="weight")
            )
            ipd_w_path = out / "ipd_weighted.csv"
            weighted_df.to_csv(ipd_w_path, index=False)
            written["ipd_weighted_csv"] = ipd_w_path
        else:
            ipd_path = out / "ipd.csv"
            state.ipd_constrained.to_csv(ipd_path, index=False)
            written["ipd_csv"] = ipd_path
    if state.ipd_guyot is not None:
        if len(state.ipd_guyot) > _LARGE_IPD_ROWS:
            ipd_g_path = out / "ipd_guyot.csv.gz"
            state.ipd_guyot.to_csv(ipd_g_path, index=False, compression="gzip")
            written["ipd_guyot_csv_gz"] = ipd_g_path
        else:
            ipd_g_path = out / "ipd_guyot.csv"
            state.ipd_guyot.to_csv(ipd_g_path, index=False)
            written["ipd_guyot_csv"] = ipd_g_path

    # 3. Summary stats (arms CSV, pairwise CSV, full structured JSON)
    # M19 fix: honour effective curve type ('cumhaz' -> H(t) = -ln S(t), 'cuminc' -> F(t) = 1 - S(t), 'survival' -> S(t))
    eff_ct = _effective_curve_type(state)
    is_cumhaz = eff_ct == "cumhaz"
    is_cuminc = eff_ct == "cuminc"
    reverses_bounds = is_cumhaz or is_cuminc
    lm_prefix = "H" if is_cumhaz else ("F" if is_cuminc else "S")
    fit_by_arm_id = {r.arm_id: r for r in state.arm_results_constrained}
    arm_rows: list[dict[str, object]] = []
    arm_json_rows: list[dict[str, object]] = []
    for st in state.arm_summaries:
        fit_r = fit_by_arm_id.get(st.arm_id)
        row: dict[str, object] = {
            "arm_id": st.arm_id,
            "arm_label": st.arm_label,
            "n": st.n,
            "events": st.events,
            "censored": st.censored,
            "median": st.median,
            "median_ci_lower": st.median_ci_lower,
            "median_ci_upper": st.median_ci_upper,
            "rmst": st.rmst,
            "rmst_tau": st.rmst_tau,
            "km_mae": (float(fit_r.km_mae) if fit_r is not None else None),
            "risk_table_mae": (
                float(fit_r.risk_table_mae)
                if (fit_r is not None and fit_r.risk_table_mae is not None)
                else None
            ),
        }
        lm_json: dict[str, dict[str, float]] = {}
        for lt, (sv, ci_lo, ci_hi) in sorted(st.landmarks.items()):
            val_out = _surv_to_display_scale(sv, eff_ct)
            lo_out = _surv_to_display_scale(ci_hi if reverses_bounds else ci_lo, eff_ct)
            hi_out = _surv_to_display_scale(ci_lo if reverses_bounds else ci_hi, eff_ct)
            row[f"landmark_{lm_prefix}_{lt:g}"] = val_out
            row[f"landmark_{lm_prefix}_{lt:g}_ci_lower"] = lo_out
            row[f"landmark_{lm_prefix}_{lt:g}_ci_upper"] = hi_out
            lm_json[f"{lt:g}"] = {"estimate": val_out, "ci_lower": lo_out, "ci_upper": hi_out}

        ens = state.ensemble_results.get(st.arm_id)
        if ens is not None:
            row["ens_median_p05"] = ens.median_p05
            row["ens_median_p50"] = ens.median_p50
            row["ens_median_p95"] = ens.median_p95
            row["ens_rmst_p05"] = ens.rmst_p05
            row["ens_rmst_p50"] = ens.rmst_p50
            row["ens_rmst_p95"] = ens.rmst_p95
        arm_rows.append(row)
        jrow = dict(row)
        jrow["landmarks"] = lm_json
        if ens is not None and ens.landmark_intervals:
            jrow["ens_landmark_intervals"] = {
                f"{lt:g}": {
                    "p05": _surv_to_display_scale(p95 if reverses_bounds else p05, eff_ct),
                    "p50": _surv_to_display_scale(p50, eff_ct),
                    "p95": _surv_to_display_scale(p05 if reverses_bounds else p95, eff_ct),
                }
                for lt, (p05, p50, p95) in sorted(ens.landmark_intervals.items())
            }
        arm_json_rows.append(jrow)
    if arm_rows:
        arms_csv = out / "summary_arms.csv"
        pd.DataFrame(arm_rows).to_csv(arms_csv, index=False)
        written["summary_arms_csv"] = arms_csv

    # m15 fix: key pairwise ensemble intervals by (ref_arm_id, comp_arm_id) so duplicate labels never collide
    ens_hr_by_pair_id = {
        (e.ref_arm_id, e.comp_arm_id): e for e in state.ensemble_pairwise_hrs
    }
    ens_hr_by_pair_lbl = {
        (e.ref_arm_label, e.comp_arm_label): e for e in state.ensemble_pairwise_hrs
    }
    pw_rows: list[dict[str, object]] = []
    for c in state.pairwise_comparisons:
        prow: dict[str, object] = {
            "ref_arm_id": c.ref_arm_id,
            "ref_arm_label": c.ref_arm_label,
            "comp_arm_id": c.comp_arm_id,
            "comp_arm_label": c.comp_arm_label,
            "hazard_ratio": c.hazard_ratio,
            "hr_ci_lower": c.hr_ci_lower,
            "hr_ci_upper": c.hr_ci_upper,
            "cox_p_value": c.cox_p_value,
            "cox_converged": c.cox_converged,
            "cox_separated": c.cox_separated,
            "logrank_chi2": c.logrank_chi2,
            "logrank_p_value": c.logrank_p_value,
        }
        ehr = ens_hr_by_pair_id.get((c.ref_arm_id, c.comp_arm_id)) or ens_hr_by_pair_lbl.get(
            (c.ref_arm_label, c.comp_arm_label)
        )
        if ehr is not None:
            prow["ens_hr_p05"] = ehr.hr_p05
            prow["ens_hr_p50"] = ehr.hr_p50
            prow["ens_hr_p95"] = ehr.hr_p95
            prow["ens_log_hr_std"] = ehr.log_hr_std
        pw_rows.append(prow)
    if pw_rows:
        pw_csv = out / "summary_pairwise.csv"
        pd.DataFrame(pw_rows).to_csv(pw_csv, index=False)
        written["summary_pairwise_csv"] = pw_csv

    summary_payload = {
        "source_path": str(state.source_path) if state.source_path is not None else None,
        "source_kind": state.source_kind,
        "curve_type": state.curve_type,
        "effective_curve_type": eff_ct,
        "start_time": state.start_time,
        "deskew_angle_deg": state.deskew_angle_deg,
        "needs_review": state.needs_review,
        "review_reasons": list(state.review_reasons),
        "edit_provenance": list(state.edit_provenance),
        "warnings": state.warnings,
        "calibration": (
            {
                "y_scale": state.calibration.y_scale,
                "x_residual_px": state.calibration.x_residual_px,
                "y_residual_px": state.calibration.y_residual_px,
                "x_inliers": state.calibration.x_inliers,
                "y_inliers": state.calibration.y_inliers,
                "is_cumhaz": bool(getattr(state.calibration, "is_cumhaz", False)),
                "is_fallback": bool(state.calibration.is_fallback),
            }
            if state.calibration is not None
            else None
        ),
        "risk_table": (
            {
                "timepoints": [float(t) for t in state.risk_table.timepoints],
                "rows": [
                    {
                        "label": str(lbl),
                        "counts": [int(c) if c is not None else None for c in row],
                    }
                    for lbl, row in zip(state.risk_table.row_labels, state.risk_table.n_risk_matrix)
                ],
            }
            if state.risk_table is not None and state.risk_table.n_risk_matrix
            else None
        ),
        "arm_matches": [
            {
                "arm_id": m.arm_id,
                "arm_label": m.arm_label,
                "risk_row_idx": m.risk_row_idx,
                "risk_row_label": m.risk_row_label,
                "match_confidence": m.match_confidence,
                "match_reason": m.match_reason,
                "needs_review": m.needs_review,
            }
            for m in state.arm_matches
        ],
        "direct_curve_summaries": [
            {
                "arm_id": ds.arm_id,
                "arm_label": ds.arm_label,
                "median": ds.median,
                "rmst": ds.rmst,
                "rmst_tau": ds.rmst_tau,
                "landmarks": {
                    f"{k:g}": _surv_to_display_scale(v, eff_ct) for k, v in ds.landmarks.items()
                },
            }
            for ds in state.direct_curve_summaries
        ],
        "arm_summaries": arm_json_rows,
        "pairwise_comparisons": pw_rows,
        "ensemble_pairwise_hrs": [
            {
                "ref_arm_id": e.ref_arm_id,
                "comp_arm_id": e.comp_arm_id,
                "ref_arm_label": e.ref_arm_label,
                "comp_arm_label": e.comp_arm_label,
                "hr_p05": e.hr_p05,
                "hr_p50": e.hr_p50,
                "hr_p95": e.hr_p95,
                "log_hr_std": e.log_hr_std,
            }
            for e in state.ensemble_pairwise_hrs
        ],
    }
    summary_json = out / "summary.json"
    summary_json.write_text(
        json.dumps(_sanitize_json_value(summary_payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    written["summary_json"] = summary_json

    # 4. Closed-loop visual QC overlay PNG
    qc_path = out / "qc_overlay.png"
    render_qc_overlay(state).save(qc_path)
    written["qc_overlay_png"] = qc_path
    return written
