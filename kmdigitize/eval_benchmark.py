"""Offline External Blind-Validation & Benchmark Harness (`kmdigitize-eval`).

Evaluates KMDigitize automatically (Tier A zero-touch auto + Tier B metadata-assisted
apples-to-apples HR comparison) and optionally scores saved Human-in-the-Loop (HITL)
exports against a canonical ground-truth manifest (`ground_truth.json`).

Supports:
  - Full-curve fidelity vs. digitized reference CSVs (S(t)/F(t) MAE, max error, RMST diff,
    X-span coverage, auto curve-type detection rate, partial reference arm matching).
  - Printed risk-table OCR accuracy (row-count exact, timepoint recall, cell exact-match rate,
    cell MAE, starting N exact rate).
  - Multi-comparison 3-way / 4-way HR evaluation: Published effect vs. WPD+Guyot baseline vs.
    KMDigitize Auto (Tier A & Tier B) vs. optional KMDigitize HITL (`--hitl-dir`), stratified
    by domain (`oncology`, `osteoporosis`, `hip_implants`), plot type (`survival` vs `cuminc`),
    and effect type (`HR`-only headline vs. `HR + RR`).

Usage:
    # Create a starter ground_truth.json template:
    kmdigitize-eval --init-template benchmarks/external_blind/ground_truth.json

    # Run full blind Auto evaluation (Tier A zero-touch + Tier B metadata-assisted HR):
    kmdigitize-eval benchmarks/external_blind/ground_truth.json --out-dir outputs/eval_blind_auto

    # Add optional 4-way HITL comparison:
    kmdigitize-eval benchmarks/external_blind/ground_truth.json --out-dir outputs/eval_blind_auto \\
        --hitl-dir outputs/eval_blind_hitl

    # Score saved predictions only (no ML inference):
    kmdigitize-eval benchmarks/external_blind/ground_truth.json --pred-dir outputs/eval_blind_hitl \\
        --out-dir outputs/eval_blind_hitl_report
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from kmdigitize.pipeline import KMDigitizePipeline, _text_similarity, export_outputs
from kmdigitize.reconstruction.guyot import reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import compute_study_summary, cox_ph_two_arms


_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))


@dataclass
class ComparisonEvalRecord:
    """One pairwise published effect comparison (supports multi-arm trials with >1 HR)."""

    figure_id: str
    domain: str
    sub_domain: str
    study: str
    active_arm: str
    ref_arm: str
    effect_type: str = "HR"
    published_effect: float = float("nan")
    published_ci_lo: Optional[float] = None
    published_ci_hi: Optional[float] = None
    wpd_hr: Optional[float] = None
    wpd_log_abs_err: Optional[float] = None
    wpd_rel_err_pct: Optional[float] = None
    wpd_in_pub_ci: Optional[bool] = None
    auto_tier_a_hr: Optional[float] = None
    auto_tier_a_log_abs_err: Optional[float] = None
    auto_tier_a_rel_err_pct: Optional[float] = None
    auto_tier_a_in_pub_ci: Optional[bool] = None
    auto_tier_b_hr: Optional[float] = None
    auto_tier_b_log_abs_err: Optional[float] = None
    auto_tier_b_rel_err_pct: Optional[float] = None
    auto_tier_b_in_pub_ci: Optional[bool] = None
    hitl_hr: Optional[float] = None
    hitl_log_abs_err: Optional[float] = None
    hitl_rel_err_pct: Optional[float] = None
    hitl_in_pub_ci: Optional[bool] = None


@dataclass
class FigureEvalMetrics:
    """Quantitative accuracy and diagnostic metrics for one evaluated external figure."""

    figure_id: str
    source_image: str
    mode: str                                 # "auto" or "saved_pred"
    domain: str = "unknown"
    sub_domain: str = "unknown"
    study: str = ""
    source_kind: str = "unknown"
    gt_curve_type: str = "survival"
    pred_curve_type: Optional[str] = None
    curve_type_exact: Optional[bool] = None
    has_inset: bool = False
    has_printed_risk_table: bool = False
    partial_ref_arms: bool = False
    gt_n_arms: int = 0
    gt_n_ref_curves: int = 0
    pred_n_arms: int = 0
    arm_count_exact: bool = False
    x_residual_px: Optional[float] = None
    y_residual_px: Optional[float] = None
    needs_review: bool = False
    # Full-curve fidelity vs reference CSVs
    curve_mae: Optional[float] = None
    curve_max_err: Optional[float] = None
    curve_rmst_abs_diff: Optional[float] = None
    curve_rmst_rel_pct: Optional[float] = None
    x_span_coverage: Optional[float] = None
    # Landmark & median accuracy
    direct_landmark_mae: Optional[float] = None
    ipd_landmark_mae: Optional[float] = None
    direct_median_ae: Optional[float] = None
    ipd_median_ae: Optional[float] = None
    n_init_exact_frac: Optional[float] = None
    ipd_refit_km_mae: Optional[float] = None
    # Risk-table OCR accuracy (populated when ground-truth risk_table is present)
    rt_detected: Optional[bool] = None
    rt_row_count_exact: Optional[bool] = None
    rt_timepoint_recall: Optional[float] = None
    rt_cell_exact_rate: Optional[float] = None
    rt_cell_mae: Optional[float] = None
    rt_n0_exact_rate: Optional[float] = None
    # Primary comparison HR metrics (backward-compatible fields + Tier B / WPD / HITL)
    effect_type: Optional[str] = None
    gt_hr: Optional[float] = None
    wpd_hr: Optional[float] = None
    pred_hr: Optional[float] = None                  # Tier A (zero-touch auto) or saved_pred HR
    log_hr_abs_err: Optional[float] = None
    hr_rel_err_pct: Optional[float] = None
    tier_b_hr: Optional[float] = None                # Tier B (auto curve + unprinted paper N/events)
    tier_b_log_hr_abs_err: Optional[float] = None
    tier_b_hr_rel_err_pct: Optional[float] = None
    hitl_hr: Optional[float] = None
    hitl_curve_mae: Optional[float] = None
    elapsed_s: float = 0.0
    qc_plot: Optional[str] = None
    error: Optional[str] = None
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Curve Loading, Evaluation, and Matching Helpers
# ---------------------------------------------------------------------------

def evaluate_step_curve(
    times: np.ndarray,
    values: np.ndarray,
    t_grid: np.ndarray,
    curve_type: str = "survival",
) -> np.ndarray:
    """Evaluate a right-continuous step curve (times, values) on `t_grid`."""
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if t.size == 0 or v.size == 0:
        return np.full_like(t_grid, np.nan, dtype=np.float64)
    if curve_type == "cuminc":
        order = np.lexsort((v, t))
        v0 = 0.0
    else:
        order = np.lexsort((-v, t))
        v0 = 1.0
    t = t[order]
    v = v[order]
    idx = np.searchsorted(t, t_grid, side="right") - 1
    out = np.empty_like(t_grid, dtype=np.float64)
    before = idx < 0
    out[before] = v0
    out[~before] = v[np.clip(idx[~before], 0, v.size - 1)]
    return out


def compute_curve_agreement(
    t_ref: np.ndarray,
    v_ref: np.ndarray,
    t_pred: np.ndarray,
    v_pred: np.ndarray,
    curve_type: str = "survival",
    n_grid: int = 500,
) -> dict[str, float]:
    """Compute full-curve L1 MAE, max error, RMST diff, and X-span coverage over overlapping range."""
    if t_ref.size < 2 or t_pred.size < 2:
        return {
            "mae": float("nan"),
            "max_err": float("nan"),
            "rmst_abs_diff": float("nan"),
            "rmst_rel_pct": float("nan"),
            "x_span_coverage": 0.0,
        }
    t_ref_max = float(np.max(t_ref))
    t_pred_max = float(np.max(t_pred))
    if t_ref_max <= 1e-9 or t_pred_max <= 1e-9:
        return {
            "mae": float("nan"),
            "max_err": float("nan"),
            "rmst_abs_diff": float("nan"),
            "rmst_rel_pct": float("nan"),
            "x_span_coverage": 0.0,
        }
    tau = min(t_ref_max, t_pred_max)
    cov = float(tau / t_ref_max)
    t_grid = np.linspace(0.0, tau, n_grid, dtype=np.float64)
    vr = evaluate_step_curve(t_ref, v_ref, t_grid, curve_type=curve_type)
    vp = evaluate_step_curve(t_pred, v_pred, t_grid, curve_type=curve_type)
    diff = np.abs(vp - vr)
    mae = float(np.mean(diff))
    max_err = float(np.max(diff))
    sr = (1.0 - vr) if curve_type == "cuminc" else vr
    sp = (1.0 - vp) if curve_type == "cuminc" else vp
    rmst_r = float(_TRAPZ(sr, t_grid))
    rmst_p = float(_TRAPZ(sp, t_grid))
    rmst_diff = abs(rmst_p - rmst_r)
    rmst_rel = 100.0 * rmst_diff / max(rmst_r, 1e-6)
    return {
        "mae": mae,
        "max_err": max_err,
        "rmst_abs_diff": rmst_diff,
        "rmst_rel_pct": rmst_rel,
        "x_span_coverage": cov,
    }


def _load_ref_curves(
    fig_spec: dict[str, Any],
    base_dir: Optional[Path],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load normalized [0,1] reference curves keyed by GT arm label."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if base_dir is None:
        return out
    for arm in fig_spec.get("arms") or []:
        rel = arm.get("ref_curve_csv")
        if not rel:
            continue
        p = base_dir / str(rel)
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if "time" in df.columns and "value" in df.columns:
            t = df["time"].to_numpy(dtype=np.float64)
            v = df["value"].to_numpy(dtype=np.float64)
        else:
            t = df.iloc[:, 0].to_numpy(dtype=np.float64)
            v = df.iloc[:, 1].to_numpy(dtype=np.float64)
        if t.size > 0:
            out[str(arm.get("label", ""))] = (t, v)
    return out


def _load_pred_curves(
    curves_df: Optional[pd.DataFrame],
    y_scale: Optional[str] = None,
    pred_curve_type: Optional[str] = None,
    gt_curve_type: str = "survival",
) -> dict[int, dict[str, Any]]:
    """Parse exported `curves.csv` into per-arm proportion [0,1] curves keyed by arm_id."""
    if curves_df is None or curves_df.empty:
        return {}
    out: dict[int, dict[str, Any]] = {}
    for aid_raw, grp in curves_df.groupby("arm_id", sort=True):
        aid = int(aid_raw)
        lbl = str(grp["arm_label"].iloc[0]) if "arm_label" in grp.columns else f"Arm {aid + 1}"
        t = grp["time"].to_numpy(dtype=np.float64)
        v = grp["value"].to_numpy(dtype=np.float64)
        if y_scale == "percent" or (y_scale is None and v.size > 0 and float(np.nanmax(v)) > 1.5):
            v = v / 100.0
        v = np.clip(v, 0.0, 1.0)
        # If pipeline auto-detected opposite curve_type from GT, values in curves.csv are still raw
        # calibrated Y values on the figure axis, so keep them directly in native plotted Y!
        out[aid] = {"arm_id": aid, "arm_label": lbl, "time": t, "value": v}
    return out


def _match_gt_to_pred_arms(
    gt_arms: list[dict[str, Any]],
    pred_arms: list[dict[str, Any]],
    ref_curves: Optional[dict[str, tuple[np.ndarray, np.ndarray]]] = None,
    pred_curves: Optional[dict[int, dict[str, Any]]] = None,
    curve_type: str = "survival",
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Match ground-truth arm records 1-to-1 with predicted arm records.

    Uses full-curve L1 proximity + label similarity when reference & predicted curves are
    available (handles generic labels like 'Arm 1'/'Arm 2' and partial reference subsets cleanly),
    falling back to label + landmark similarity otherwise.
    """
    if not gt_arms or not pred_arms:
        return []
    n_g, n_p = len(gt_arms), len(pred_arms)
    score = np.zeros((n_g, n_p), dtype=np.float64)
    has_curves = bool(ref_curves and pred_curves)
    for i, ga in enumerate(gt_arms):
        g_lbl = str(ga.get("label", ""))
        g_lms = {float(k): float(v) for k, v in (ga.get("landmarks") or {}).items()}
        rc = ref_curves.get(g_lbl) if ref_curves else None
        for j, pa in enumerate(pred_arms):
            p_lbl = str(pa.get("arm_label", ""))
            t_sim = _text_similarity(g_lbl, p_lbl)
            p_aid = pa.get("arm_id")
            pc = pred_curves.get(int(p_aid)) if (pred_curves and p_aid is not None) else None
            if has_curves and rc is not None and pc is not None:
                cm = compute_curve_agreement(
                    rc[0], rc[1], pc["time"], pc["value"], curve_type=curve_type, n_grid=200
                )
                mae = cm["mae"]
                cov = cm["x_span_coverage"]
                if np.isfinite(mae):
                    c_sim = float(np.exp(-8.0 * mae)) * (0.5 + 0.5 * min(1.0, cov))
                else:
                    c_sim = 0.0
                score[i, j] = 0.75 * c_sim + 0.25 * t_sim
            else:
                p_lms = {float(k): float(v) for k, v in (pa.get("landmarks") or {}).items()}
                common = sorted(set(g_lms.keys()) & set(p_lms.keys()))
                if common:
                    lm_mae = float(np.mean([abs(g_lms[t] - p_lms[t]) for t in common]))
                    v_sim = float(np.exp(-5.0 * lm_mae))
                else:
                    v_sim = 0.5
                score[i, j] = 0.60 * t_sim + 0.40 * v_sim
    r_ind, c_ind = linear_sum_assignment(-score)
    return [(gt_arms[int(r)], pred_arms[int(c)]) for r, c in zip(r_ind.tolist(), c_ind.tolist())]


# ---------------------------------------------------------------------------
# Risk-Table OCR Accuracy Scoring
# ---------------------------------------------------------------------------

def evaluate_risk_table(
    gt_rt: dict[str, Any],
    pred_rt: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Compare extracted risk table against ground-truth risk table."""
    gt_times = [float(t) for t in (gt_rt.get("timepoints") or [])]
    gt_rows = list(gt_rt.get("rows") or [])
    if not gt_times or not gt_rows:
        return {}
    if not pred_rt or not pred_rt.get("rows") or not pred_rt.get("timepoints"):
        return {
            "rt_detected": False,
            "rt_row_count_exact": False,
            "rt_timepoint_recall": 0.0,
            "rt_cell_exact_rate": 0.0,
            "rt_cell_mae": None,
            "rt_n0_exact_rate": 0.0,
        }

    pred_times = [float(t) for t in pred_rt["timepoints"]]
    pred_rows = list(pred_rt["rows"])

    # 1. Match GT timepoints to predicted timepoints greedily within tolerance
    t_span = max(max(gt_times) - min(gt_times), 1.0)
    t_tol = max(0.5, 0.05 * t_span)
    tp_map: dict[int, int] = {}
    used_pt: set[int] = set()
    for gi, gt_t in enumerate(gt_times):
        best_pi, best_d = None, float("inf")
        for pi, pt in enumerate(pred_times):
            if pi in used_pt:
                continue
            d = abs(pt - gt_t)
            if d <= t_tol and d < best_d:
                best_d = d
                best_pi = pi
        if best_pi is not None:
            tp_map[gi] = best_pi
            used_pt.add(best_pi)

    # 2. Match GT rows to predicted rows using label similarity + starting N proximity
    n_gr, n_pr = len(gt_rows), len(pred_rows)
    rmat = np.zeros((n_gr, n_pr), dtype=np.float64)
    for i, gr in enumerate(gt_rows):
        g_lbl = str(gr.get("label", ""))
        g_cnts = gr.get("counts") or []
        g0 = g_cnts[0] if g_cnts else None
        for j, pr in enumerate(pred_rows):
            p_lbl = str(pr.get("label", ""))
            p_cnts = pr.get("counts") or []
            p0 = p_cnts[0] if p_cnts else None
            ts = _text_similarity(g_lbl, p_lbl)
            if g0 is not None and p0 is not None:
                ns = float(np.exp(-abs(float(p0) - float(g0)) / max(float(g0), 10.0)))
            else:
                ns = 0.5
            rmat[i, j] = 0.55 * ts + 0.45 * ns
    r_ind, c_ind = linear_sum_assignment(-rmat)
    row_map = {int(r): int(c) for r, c in zip(r_ind.tolist(), c_ind.tolist())}

    total_cells = 0
    exact_cells = 0
    matched_abs_errs: list[float] = []
    n0_total = 0
    n0_exact = 0
    for gi_row, gr in enumerate(gt_rows):
        g_cnts = gr.get("counts") or []
        pi_row = row_map.get(gi_row)
        p_cnts = (pred_rows[pi_row].get("counts") or []) if pi_row is not None else []
        for gi_col, gv in enumerate(g_cnts):
            if gv is None:
                continue
            total_cells += 1
            if gi_col == 0:
                n0_total += 1
            pi_col = tp_map.get(gi_col)
            if pi_row is not None and pi_col is not None and pi_col < len(p_cnts) and p_cnts[pi_col] is not None:
                pv = int(p_cnts[pi_col])
                err = abs(pv - int(gv))
                matched_abs_errs.append(float(err))
                if err == 0:
                    exact_cells += 1
                    if gi_col == 0:
                        n0_exact += 1

    return {
        "rt_detected": True,
        "rt_row_count_exact": (n_pr == n_gr),
        "rt_timepoint_recall": float(len(tp_map) / len(gt_times)),
        "rt_cell_exact_rate": float(exact_cells / total_cells) if total_cells else None,
        "rt_cell_mae": float(np.mean(matched_abs_errs)) if matched_abs_errs else None,
        "rt_n0_exact_rate": float(n0_exact / n0_total) if n0_total else None,
    }


# ---------------------------------------------------------------------------
# Cox HR Computation Helpers (WPD+Guyot, Tier A, Tier B, HITL)
# ---------------------------------------------------------------------------

def _cox_hr_from_ipd_pair(
    ipd_ref: pd.DataFrame,
    ipd_act: pd.DataFrame,
    x_max: Optional[float] = None,
) -> Optional[float]:
    if ipd_ref is None or ipd_act is None or ipd_ref.empty or ipd_act.empty:
        return None
    status_col_r = "status" if "status" in ipd_ref.columns else "event"
    status_col_a = "status" if "status" in ipd_act.columns else "event"
    t_r = ipd_ref["time"].to_numpy(dtype=np.float64).copy()
    e_r = ipd_ref[status_col_r].to_numpy(dtype=np.int64).copy()
    t_a = ipd_act["time"].to_numpy(dtype=np.float64).copy()
    e_a = ipd_act[status_col_a].to_numpy(dtype=np.int64).copy()
    if x_max is not None and np.isfinite(x_max):
        e_r = np.where(t_r > float(x_max) + 1e-6, 0, e_r)
        t_r = np.minimum(t_r, float(x_max))
        e_a = np.where(t_a > float(x_max) + 1e-6, 0, e_a)
        t_a = np.minimum(t_a, float(x_max))
    if int(e_r.sum()) + int(e_a.sum()) < 2:
        return None
    hr, _lo, _hi, _p = cox_ph_two_arms(t_r, e_r, t_a, e_a)
    return float(hr) if (np.isfinite(hr) and hr > 0) else None


def _hr_error_stats(
    pred_hr: Optional[float],
    pub_hr: float,
    pub_ci: Optional[list[float]] = None,
) -> tuple[Optional[float], Optional[float], Optional[bool]]:
    if pred_hr is None or not np.isfinite(pred_hr) or pred_hr <= 0 or pub_hr <= 0:
        return None, None, None
    lerr = abs(math.log(pred_hr) - math.log(pub_hr))
    rerr = 100.0 * abs(pred_hr - pub_hr) / pub_hr
    in_ci: Optional[bool] = None
    if pub_ci and len(pub_ci) == 2 and pub_ci[0] is not None and pub_ci[1] is not None:
        in_ci = bool(float(pub_ci[0]) <= pred_hr <= float(pub_ci[1]))
    return lerr, rerr, in_ci


def compute_wpd_baseline_hr(
    fig_spec: dict[str, Any],
    ref_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    comp: dict[str, Any],
) -> Optional[float]:
    """Compute reference WebPlotDigitizer + Guyot HR for one comparison."""
    ct = str(fig_spec.get("curve_type", "survival"))
    arms_by_lbl = {str(a.get("label", "")).lower(): a for a in (fig_spec.get("arms") or [])}
    a_act = arms_by_lbl.get(str(comp.get("active_arm", "")).lower())
    a_ref = arms_by_lbl.get(str(comp.get("ref_arm", "")).lower())
    if a_act is None or a_ref is None:
        return None
    rc_act = ref_curves.get(str(a_act.get("label", "")))
    rc_ref = ref_curves.get(str(a_ref.get("label", "")))
    if rc_act is None or rc_ref is None:
        return None

    rt = fig_spec.get("risk_table")
    rt_times = [float(x) for x in rt["timepoints"]] if (rt and rt.get("timepoints")) else None
    rt_map = {
        str(r["label"]).lower(): [(int(c) if c is not None else None) for c in r["counts"]]
        for r in (rt.get("rows") or [])
    } if rt else {}
    x_max = comp.get("x_max_for_hr")

    def _recon(arm_spec: dict[str, Any], rc: tuple[np.ndarray, np.ndarray], aid: int) -> pd.DataFrame:
        t, v = rc
        if x_max is not None:
            m = t <= float(x_max) + 1e-6
            if int(np.sum(m)) >= 2:
                t, v = t[m], v[m]
        raw_nr = rt_map.get(str(arm_spec.get("label", "")).lower())
        rtimes: Optional[list[float]] = None
        nr: Optional[list[int]] = None
        if rt_times and raw_nr:
            pairs = [
                (rt_t, int(c))
                for rt_t, c in zip(rt_times, raw_nr)
                if c is not None and (x_max is None or rt_t <= float(x_max) + 1e-6)
            ]
            if pairs:
                rtimes, nr = [p[0] for p in pairs], [p[1] for p in pairs]
        res = reconstruct_ipd_guyot(
            t,
            v,
            risk_times=rtimes,
            n_risk=nr,
            total_events=arm_spec.get("tot_events"),
            n_init_fallback=arm_spec.get("n") or 100,
            arm_id=aid,
            arm_label=str(arm_spec.get("label", "")),
            curve_type=ct,
            y_scale="proportion",
        )
        return res.ipd

    try:
        ipd_ref = _recon(a_ref, rc_ref, 0)
        ipd_act = _recon(a_act, rc_act, 1)
        return _cox_hr_from_ipd_pair(ipd_ref, ipd_act, x_max=x_max)
    except Exception:
        return None


def compute_tier_b_hr(
    fig_spec: dict[str, Any],
    summary: dict[str, Any],
    pred_curves: dict[int, dict[str, Any]],
    gt_to_pred_id: dict[str, int],
    comp: dict[str, Any],
    tier_a_ipd_df: Optional[pd.DataFrame],
) -> Optional[float]:
    """Compute Tier B HR: reuses Tier A's exact auto-extracted curves + own OCR risk table
    (if plot has a printed risk table), while supplying paper-reported N/tot_events ONLY when
    no risk table is printed on the plot (apples-to-apples with WPD+R).
    """
    act_lbl = str(comp.get("active_arm", ""))
    ref_lbl = str(comp.get("ref_arm", ""))
    aid_act = gt_to_pred_id.get(act_lbl.lower())
    aid_ref = gt_to_pred_id.get(ref_lbl.lower())
    if aid_act is None or aid_ref is None or aid_act == aid_ref:
        return None

    has_printed_rt = bool(fig_spec.get("has_printed_risk_table", False))
    x_max = comp.get("x_max_for_hr")
    arms_by_lbl = {str(a.get("label", "")).lower(): a for a in (fig_spec.get("arms") or [])}
    a_act = arms_by_lbl.get(act_lbl.lower(), {})
    a_ref = arms_by_lbl.get(ref_lbl.lower(), {})

    # If plot has a printed risk table AND no external tot_events need to be injected, Tier B == Tier A!
    if has_printed_rt and a_act.get("tot_events") is None and a_ref.get("tot_events") is None:
        if tier_a_ipd_df is not None and not tier_a_ipd_df.empty:
            df_r = tier_a_ipd_df[tier_a_ipd_df["arm_id"] == aid_ref]
            df_a = tier_a_ipd_df[tier_a_ipd_df["arm_id"] == aid_act]
            return _cox_hr_from_ipd_pair(df_r, df_a, x_max=x_max)
        return None

    # Otherwise re-run Guyot on Tier A's auto-extracted curves (using Tier A's OWN detected curve_type
    # and Tier A's OWN OCR risk table if printed, or paper N + tot_events when no risk table is printed).
    pc_act = pred_curves.get(aid_act)
    pc_ref = pred_curves.get(aid_ref)
    if pc_act is None or pc_ref is None:
        return None
    pred_ct = str(summary.get("curve_type") or fig_spec.get("curve_type") or "survival")
    pred_rt = summary.get("risk_table")
    arm_match_by_id = {int(m["arm_id"]): m for m in (summary.get("arm_matches") or []) if "arm_id" in m}

    def _recon_pred(aid: int, pc: dict[str, Any], gt_arm: dict[str, Any]) -> pd.DataFrame:
        t, v = pc["time"], pc["value"]
        if x_max is not None:
            m = t <= float(x_max) + 1e-6
            if int(np.sum(m)) >= 2:
                t, v = t[m], v[m]
        rtimes: Optional[list[float]] = None
        nr: Optional[list[int]] = None
        if has_printed_rt and pred_rt and pred_rt.get("timepoints") and pred_rt.get("rows"):
            am = arm_match_by_id.get(aid)
            ridx = am.get("risk_row_idx") if am else None
            if ridx is not None and 0 <= int(ridx) < len(pred_rt["rows"]):
                raw_cnts = pred_rt["rows"][int(ridx)].get("counts") or []
                pairs = [
                    (float(rt_t), int(c))
                    for rt_t, c in zip(pred_rt["timepoints"], raw_cnts)
                    if c is not None and (x_max is None or float(rt_t) <= float(x_max) + 1e-6)
                ]
                if pairs:
                    rtimes = [p[0] for p in pairs]
                    nr = [p[1] for p in pairs]
        # Only inject paper-reported N when NO risk table was printed on the plot!
        n_fallback = (gt_arm.get("n") or 100) if not has_printed_rt else 100
        tot_ev = gt_arm.get("tot_events")
        res = reconstruct_ipd_guyot(
            t,
            v,
            risk_times=rtimes,
            n_risk=nr,
            total_events=tot_ev,
            n_init_fallback=int(n_fallback),
            arm_id=aid,
            arm_label=pc["arm_label"],
            curve_type=pred_ct,
            y_scale="proportion",
        )
        return res.ipd

    try:
        ipd_r = _recon_pred(aid_ref, pc_ref, a_ref)
        ipd_a = _recon_pred(aid_act, pc_act, a_act)
        return _cox_hr_from_ipd_pair(ipd_r, ipd_a, x_max=x_max)
    except Exception:
        return None


def _get_spec_comparisons(fig_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Return normalized list of published comparisons (backward-compatible with flat `published_hr`)."""
    comps = list(fig_spec.get("comparisons") or [])
    if comps:
        return comps
    if fig_spec.get("published_hr") is not None:
        return [
            {
                "active_arm": fig_spec.get("active_arm_label") or "",
                "ref_arm": fig_spec.get("ref_arm_label") or "",
                "effect_type": fig_spec.get("effect_type") or "HR",
                "published_effect": float(fig_spec["published_hr"]),
                "published_ci": fig_spec.get("published_hr_ci"),
                "x_max_for_hr": fig_spec.get("x_max_for_hr"),
            }
        ]
    return []


# ---------------------------------------------------------------------------
# Single-Figure Evaluation
# ---------------------------------------------------------------------------

def evaluate_summary_payload(
    fig_spec: dict[str, Any],
    summary: dict[str, Any],
    ipd_df: Optional[pd.DataFrame] = None,
    curves_df: Optional[pd.DataFrame] = None,
    base_dir: Optional[Path] = None,
    mode: str = "auto",
    elapsed_s: float = 0.0,
) -> tuple[FigureEvalMetrics, list[ComparisonEvalRecord]] | FigureEvalMetrics:
    """Compare one figure's exported ``summary.json`` (+ optional ``ipd.csv`` & ``curves.csv``) against GT.

    Returns ``FigureEvalMetrics`` directly for backward compatibility; use
    ``evaluate_figure_detailed(...)`` when you also want the full list of ``ComparisonEvalRecord``.
    """
    metrics, _comps = evaluate_figure_detailed(
        fig_spec=fig_spec,
        summary=summary,
        ipd_df=ipd_df,
        curves_df=curves_df,
        base_dir=base_dir,
        mode=mode,
        elapsed_s=elapsed_s,
    )
    return metrics


def evaluate_figure_detailed(
    fig_spec: dict[str, Any],
    summary: dict[str, Any],
    ipd_df: Optional[pd.DataFrame] = None,
    curves_df: Optional[pd.DataFrame] = None,
    base_dir: Optional[Path] = None,
    mode: str = "auto",
    elapsed_s: float = 0.0,
) -> tuple[FigureEvalMetrics, list[ComparisonEvalRecord]]:
    """Detailed single-figure evaluation returning `(FigureEvalMetrics, list[ComparisonEvalRecord])`."""
    fig_id = str(fig_spec.get("id", "unknown"))
    img_rel = str(fig_spec.get("image", ""))
    domain = str(fig_spec.get("domain", "unknown"))
    sub_domain = str(fig_spec.get("sub_domain", "unknown"))
    study = str(fig_spec.get("study", ""))
    gt_arms: list[dict[str, Any]] = list(fig_spec.get("arms") or [])
    gt_n_arms = int(fig_spec.get("n_arms", len(gt_arms)))
    gt_n_ref = int(fig_spec.get("n_ref_curves", len(gt_arms)))
    gt_ct = str(fig_spec.get("curve_type", "survival"))
    pred_ct = summary.get("curve_type")

    cal = summary.get("calibration") or {}
    y_scale = cal.get("y_scale")
    direct_preds: list[dict[str, Any]] = list(summary.get("direct_curve_summaries") or [])
    ipd_preds: list[dict[str, Any]] = list(summary.get("arm_summaries") or [])
    pred_n_arms = len(direct_preds) or len(summary.get("arm_matches") or [])

    m = FigureEvalMetrics(
        figure_id=fig_id,
        source_image=img_rel,
        mode=mode,
        domain=domain,
        sub_domain=sub_domain,
        study=study,
        source_kind=str(summary.get("source_kind", "unknown")),
        gt_curve_type=gt_ct,
        pred_curve_type=str(pred_ct) if pred_ct is not None else None,
        curve_type_exact=(str(pred_ct) == gt_ct) if pred_ct is not None else None,
        has_inset=bool(fig_spec.get("has_inset", False)),
        has_printed_risk_table=bool(fig_spec.get("has_printed_risk_table", False)),
        partial_ref_arms=bool(fig_spec.get("partial_ref_arms", False)),
        gt_n_arms=gt_n_arms,
        gt_n_ref_curves=gt_n_ref,
        pred_n_arms=pred_n_arms,
        arm_count_exact=(pred_n_arms == gt_n_arms),
        x_residual_px=float(cal["x_residual_px"]) if "x_residual_px" in cal else None,
        y_residual_px=float(cal["y_residual_px"]) if "y_residual_px" in cal else None,
        needs_review=bool(summary.get("needs_review", False)),
        elapsed_s=float(elapsed_s),
    )

    ref_curves = _load_ref_curves(fig_spec, base_dir)
    pred_curves = _load_pred_curves(curves_df, y_scale=y_scale, pred_curve_type=pred_ct, gt_curve_type=gt_ct)

    # 1. Match GT arms to direct predicted arms (using curve proximity when curves exist)
    gt_to_pred_id: dict[str, int] = {}
    if gt_arms and direct_preds:
        d_norm = [
            {
                "arm_id": dp.get("arm_id", idx),
                "arm_label": dp.get("arm_label", ""),
                "median": dp.get("median"),
                "landmarks": {float(k): float(v) for k, v in (dp.get("landmarks") or {}).items()},
            }
            for idx, dp in enumerate(direct_preds)
        ]
        pairs_d = _match_gt_to_pred_arms(
            gt_arms, d_norm, ref_curves=ref_curves, pred_curves=pred_curves, curve_type=gt_ct
        )
        lm_errs: list[float] = []
        med_errs: list[float] = []
        c_maes: list[float] = []
        c_maxs: list[float] = []
        c_rmst_abs: list[float] = []
        c_rmst_rel: list[float] = []
        c_covs: list[float] = []
        for ga, pa in pairs_d:
            g_lbl = str(ga.get("label", ""))
            p_aid = pa.get("arm_id")
            if p_aid is not None:
                gt_to_pred_id[g_lbl.lower()] = int(p_aid)
            if g_lbl in ref_curves and p_aid is not None and int(p_aid) in pred_curves:
                rc = ref_curves[g_lbl]
                pc = pred_curves[int(p_aid)]
                cm = compute_curve_agreement(rc[0], rc[1], pc["time"], pc["value"], curve_type=gt_ct)
                if np.isfinite(cm["mae"]):
                    c_maes.append(cm["mae"])
                if np.isfinite(cm["max_err"]):
                    c_maxs.append(cm["max_err"])
                if np.isfinite(cm["rmst_abs_diff"]):
                    c_rmst_abs.append(cm["rmst_abs_diff"])
                if np.isfinite(cm["rmst_rel_pct"]):
                    c_rmst_rel.append(cm["rmst_rel_pct"])
                c_covs.append(cm["x_span_coverage"])

            g_lms = {float(k): float(v) for k, v in (ga.get("landmarks") or {}).items()}
            p_lms = pa["landmarks"]
            for lt, gv in g_lms.items():
                match_k = next((pk for pk in p_lms if abs(pk - lt) <= 1e-3), None)
                if match_k is not None:
                    lm_errs.append(abs(float(p_lms[match_k]) - gv))
            if ga.get("median") is not None and pa.get("median") is not None:
                if np.isfinite(float(pa["median"])):
                    med_errs.append(abs(float(pa["median"]) - float(ga["median"])))

        if c_maes:
            m.curve_mae = float(np.mean(c_maes))
        if c_maxs:
            m.curve_max_err = float(np.max(c_maxs))
        if c_rmst_abs:
            m.curve_rmst_abs_diff = float(np.mean(c_rmst_abs))
        if c_rmst_rel:
            m.curve_rmst_rel_pct = float(np.mean(c_rmst_rel))
        if c_covs:
            m.x_span_coverage = float(np.mean(c_covs))
        if lm_errs:
            m.direct_landmark_mae = float(np.mean(lm_errs))
        if med_errs:
            m.direct_median_ae = float(np.mean(med_errs))

    # 2. Reconstructed IPD landmark, median, and N accuracy
    if gt_arms and ipd_preds:
        i_norm = []
        for idx, ip in enumerate(ipd_preds):
            raw_lms = ip.get("landmarks") or {}
            parsed_lms = {
                float(k): float(v["estimate"] if isinstance(v, dict) else v)
                for k, v in raw_lms.items()
            }
            i_norm.append(
                {
                    "arm_id": ip.get("arm_id", idx),
                    "arm_label": ip.get("arm_label", ""),
                    "n": ip.get("n"),
                    "median": ip.get("median"),
                    "landmarks": parsed_lms,
                }
            )
        pairs_i = _match_gt_to_pred_arms(
            gt_arms, i_norm, ref_curves=ref_curves, pred_curves=pred_curves, curve_type=gt_ct
        )
        ipd_lm_errs: list[float] = []
        ipd_med_errs: list[float] = []
        n_exact_hits: list[float] = []
        for ga, pa in pairs_i:
            g_lbl = str(ga.get("label", ""))
            if g_lbl.lower() not in gt_to_pred_id and pa.get("arm_id") is not None:
                gt_to_pred_id[g_lbl.lower()] = int(pa["arm_id"])
            g_lms = {float(k): float(v) for k, v in (ga.get("landmarks") or {}).items()}
            p_lms = pa["landmarks"]
            for lt, gv in g_lms.items():
                match_k = next((pk for pk in p_lms if abs(pk - lt) <= 1e-3), None)
                if match_k is not None:
                    ipd_lm_errs.append(abs(float(p_lms[match_k]) - gv))
            if ga.get("median") is not None and pa.get("median") is not None:
                if np.isfinite(float(pa["median"])):
                    ipd_med_errs.append(abs(float(pa["median"]) - float(ga["median"])))
            if ga.get("n") is not None and pa.get("n") is not None:
                n_exact_hits.append(1.0 if int(pa["n"]) == int(ga["n"]) else 0.0)
        if ipd_lm_errs:
            m.ipd_landmark_mae = float(np.mean(ipd_lm_errs))
        if ipd_med_errs:
            m.ipd_median_ae = float(np.mean(ipd_med_errs))
        if n_exact_hits:
            m.n_init_exact_frac = float(np.mean(n_exact_hits))

    # 3. Risk-table OCR accuracy (when ground-truth risk_table is available)
    if fig_spec.get("risk_table"):
        rt_res = evaluate_risk_table(fig_spec["risk_table"], summary.get("risk_table"))
        m.rt_detected = rt_res.get("rt_detected")
        m.rt_row_count_exact = rt_res.get("rt_row_count_exact")
        m.rt_timepoint_recall = rt_res.get("rt_timepoint_recall")
        m.rt_cell_exact_rate = rt_res.get("rt_cell_exact_rate")
        m.rt_cell_mae = rt_res.get("rt_cell_mae")
        m.rt_n0_exact_rate = rt_res.get("rt_n0_exact_rate")

    # 4. Published vs WPD+Guyot vs KMDigitize Tier A & Tier B Hazard Ratios
    comp_records: list[ComparisonEvalRecord] = []
    pw_list: list[dict[str, Any]] = list(summary.get("pairwise_comparisons") or [])

    for comp in _get_spec_comparisons(fig_spec):
        pub_eff = float(comp["published_effect"])
        pub_ci = comp.get("published_ci")
        et = str(comp.get("effect_type") or "HR")
        act_lbl = str(comp.get("active_arm") or "")
        ref_lbl = str(comp.get("ref_arm") or "")
        x_max_hr = comp.get("x_max_for_hr")

        # 4a. WPD+Guyot baseline HR
        wpd_hr = compute_wpd_baseline_hr(fig_spec, ref_curves, comp) if ref_curves else None

        # 4b. Tier A (pure auto / saved_pred) HR
        tier_a_hr: Optional[float] = None
        aid_act = gt_to_pred_id.get(act_lbl.lower()) if act_lbl else None
        aid_ref = gt_to_pred_id.get(ref_lbl.lower()) if ref_lbl else None
        if ipd_df is not None and not ipd_df.empty:
            if aid_act is not None and aid_ref is not None and aid_act != aid_ref:
                df_r = ipd_df[ipd_df["arm_id"] == aid_ref]
                df_a = ipd_df[ipd_df["arm_id"] == aid_act]
                tier_a_hr = _cox_hr_from_ipd_pair(df_r, df_a, x_max=x_max_hr)
            elif ref_lbl:
                arm_labels_in_ipd = ipd_df.groupby("arm_id")["arm_label"].first().to_dict()
                best_ref_id = max(
                    arm_labels_in_ipd.keys(),
                    key=lambda aid: _text_similarity(ref_lbl, str(arm_labels_in_ipd[aid])),
                )
                if _text_similarity(ref_lbl, str(arm_labels_in_ipd[best_ref_id])) >= 0.40:
                    _, comps_s = compute_study_summary(ipd_df, ref_arm_id=int(best_ref_id))
                    if comps_s and comps_s[0].cox_converged and np.isfinite(comps_s[0].hazard_ratio):
                        tier_a_hr = float(comps_s[0].hazard_ratio)

        if tier_a_hr is None and pw_list:
            c0 = pw_list[0]
            hr_raw = float(c0.get("hazard_ratio", float("nan")))
            if np.isfinite(hr_raw) and hr_raw > 0:
                if ref_lbl:
                    sim_ref = _text_similarity(ref_lbl, str(c0.get("ref_arm_label", "")))
                    sim_comp = _text_similarity(ref_lbl, str(c0.get("comp_arm_label", "")))
                    tier_a_hr = (1.0 / hr_raw) if (sim_comp > sim_ref + 0.15) else hr_raw
                else:
                    tier_a_hr = hr_raw

        # 4c. Tier B (auto curve + unprinted paper N/tot_events) HR
        tier_b_hr = (
            compute_tier_b_hr(fig_spec, summary, pred_curves, gt_to_pred_id, comp, ipd_df)
            if pred_curves
            else tier_a_hr
        )
        if tier_b_hr is None:
            tier_b_hr = tier_a_hr

        w_lerr, w_rerr, w_ci = _hr_error_stats(wpd_hr, pub_eff, pub_ci)
        a_lerr, a_rerr, a_ci = _hr_error_stats(tier_a_hr, pub_eff, pub_ci)
        b_lerr, b_rerr, b_ci = _hr_error_stats(tier_b_hr, pub_eff, pub_ci)

        comp_records.append(
            ComparisonEvalRecord(
                figure_id=fig_id,
                domain=domain,
                sub_domain=sub_domain,
                study=study,
                active_arm=act_lbl,
                ref_arm=ref_lbl,
                effect_type=et,
                published_effect=pub_eff,
                published_ci_lo=float(pub_ci[0]) if (pub_ci and pub_ci[0] is not None) else None,
                published_ci_hi=float(pub_ci[1]) if (pub_ci and pub_ci[1] is not None) else None,
                wpd_hr=wpd_hr,
                wpd_log_abs_err=w_lerr,
                wpd_rel_err_pct=w_rerr,
                wpd_in_pub_ci=w_ci,
                auto_tier_a_hr=tier_a_hr,
                auto_tier_a_log_abs_err=a_lerr,
                auto_tier_a_rel_err_pct=a_rerr,
                auto_tier_a_in_pub_ci=a_ci,
                auto_tier_b_hr=tier_b_hr,
                auto_tier_b_log_abs_err=b_lerr,
                auto_tier_b_rel_err_pct=b_rerr,
                auto_tier_b_in_pub_ci=b_ci,
            )
        )

    if comp_records:
        c0 = comp_records[0]
        m.effect_type = c0.effect_type
        m.gt_hr = c0.published_effect
        m.wpd_hr = c0.wpd_hr
        m.pred_hr = c0.auto_tier_a_hr
        m.log_hr_abs_err = c0.auto_tier_a_log_abs_err
        m.hr_rel_err_pct = c0.auto_tier_a_rel_err_pct
        m.tier_b_hr = c0.auto_tier_b_hr
        m.tier_b_log_hr_abs_err = c0.auto_tier_b_log_abs_err
        m.tier_b_hr_rel_err_pct = c0.auto_tier_b_rel_err_pct

    return m, comp_records


# ---------------------------------------------------------------------------
# Aggregation & Publication-Ready Markdown Reporting
# ---------------------------------------------------------------------------

def _mean_opt(vals: list[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else None


def _median_opt(vals: list[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(clean)) if clean else None


def _rate_bool(vals: list[Optional[bool]]) -> Optional[float]:
    clean = [bool(v) for v in vals if v is not None]
    return float(sum(clean) / len(clean)) if clean else None


def _aggregate_figure_slice(rows: list[FigureEvalMetrics]) -> dict[str, Any]:
    n_tot = len(rows)
    n_ok = sum(1 for r in rows if r.error is None)
    return {
        "n_figures": n_tot,
        "n_succeeded": n_ok,
        "arm_count_exact_rate": (sum(1 for r in rows if r.arm_count_exact) / n_tot) if n_tot else 0.0,
        "curve_type_exact_rate": _rate_bool([r.curve_type_exact for r in rows]),
        "needs_review_rate": (sum(1 for r in rows if r.needs_review) / n_tot) if n_tot else 0.0,
        "mean_x_residual_px": _mean_opt([r.x_residual_px for r in rows]),
        "mean_y_residual_px": _mean_opt([r.y_residual_px for r in rows]),
        "mean_curve_mae": _mean_opt([r.curve_mae for r in rows]),
        "median_curve_mae": _median_opt([r.curve_mae for r in rows]),
        "mean_curve_max_err": _mean_opt([r.curve_max_err for r in rows]),
        "median_curve_max_err": _median_opt([r.curve_max_err for r in rows]),
        "mean_curve_rmst_rel_pct": _mean_opt([r.curve_rmst_rel_pct for r in rows]),
        "mean_x_span_coverage": _mean_opt([r.x_span_coverage for r in rows]),
        "mean_direct_landmark_mae": _mean_opt([r.direct_landmark_mae for r in rows]),
        "median_direct_landmark_mae": _median_opt([r.direct_landmark_mae for r in rows]),
        "mean_ipd_landmark_mae": _mean_opt([r.ipd_landmark_mae for r in rows]),
        "mean_direct_median_ae": _mean_opt([r.direct_median_ae for r in rows]),
        "mean_ipd_median_ae": _mean_opt([r.ipd_median_ae for r in rows]),
        "mean_n_init_exact_frac": _mean_opt([r.n_init_exact_frac for r in rows]),
        # Risk-table OCR metrics (over figures with GT risk_table)
        "n_with_rt_gt": sum(1 for r in rows if r.rt_detected is not None),
        "rt_detected_rate": _rate_bool([r.rt_detected for r in rows]),
        "rt_row_count_exact_rate": _rate_bool([r.rt_row_count_exact for r in rows]),
        "mean_rt_timepoint_recall": _mean_opt([r.rt_timepoint_recall for r in rows]),
        "mean_rt_cell_exact_rate": _mean_opt([r.rt_cell_exact_rate for r in rows]),
        "mean_rt_cell_mae": _mean_opt([r.rt_cell_mae for r in rows]),
        "mean_rt_n0_exact_rate": _mean_opt([r.rt_n0_exact_rate for r in rows]),
        # Primary HR summaries (backward-compatible keys)
        "mean_log_hr_abs_err": _mean_opt([r.log_hr_abs_err for r in rows]),
        "median_log_hr_abs_err": _median_opt([r.log_hr_abs_err for r in rows]),
        "mean_hr_rel_err_pct": _mean_opt([r.hr_rel_err_pct for r in rows]),
        "mean_tier_b_log_hr_abs_err": _mean_opt([r.tier_b_log_hr_abs_err for r in rows]),
        "median_tier_b_log_hr_abs_err": _median_opt([r.tier_b_log_hr_abs_err for r in rows]),
        "mean_elapsed_s": _mean_opt([r.elapsed_s for r in rows]),
    }


def _aggregate_hr_method(
    comps: list[ComparisonEvalRecord],
    hr_attr: str,
    lerr_attr: str,
    rerr_attr: str,
    ci_attr: str,
) -> dict[str, Any]:
    valid = [c for c in comps if getattr(c, hr_attr) is not None and np.isfinite(getattr(c, hr_attr))]
    lerrs = [float(getattr(c, lerr_attr)) for c in valid if getattr(c, lerr_attr) is not None]
    rerrs = [float(getattr(c, rerr_attr)) for c in valid if getattr(c, rerr_attr) is not None]
    cis = [getattr(c, ci_attr) for c in valid if getattr(c, ci_attr) is not None]
    dir_hits = [
        (getattr(c, hr_attr) < 1.0) == (c.published_effect < 1.0)
        for c in valid
        if c.published_effect != 1.0
    ]
    return {
        "n_total": len(comps),
        "n_evaluated": len(valid),
        "median_log_abs_err": float(np.median(lerrs)) if lerrs else None,
        "mean_log_abs_err": float(np.mean(lerrs)) if lerrs else None,
        "median_rel_err_pct": float(np.median(rerrs)) if rerrs else None,
        "mean_rel_err_pct": float(np.mean(rerrs)) if rerrs else None,
        "within_10pct_rate": (sum(1 for e in rerrs if e <= 10.0) / len(rerrs)) if rerrs else None,
        "within_20pct_rate": (sum(1 for e in rerrs if e <= 20.0) / len(rerrs)) if rerrs else None,
        "in_pub_ci_rate": (sum(1 for x in cis if x) / len(cis)) if cis else None,
        "direction_concordance": (sum(1 for x in dir_hits if x) / len(dir_hits)) if dir_hits else None,
    }


def aggregate_benchmark_metrics(
    rows: list[FigureEvalMetrics],
    comparisons: Optional[list[ComparisonEvalRecord]] = None,
) -> dict[str, Any]:
    """Compute overall + domain-stratified + 3/4-way HR aggregate summaries."""
    agg = _aggregate_figure_slice(rows)

    domains = sorted({r.domain for r in rows if r.domain and r.domain != "unknown"})
    if domains:
        agg["by_domain"] = {
            d: _aggregate_figure_slice([r for r in rows if r.domain == d]) for d in domains
        }

    curve_types = sorted({r.gt_curve_type for r in rows if r.gt_curve_type})
    if len(curve_types) > 1:
        agg["by_curve_type"] = {
            ct: _aggregate_figure_slice([r for r in rows if r.gt_curve_type == ct]) for ct in curve_types
        }

    if comparisons:
        hr_only = [c for c in comparisons if c.effect_type.upper() == "HR"]
        for key, subset in [("hr_only", hr_only), ("all_effects", comparisons)]:
            block = {
                "wpd_guyot": _aggregate_hr_method(
                    subset, "wpd_hr", "wpd_log_abs_err", "wpd_rel_err_pct", "wpd_in_pub_ci"
                ),
                "auto_tier_a": _aggregate_hr_method(
                    subset, "auto_tier_a_hr", "auto_tier_a_log_abs_err", "auto_tier_a_rel_err_pct", "auto_tier_a_in_pub_ci"
                ),
                "auto_tier_b": _aggregate_hr_method(
                    subset, "auto_tier_b_hr", "auto_tier_b_log_abs_err", "auto_tier_b_rel_err_pct", "auto_tier_b_in_pub_ci"
                ),
            }
            if any(c.hitl_hr is not None for c in subset):
                block["hitl"] = _aggregate_hr_method(
                    subset, "hitl_hr", "hitl_log_abs_err", "hitl_rel_err_pct", "hitl_in_pub_ci"
                )
            agg[f"hr_comparison_{key}"] = block

    return agg


def render_benchmark_markdown(
    rows: list[FigureEvalMetrics],
    agg: dict[str, Any],
    comparisons: Optional[list[ComparisonEvalRecord]] = None,
) -> str:
    """Format overall, domain-stratified, 3/4-way HR, and per-figure results as clean Markdown."""
    def _fmt(v: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
        return "—" if v is None or not np.isfinite(v) else f"{v:{spec}}{suffix}"

    def _pct(v: Optional[float]) -> str:
        return "—" if v is None or not np.isfinite(v) else f"{v * 100:.1f}%"

    lines = [
        "# KMDigitize External Blind Validation Report",
        "",
        "## Overall Aggregate Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Figures succeeded / total | {agg['n_succeeded']} / {agg['n_figures']} |",
        f"| Exact arm-count match rate | {_pct(agg['arm_count_exact_rate'])} |",
        f"| Auto curve-type (`survival`/`cuminc`) accuracy | {_pct(agg.get('curve_type_exact_rate'))} |",
        f"| Auto `needs_review` flag rate | {_pct(agg['needs_review_rate'])} |",
        f"| Full-curve `S(t)`/`F(t)` MAE vs. WPD (median / mean) | {_fmt(agg.get('median_curve_mae'))} / {_fmt(agg.get('mean_curve_mae'))} |",
        f"| Full-curve max abs error (median / mean) | {_fmt(agg.get('median_curve_max_err'))} / {_fmt(agg.get('mean_curve_max_err'))} |",
        f"| Full-curve RMST relative diff (mean) | {_fmt(agg.get('mean_curve_rmst_rel_pct'), '.2f', '%')} |",
        f"| X-axis span coverage (mean) | {_pct(agg.get('mean_x_span_coverage'))} |",
        f"| Calibration residual X / Y (mean) | {_fmt(agg['mean_x_residual_px'], '.2f', ' px')} / {_fmt(agg['mean_y_residual_px'], '.2f', ' px')} |",
        f"| Risk-table detected / cell exact-match (n={agg.get('n_with_rt_gt', 0)}) | {_pct(agg.get('rt_detected_rate'))} / {_pct(agg.get('mean_rt_cell_exact_rate'))} |",
        f"| Risk-table starting `N` exact / cell MAE | {_pct(agg.get('mean_rt_n0_exact_rate'))} / {_fmt(agg.get('mean_rt_cell_mae'), '.2f')} |",
        f"| Mean Direct / IPD Median AE | {_fmt(agg['mean_direct_median_ae'], '.2f')} / {_fmt(agg['mean_ipd_median_ae'], '.2f')} |",
        f"| Mean runtime per figure | {_fmt(agg['mean_elapsed_s'], '.2f', ' s')} |",
        "",
    ]

    # Domain Breakdown
    by_dom = agg.get("by_domain") or {}
    if by_dom:
        lines += [
            "## Breakdown by Clinical Domain",
            "",
            "| Domain | N (OK) | Arm Exact | CurveType Exact | Curve MAE (Med / Mean) | Max Err (Med) | RT Cell Exact | Needs Review |",
            "| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |",
        ]
        for dom, d in by_dom.items():
            lines.append(
                f"| `{dom}` | {d['n_succeeded']}/{d['n_figures']} | {_pct(d['arm_count_exact_rate'])} | "
                f"{_pct(d.get('curve_type_exact_rate'))} | {_fmt(d.get('median_curve_mae'))} / {_fmt(d.get('mean_curve_mae'))} | "
                f"{_fmt(d.get('median_curve_max_err'))} | {_pct(d.get('mean_rt_cell_exact_rate'))} | "
                f"{_pct(d['needs_review_rate'])} |"
            )
        lines.append("")

    # 3-Way / 4-Way HR Comparison Table (HR-only headline + All Effects)
    for label, key in [
        ("Hazard Ratio Comparison — Published HR Only (Headline)", "hr_comparison_hr_only"),
        ("Effect Comparison — All Published Effects (HR + RR)", "hr_comparison_all_effects"),
    ]:
        blk = agg.get(key)
        if not blk:
            continue
        lines += [
            f"## {label}",
            "",
            "| Method | Evaluated | Median `|log HR err|` | Mean `|log HR err|` | Median Rel Err | Within ±10% | Within ±20% | In Pub 95% CI | Dir. Match |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        method_names = [
            ("wpd_guyot", "Human WPD + Guyot (Baseline)"),
            ("auto_tier_a", "KMDigitize Auto — Tier A (Zero-Touch)"),
            ("auto_tier_b", "KMDigitize Auto — Tier B (+Unprinted N/Events)"),
            ("hitl", "KMDigitize HITL"),
        ]
        for mkey, mlabel in method_names:
            if mkey not in blk:
                continue
            s = blk[mkey]
            lines.append(
                f"| {mlabel} | {s['n_evaluated']}/{s['n_total']} | "
                f"{_fmt(s['median_log_abs_err'])} | {_fmt(s['mean_log_abs_err'])} | "
                f"{_fmt(s['median_rel_err_pct'], '.1f', '%')} | {_pct(s['within_10pct_rate'])} | "
                f"{_pct(s['within_20pct_rate'])} | {_pct(s['in_pub_ci_rate'])} | "
                f"{_pct(s['direction_concordance'])} |"
            )
        lines.append("")

    # Per-figure table
    has_qc = any(r.qc_plot for r in rows)
    if has_qc:
        lines += [
            "## Per-Figure Breakdown",
            "",
            "| Figure | Domain | Arms (P/G) | Type | Curve MAE | Max Err | RT Exact | HR (Pub / WPD / AutoA / AutoB) | Review? | Time | QC |",
            "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |",
        ]
    else:
        lines += [
            "## Per-Figure Breakdown",
            "",
            "| Figure | Domain | Arms (P/G) | Type | Curve MAE | Max Err | RT Exact | HR (Pub / WPD / AutoA / AutoB) | Review? | Time |",
            "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: |",
        ]
    for r in rows:
        if r.gt_hr is not None:
            hr_cell = (
                f"{_fmt(r.gt_hr, '.2f')} / {_fmt(r.wpd_hr, '.2f')} / "
                f"{_fmt(r.pred_hr, '.2f')} / {_fmt(r.tier_b_hr, '.2f')}"
            )
        else:
            hr_cell = "—"
        ct_cell = (
            "OK" if r.curve_type_exact is True else ("MISS" if r.curve_type_exact is False else "—")
        )
        err_flag = f"ERR: {r.error[:24]}" if r.error else ("Yes" if r.needs_review else "No")
        row_str = (
            f"| `{r.figure_id}` | {r.domain} | {r.pred_n_arms}/{r.gt_n_arms} | {ct_cell} | "
            f"{_fmt(r.curve_mae)} | {_fmt(r.curve_max_err)} | {_pct(r.rt_cell_exact_rate)} | "
            f"{hr_cell} | {err_flag} | {r.elapsed_s:.1f}s |"
        )
        if has_qc:
            qc_cell = f"[QC]({r.qc_plot})" if r.qc_plot else "—"
            row_str += f" {qc_cell} |"
        lines.append(row_str)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Diagnostic QC KM Plot Rendering
# ---------------------------------------------------------------------------

def render_benchmark_qc_plot(
    fig_spec: dict[str, Any],
    metrics: FigureEvalMetrics,
    base_dir: Path,
    out_png: Path,
    qc_overlay_path: Optional[Path] = None,
    summary: Optional[dict[str, Any]] = None,
    ref_curves: Optional[dict[str, tuple[np.ndarray, np.ndarray]]] = None,
    pred_curves: Optional[dict[int, dict[str, Any]]] = None,
) -> Optional[Path]:
    """Render a 2-panel diagnostic QC KM plot for visual inspection of successes/deviations.

    Left panel: KMDigitize closed-loop `qc_overlay.png` (or source image fallback if failed).
    Right panel: Extracted KMDigitize step curves (solid) overlaid on WPD reference curves
    (dashed) with per-arm curve MAE, HR summary, calibration residuals, and risk-table OCR callouts.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out_png.parent.mkdir(parents=True, exist_ok=True)
    ref_curves = ref_curves or {}
    pred_curves = pred_curves or {}
    gt_ct = str(fig_spec.get("curve_type", "survival"))
    gt_arms = list(fig_spec.get("arms") or [])

    # Determine status banner color
    if metrics.error:
        status_tag, banner_bg, banner_fg = "ERROR", "#fdecea", "#9b1c1c"
    elif (
        not metrics.arm_count_exact
        or metrics.curve_type_exact is False
        or (metrics.curve_mae is not None and metrics.curve_mae > 0.05)
    ):
        status_tag, banner_bg, banner_fg = "DEVIATION", "#fdecea", "#9b1c1c"
    elif metrics.needs_review or (metrics.curve_mae is not None and metrics.curve_mae > 0.02):
        status_tag, banner_bg, banner_fg = "REVIEW", "#fff8e1", "#8a5300"
    else:
        status_tag, banner_bg, banner_fg = "OK", "#e8f5e9", "#1b5e20"

    fig, (ax_img, ax_km) = plt.subplots(
        1, 2, figsize=(15.5, 6.4), dpi=130, gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # --- Left Panel: Pipeline QC Overlay (or raw source image fallback) ---
    img_to_show: Optional[Path] = None
    left_title = "KMDigitize Pipeline QC Overlay"
    if qc_overlay_path is not None and qc_overlay_path.exists():
        img_to_show = qc_overlay_path
    else:
        src_img = base_dir / str(fig_spec.get("image", ""))
        if src_img.exists():
            img_to_show = src_img
            left_title = "Source Image (no pipeline qc_overlay.png)"

    if img_to_show is not None:
        try:
            with Image.open(img_to_show) as im:
                ax_img.imshow(np.asarray(im.convert("RGB")))
        except Exception as exc:
            ax_img.text(0.5, 0.5, f"Could not load image:\n{exc}", ha="center", va="center")
    else:
        ax_img.text(0.5, 0.5, "No source or QC overlay image available", ha="center", va="center")
    ax_img.set_axis_off()
    ax_img.set_title(left_title, fontsize=10.5, fontweight="bold", pad=6)

    if metrics.error:
        ax_img.text(
            0.5,
            0.5,
            f"PIPELINE ERROR\n{metrics.error[:160]}",
            transform=ax_img.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white",
            bbox={"facecolor": "#b71c1c", "alpha": 0.88, "pad": 8, "edgecolor": "none"},
        )

    # --- Right Panel: Extracted KM Step Curves vs. WPD Reference ---
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]
    direct_preds = list((summary or {}).get("direct_curve_summaries") or [])
    if direct_preds:
        d_norm = [
            {
                "arm_id": dp.get("arm_id", idx),
                "arm_label": dp.get("arm_label", f"Arm {idx + 1}"),
                "landmarks": {float(k): float(v) for k, v in (dp.get("landmarks") or {}).items()},
            }
            for idx, dp in enumerate(direct_preds)
        ]
    else:
        d_norm = [
            {"arm_id": aid, "arm_label": pc.get("arm_label", f"Arm {aid + 1}"), "landmarks": {}}
            for aid, pc in sorted(pred_curves.items())
        ]

    matched_pairs = (
        _match_gt_to_pred_arms(gt_arms, d_norm, ref_curves=ref_curves, pred_curves=pred_curves, curve_type=gt_ct)
        if (gt_arms and d_norm)
        else []
    )
    matched_gt_labels: set[str] = set()
    matched_pred_ids: set[int] = set()
    all_t_max: list[float] = []
    all_y_max: list[float] = []

    for idx, (ga, pa) in enumerate(matched_pairs):
        col = palette[idx % len(palette)]
        g_lbl = str(ga.get("label", f"GT {idx + 1}"))
        p_aid = pa.get("arm_id")
        p_lbl = str(pa.get("arm_label", f"Arm {idx + 1}"))
        matched_gt_labels.add(g_lbl)
        if p_aid is not None:
            matched_pred_ids.add(int(p_aid))

        rc = ref_curves.get(g_lbl)
        pc = pred_curves.get(int(p_aid)) if p_aid is not None else None
        arm_mae_str = ""
        if rc is not None and pc is not None:
            cm = compute_curve_agreement(rc[0], rc[1], pc["time"], pc["value"], curve_type=gt_ct)
            if np.isfinite(cm["mae"]):
                arm_mae_str = f" [MAE={cm['mae']:.3f}]"

        if pc is not None and pc["time"].size > 0:
            ax_km.step(
                pc["time"],
                pc["value"],
                where="post",
                color=col,
                linewidth=2.2,
                alpha=0.92,
                label=f"KMD: {p_lbl[:24]}{arm_mae_str}",
            )
            all_t_max.append(float(np.nanmax(pc["time"])))
            all_y_max.append(float(np.nanmax(pc["value"])))

        if rc is not None and rc[0].size > 0:
            ax_km.step(
                rc[0],
                rc[1],
                where="post",
                color=col,
                linestyle="--",
                linewidth=1.7,
                alpha=0.80,
                label=f"WPD: {g_lbl[:24]}",
            )
            all_t_max.append(float(np.nanmax(rc[0])))
            all_y_max.append(float(np.nanmax(rc[1])))

    # Unmatched predicted curves (e.g. extra/spurious arm or 3rd plotted arm in partial-ref figures)
    for aid, pc in sorted(pred_curves.items()):
        if aid in matched_pred_ids or pc["time"].size == 0:
            continue
        ax_km.step(
            pc["time"],
            pc["value"],
            where="post",
            color="#666666",
            linestyle=":",
            linewidth=1.8,
            alpha=0.85,
            label=f"KMD (unmatched): {str(pc.get('arm_label', aid))[:22]}",
        )
        all_t_max.append(float(np.nanmax(pc["time"])))
        all_y_max.append(float(np.nanmax(pc["value"])))

    # Unmatched WPD reference curves (e.g. missed arm)
    for g_lbl, rc in ref_curves.items():
        if g_lbl in matched_gt_labels or rc[0].size == 0:
            continue
        ax_km.step(
            rc[0],
            rc[1],
            where="post",
            color="#c62828",
            linestyle="-.",
            linewidth=1.9,
            alpha=0.90,
            label=f"WPD (MISSED): {g_lbl[:22]}",
        )
        all_t_max.append(float(np.nanmax(rc[0])))
        all_y_max.append(float(np.nanmax(rc[1])))

    # Axes styling
    x_unit = str(fig_spec.get("x_unit_plot") or "time")
    ax_km.set_xlabel(f"Time ({x_unit})", fontsize=9.5)
    if gt_ct == "cuminc":
        ax_km.set_ylabel("Cumulative Incidence F(t)", fontsize=9.5)
        ymax_data = max(all_y_max) if all_y_max else 0.25
        ax_km.set_ylim(-0.004, min(1.03, max(0.05, ymax_data * 1.18)))
    else:
        ax_km.set_ylabel("Survival Probability S(t)", fontsize=9.5)
        ax_km.set_ylim(-0.02, 1.03)
    if all_t_max:
        ax_km.set_xlim(0.0, max(all_t_max) * 1.03)
    ax_km.grid(True, linestyle=":", alpha=0.45)
    ax_km.set_title("Extracted KM Curve (solid) vs. WPD Reference (dashed)", fontsize=10.5, fontweight="bold", pad=6)

    if ax_km.get_legend_handles_labels()[0]:
        loc = "upper left" if gt_ct == "cuminc" else "upper right"
        ax_km.legend(loc=loc, fontsize=7.8, framealpha=0.88, ncol=1)

    # Note any excluded/flagged WPD arms (e.g. Lyles2007_hip Placebo)
    flagged_arms = [str(a.get("label", "")) for a in gt_arms if a.get("wpd_flagged")]
    if flagged_arms:
        ax_km.text(
            0.02,
            0.03,
            f"Note: WPD curve excluded & flagged ({', '.join(flagged_arms)})",
            transform=ax_km.transAxes,
            fontsize=7.8,
            color="#8a5300",
            bbox={"facecolor": "#fff8e1", "edgecolor": "#e0a800", "alpha": 0.92, "pad": 3},
        )

    # --- Header & Footer Diagnostic Text ---
    def _f(v: Optional[float], fmt: str = ".4f", suf: str = "") -> str:
        return "—" if (v is None or not np.isfinite(v)) else f"{v:{fmt}}{suf}"

    def _p(v: Optional[float]) -> str:
        return "—" if (v is None or not np.isfinite(v)) else f"{v * 100:.1f}%"

    title_line = f"[{status_tag}]  {metrics.figure_id}   |   {metrics.study}  ({metrics.domain} / {metrics.sub_domain})"
    sub_parts = [
        f"Arms: {metrics.pred_n_arms}/{metrics.gt_n_arms}",
        f"Type: {metrics.pred_curve_type or '—'} (GT: {metrics.gt_curve_type})",
        f"Curve MAE: {_f(metrics.curve_mae)} (Max: {_f(metrics.curve_max_err)})",
        f"X-Cov: {_p(metrics.x_span_coverage)}",
        f"Review: {'Yes' if metrics.needs_review else 'No'}",
    ]
    if metrics.rt_detected is not None:
        sub_parts.append(
            f"RT OCR: {'Det' if metrics.rt_detected else 'Miss'} / Exact={_p(metrics.rt_cell_exact_rate)} / N0={_p(metrics.rt_n0_exact_rate)}"
        )
    if metrics.gt_hr is not None:
        sub_parts.append(
            f"{metrics.effect_type or 'HR'}: Pub {_f(metrics.gt_hr, '.2f')} | WPD {_f(metrics.wpd_hr, '.2f')} "
            f"| AutoA {_f(metrics.pred_hr, '.2f')} | AutoB {_f(metrics.tier_b_hr, '.2f')}"
        )

    fig.suptitle(title_line, fontsize=11.5, fontweight="bold", color=banner_fg, y=0.98)
    fig.text(
        0.5,
        0.925,
        "   •   ".join(sub_parts),
        ha="center",
        va="center",
        fontsize=8.6,
        color=banner_fg,
        bbox={"facecolor": banner_bg, "edgecolor": "none", "pad": 4.5},
    )

    footer_parts = [
        f"Calib res: X={_f(metrics.x_residual_px, '.2f', 'px')}, Y={_f(metrics.y_residual_px, '.2f', 'px')}",
        f"RMST rel diff: {_f(metrics.curve_rmst_rel_pct, '.2f', '%')}",
        f"Source: {metrics.source_kind}",
        f"Runtime: {metrics.elapsed_s:.1f}s",
    ]
    fig.text(0.5, 0.015, "   |   ".join(footer_parts), ha="center", va="center", fontsize=8.0, color="#444444")

    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.89])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------

def _load_saved_figure_outputs(
    fig_dir: Path,
) -> tuple[Optional[dict[str, Any]], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    s_path = fig_dir / "summary.json"
    if not s_path.exists():
        return None, None, None
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    ipd_path = fig_dir / "ipd.csv"
    curves_path = fig_dir / "curves.csv"
    ipd_df = pd.read_csv(ipd_path) if ipd_path.exists() else None
    curves_df = pd.read_csv(curves_path) if curves_path.exists() else None
    return summary, ipd_df, curves_df


def run_benchmark(
    manifest_path: Path,
    out_dir: Path,
    weights_dir: Path = Path("weights"),
    pred_dir: Optional[Path] = None,
    hitl_dir: Optional[Path] = None,
    pipeline: Optional[KMDigitizePipeline] = None,
    domains: Optional[list[str]] = None,
    limit: Optional[int] = None,
    pass_curve_type: bool = False,
    save_qc_plots: bool = True,
) -> tuple[list[FigureEvalMetrics], dict[str, Any]]:
    """Run (or score pre-saved) benchmark figures listed in ``manifest_path`` and write reports."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    figures: list[dict[str, Any]] = list(manifest.get("figures") or [])
    if domains:
        dom_set = {d.lower() for d in domains}
        figures = [f for f in figures if str(f.get("domain", "")).lower() in dom_set]
    if limit is not None and limit > 0:
        figures = figures[: int(limit)]

    base_dir = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_plots_dir = out_dir / "qc_plots"
    if save_qc_plots:
        qc_plots_dir.mkdir(parents=True, exist_ok=True)

    pipe: Optional[KMDigitizePipeline] = pipeline
    if pred_dir is None and pipe is None:
        pipe = KMDigitizePipeline(weights_dir=weights_dir)

    rows: list[FigureEvalMetrics] = []
    all_comps: list[ComparisonEvalRecord] = []
    n_total_figs = len(figures)

    for idx_fig, spec in enumerate(figures, 1):
        fid = str(spec.get("id", "fig"))
        img_path = base_dir / str(spec.get("image", ""))
        gt_lms = sorted(
            {
                float(k)
                for arm in (spec.get("arms") or [])
                for k in (arm.get("landmarks") or {}).keys()
            }
        )
        summary_for_qc: Optional[dict[str, Any]] = None
        curves_df_for_qc: Optional[pd.DataFrame] = None
        qc_overlay_path: Optional[Path] = None

        if pred_dir is not None:
            sub = pred_dir / fid
            if not (sub / "summary.json").exists() and (pred_dir / "figures" / fid / "summary.json").exists():
                sub = pred_dir / "figures" / fid
            summary, ipd_df, curves_df = _load_saved_figure_outputs(sub)
            summary_for_qc = summary
            curves_df_for_qc = curves_df
            if (sub / "qc_overlay.png").exists():
                qc_overlay_path = sub / "qc_overlay.png"
            if summary is None:
                metrics = FigureEvalMetrics(
                    figure_id=fid,
                    source_image=str(spec.get("image", "")),
                    domain=str(spec.get("domain", "unknown")),
                    sub_domain=str(spec.get("sub_domain", "unknown")),
                    study=str(spec.get("study", "")),
                    gt_curve_type=str(spec.get("curve_type", "survival")),
                    gt_n_arms=int(spec.get("n_arms", len(spec.get("arms") or []))),
                    mode="saved_pred",
                    error=f"Missing {sub / 'summary.json'}",
                )
                comps = []
            else:
                metrics, comps = evaluate_figure_detailed(
                    spec, summary, ipd_df=ipd_df, curves_df=curves_df, base_dir=base_dir, mode="saved_pred"
                )
        else:
            assert pipe is not None
            t0 = time.perf_counter()
            try:
                crop_raw = spec.get("crop_box_frac")
                crop_tuple = tuple(float(v) for v in crop_raw) if crop_raw else None
                ct_ov = spec.get("curve_type") if pass_curve_type else None
                state = pipe.digitize(
                    img_path,
                    page_index=int(spec.get("page_index", 0)),
                    crop_box_frac=crop_tuple,  # type: ignore[arg-type]
                    landmark_times=gt_lms or None,
                    curve_type_override=ct_ov if ct_ov in ("survival", "cuminc") else None,
                )
                dt = time.perf_counter() - t0
                fig_out = out_dir / "figures" / fid
                export_outputs(state, fig_out)
                summary, ipd_df, curves_df = _load_saved_figure_outputs(fig_out)
                assert summary is not None
                summary_for_qc = summary
                curves_df_for_qc = curves_df
                if (fig_out / "qc_overlay.png").exists():
                    qc_overlay_path = fig_out / "qc_overlay.png"
                metrics, comps = evaluate_figure_detailed(
                    spec,
                    summary,
                    ipd_df=state.ipd_constrained if state.ipd_constrained is not None else ipd_df,
                    curves_df=curves_df,
                    base_dir=base_dir,
                    mode="auto",
                    elapsed_s=dt,
                )
                if state.arm_results_constrained:
                    metrics.ipd_refit_km_mae = float(np.mean([r.km_mae for r in state.arm_results_constrained]))
            except Exception as exc:
                metrics = FigureEvalMetrics(
                    figure_id=fid,
                    source_image=str(spec.get("image", "")),
                    domain=str(spec.get("domain", "unknown")),
                    sub_domain=str(spec.get("sub_domain", "unknown")),
                    study=str(spec.get("study", "")),
                    gt_curve_type=str(spec.get("curve_type", "survival")),
                    gt_n_arms=int(spec.get("n_arms", len(spec.get("arms") or []))),
                    mode="auto",
                    elapsed_s=time.perf_counter() - t0,
                    error=str(exc),
                )
                comps = []

        # Generate per-figure 2-panel diagnostic QC KM plot
        if save_qc_plots:
            try:
                ref_c = _load_ref_curves(spec, base_dir)
                cal_qc = (summary_for_qc or {}).get("calibration") or {}
                pred_c = _load_pred_curves(
                    curves_df_for_qc,
                    y_scale=cal_qc.get("y_scale"),
                    pred_curve_type=(summary_for_qc or {}).get("curve_type"),
                    gt_curve_type=str(spec.get("curve_type", "survival")),
                )
                qc_png = qc_plots_dir / f"{fid}_qc.png"
                render_benchmark_qc_plot(
                    fig_spec=spec,
                    metrics=metrics,
                    base_dir=base_dir,
                    out_png=qc_png,
                    qc_overlay_path=qc_overlay_path,
                    summary=summary_for_qc,
                    ref_curves=ref_c,
                    pred_curves=pred_c,
                )
                metrics.qc_plot = f"qc_plots/{fid}_qc.png"
            except Exception as qc_exc:
                metrics.notes.append(f"QC plot render warning: {qc_exc}")

        if pred_dir is None:
            mae_s = f"{metrics.curve_mae:.4f}" if (metrics.curve_mae is not None and np.isfinite(metrics.curve_mae)) else "—"
            err_s = f" ERR={metrics.error[:40]}" if metrics.error else ""
            print(
                f"[{idx_fig:3d}/{n_total_figs}] {fid:42s} arms={metrics.pred_n_arms}/{metrics.gt_n_arms} "
                f"MAE={mae_s} ({metrics.elapsed_s:.1f}s){err_s}",
                flush=True,
            )

        # Optional 4-way HITL overlay scoring from --hitl-dir
        if hitl_dir is not None:
            h_sub = hitl_dir / fid
            if not (h_sub / "summary.json").exists() and (hitl_dir / "figures" / fid / "summary.json").exists():
                h_sub = hitl_dir / "figures" / fid
            h_sum, h_ipd, h_curves = _load_saved_figure_outputs(h_sub)
            if h_sum is not None:
                h_m, h_comps = evaluate_figure_detailed(
                    spec, h_sum, ipd_df=h_ipd, curves_df=h_curves, base_dir=base_dir, mode="hitl"
                )
                metrics.hitl_hr = h_m.pred_hr
                metrics.hitl_curve_mae = h_m.curve_mae
                h_by_pair = {(c.active_arm.lower(), c.ref_arm.lower()): c for c in h_comps}
                for c in comps:
                    hc = h_by_pair.get((c.active_arm.lower(), c.ref_arm.lower()))
                    if hc is not None:
                        c.hitl_hr = hc.auto_tier_a_hr
                        c.hitl_log_abs_err = hc.auto_tier_a_log_abs_err
                        c.hitl_rel_err_pct = hc.auto_tier_a_rel_err_pct
                        c.hitl_in_pub_ci = hc.auto_tier_a_in_pub_ci

        rows.append(metrics)
        all_comps.extend(comps)

    agg = aggregate_benchmark_metrics(rows, comparisons=all_comps)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(out_dir / "benchmark_per_figure.csv", index=False)
    if all_comps:
        pd.DataFrame([asdict(c) for c in all_comps]).to_csv(out_dir / "benchmark_comparisons.csv", index=False)
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "aggregate": agg,
                "figures": [asdict(r) for r in rows],
                "comparisons": [asdict(c) for c in all_comps],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "benchmark_report.md").write_text(
        render_benchmark_markdown(rows, agg, comparisons=all_comps),
        encoding="utf-8",
    )
    return rows, agg


def write_manifest_template(dest: Path) -> None:
    """Write a starter ``ground_truth.json`` template for assembling a blind external validation set."""
    template = {
        "schema_version": 2,
        "description": "Blind external real-world KM validation manifest.",
        "figures": [
            {
                "id": "example_trial_os",
                "domain": "oncology",
                "sub_domain": "nsclc_os",
                "study": "Example Trial",
                "image": "example_trial_os.png",
                "page_index": 0,
                "crop_box_frac": None,
                "curve_type": "survival",
                "n_arms": 2,
                "has_printed_risk_table": True,
                "risk_table": {
                    "timepoints": [0, 12, 24],
                    "rows": [
                        {"label": "Active Drug", "counts": [240, 185, 118]},
                        {"label": "Placebo", "counts": [238, 152, 82]},
                    ],
                },
                "comparisons": [
                    {
                        "active_arm": "Active Drug",
                        "ref_arm": "Placebo",
                        "effect_type": "HR",
                        "published_effect": 0.68,
                        "published_ci": [0.54, 0.85],
                        "x_max_for_hr": None,
                    }
                ],
                "published_hr": 0.68,
                "ref_arm_label": "Placebo",
                "arms": [
                    {
                        "label": "Active Drug",
                        "ref_curve_csv": "ref_curves/example_trial_os__Active_Drug.csv",
                        "n": 240,
                        "tot_events": None,
                        "median": 24.5,
                        "landmarks": {"12": 0.78, "24": 0.51},
                    },
                    {
                        "label": "Placebo",
                        "ref_curve_csv": "ref_curves/example_trial_os__Placebo.csv",
                        "n": 238,
                        "tot_events": None,
                        "median": 17.2,
                        "landmarks": {"12": 0.64, "24": 0.36},
                    },
                ],
            }
        ],
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(template, indent=2), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kmdigitize-eval",
        description="Evaluate KMDigitize (Tier A/B auto or saved HITL exports) against a ground-truth KM validation manifest.",
    )
    parser.add_argument("manifest", nargs="?", type=Path, help="Path to ground_truth.json manifest")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval_benchmark"), help="Report output directory")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="ONNX weights directory")
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=None,
        help="Optional directory of saved exports (<pred_dir>/<figure_id>/summary.json) to score without re-running ML",
    )
    parser.add_argument(
        "--hitl-dir",
        type=Path,
        default=None,
        help="Optional directory of saved HITL exports to include side-by-side in a 4-way HR comparison",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Optional subset of domains to evaluate (e.g. --domains oncology osteoporosis hip_implants)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of figures to evaluate")
    parser.add_argument(
        "--pass-curve-type",
        action="store_true",
        help="Pass ground-truth curve_type override to pipeline instead of zero-touch curve_type='auto'",
    )
    parser.add_argument(
        "--no-qc-plots",
        action="store_true",
        help="Disable per-figure 2-panel diagnostic QC KM plot generation in <out-dir>/qc_plots/",
    )
    parser.add_argument("--init-template", type=Path, default=None, help="Write a starter ground_truth.json template and exit")
    args = parser.parse_args(argv)

    if args.init_template is not None:
        write_manifest_template(args.init_template)
        print(f"Wrote external validation template -> {args.init_template}")
        return

    if args.manifest is None or not args.manifest.exists():
        raise SystemExit("Provide an existing ground_truth.json manifest (or pass --init-template path.json).")

    rows, agg = run_benchmark(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        weights_dir=args.weights_dir,
        pred_dir=args.pred_dir,
        hitl_dir=args.hitl_dir,
        domains=args.domains,
        limit=args.limit,
        pass_curve_type=args.pass_curve_type,
        save_qc_plots=not args.no_qc_plots,
    )
    print(f"Evaluated {agg['n_succeeded']}/{agg['n_figures']} figures -> {args.out_dir / 'benchmark_report.md'}")
    print(f"  Arm count exact: {agg['arm_count_exact_rate'] * 100:.1f}% | Needs review: {agg['needs_review_rate'] * 100:.1f}%")
    if agg.get("median_curve_mae") is not None:
        print(f"  Curve MAE (median / mean): {agg['median_curve_mae']:.4f} / {agg['mean_curve_mae']:.4f}")
    if agg.get("mean_rt_cell_exact_rate") is not None:
        print(f"  Risk-table cell exact: {agg['mean_rt_cell_exact_rate'] * 100:.1f}% (n={agg['n_with_rt_gt']})")
    hr_blk = agg.get("hr_comparison_hr_only")
    if hr_blk:
        for k, lbl in [("wpd_guyot", "WPD+Guyot"), ("auto_tier_a", "Auto Tier A"), ("auto_tier_b", "Auto Tier B"), ("hitl", "HITL")]:
            if k in hr_blk and hr_blk[k]["median_log_abs_err"] is not None:
                s = hr_blk[k]
                print(f"  HR [{lbl:11s}]: med |log err|={s['median_log_abs_err']:.4f}, within ±10%={s['within_10pct_rate']*100:.1f}% (n={s['n_evaluated']}/{s['n_total']})")


if __name__ == "__main__":
    main()
