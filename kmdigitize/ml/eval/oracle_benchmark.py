"""Strictly non-circular 5-mode Oracle stage-decomposition benchmark & uncertainty calibration.

Isolates extraction vs. reconstruction error across 5 ablations:
1. `oracle_ceiling`:      GT curves + GT axes + GT risk table -> Stage 4 (irreducible ceiling)
2. `pred_axes_only`:      GT pixel curves + Pred axes + GT risk table -> isolates Stage 1/2 axes
3. `pred_risk_only`:      GT curves + GT axes + Pred risk table -> isolates Stage 2 risk-table OCR
4. `pred_curves_only`:    Pred pixel curves + GT axes + GT risk table -> isolates Stage 3 curves
5. `end_to_end`:          All predicted stages -> total system performance vs. oracle ceiling

Validation targets (published/true Medians, Landmarks, RMST, Cox log-HR) are NEVER
passed as reconstruction constraints, preventing circular evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from kmdigitize.ml.stage2_ocr.calibration import AxisCalibration
from kmdigitize.reconstruction.constrained_ipd import reconstruct_ipd_constrained
from kmdigitize.reconstruction.guyot import reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import compute_study_summary


@dataclass
class ArmCurveData:
    """Digitized or ground-truth pixel & data curve for one arm."""

    arm_id: int
    arm_label: str
    px_x: np.ndarray
    px_y: np.ndarray
    censor_px_x: Optional[np.ndarray] = None
    risk_counts: Optional[list[int]] = None


@dataclass
class OracleCase:
    """Ground-truth study case for stage-decomposed evaluation."""

    case_id: str
    gt_ipd: pd.DataFrame               # columns: arm_id, arm_label, time, status
    gt_calibration: AxisCalibration
    gt_arms: list[ArmCurveData]
    gt_risk_times: Optional[list[float]] = None
    curve_type: str = "survival"


@dataclass
class CasePrediction:
    """Model predictions for one OracleCase (any field may be None to default to GT)."""

    case_id: str
    pred_calibration: Optional[AxisCalibration] = None
    pred_arms: Optional[list[ArmCurveData]] = None
    pred_risk_times: Optional[list[float]] = None
    pred_risk_counts: Optional[list[list[int]]] = None
    uncertainty_score: Optional[float] = None


@dataclass
class StageModeReport:
    """Aggregate clinical metric gates for one ablation mode."""

    mode: str
    n_cases: int
    n_arms: int
    median_err_p50: Optional[float]
    median_err_p90: Optional[float]
    landmark_err_mean: float
    landmark_err_p90: float
    rmst_rel_err_p50: float
    rmst_rel_err_p90: float
    abs_delta_log_hr_p50: Optional[float]
    abs_delta_log_hr_p90: Optional[float]
    risk_table_exact_match_rate: float
    km_reproj_mae_mean: float
    per_case_log_hr_err: dict[str, float] = field(default_factory=dict)


@dataclass
class UncertaintyCalibrationReport:
    """Spearman correlation and selective-prediction error-at-coverage curve."""

    n_cases: int
    spearman_rho: float
    spearman_p_value: float
    error_at_coverage: dict[float, float]  # coverage fraction (e.g. 1.0, 0.9, 0.8, 0.7) -> mean error


def _reconstruct_case(
    case: OracleCase,
    calib: AxisCalibration,
    arms: list[ArmCurveData],
    risk_times: Optional[list[float]],
    risk_counts_per_arm: Optional[list[Optional[list[int]]]],
    solver: Literal["constrained", "guyot"] = "constrained",
    allow_gt_n_init_fallback: bool = True,
) -> tuple[pd.DataFrame, list[float], list[bool]]:
    """Convert pixel curves + calibration + risk table into reconstructed study IPD."""
    recon_dfs: list[pd.DataFrame] = []
    km_maes: list[float] = []
    exact_matches: list[bool] = []

    fn = reconstruct_ipd_constrained if solver == "constrained" else reconstruct_ipd_guyot

    for idx, arm in enumerate(arms):
        t_vals, y_vals = calib.px_to_data(arm.px_x, arm.px_y)
        c_times = None
        if arm.censor_px_x is not None and len(arm.censor_px_x) > 0:
            c_times, _ = calib.px_to_data(arm.censor_px_x, np.zeros_like(arm.censor_px_x))

        n_risk = None
        if risk_counts_per_arm is not None and idx < len(risk_counts_per_arm):
            n_risk = risk_counts_per_arm[idx]
        elif arm.risk_counts is not None:
            n_risk = arm.risk_counts

        if n_risk is None and not allow_gt_n_init_fallback:
            # Never leak ground-truth N into pred_risk_only / end_to_end evaluation!
            n_init_fb = 100
        else:
            n_init_fb = int(len(case.gt_ipd[case.gt_ipd["arm_id"] == arm.arm_id]))
        res = fn(
            times=t_vals,
            survival=y_vals,
            risk_times=risk_times if n_risk is not None else None,
            n_risk=n_risk,
            censor_times=c_times,
            n_init_fallback=n_init_fb,
            arm_id=arm.arm_id,
            arm_label=arm.arm_label,
            curve_type=case.curve_type,
            y_scale=calib.y_scale,
        )
        recon_dfs.append(res.ipd)
        km_maes.append(res.km_mae)
        exact_matches.append((res.risk_table_mae is None) or (res.risk_table_mae <= 1e-9))

    return pd.concat(recon_dfs, ignore_index=True), km_maes, exact_matches


def evaluate_oracle_decomposition(
    cases: list[OracleCase],
    predictions: dict[str, CasePrediction],
    solver: Literal["constrained", "guyot"] = "constrained",
) -> dict[str, StageModeReport]:
    """Run all 5 Oracle stage-decomposition modes and return numeric clinical gates per mode."""
    modes = [
        "oracle_ceiling",
        "pred_axes_only",
        "pred_risk_only",
        "pred_curves_only",
        "end_to_end",
    ]
    reports: dict[str, StageModeReport] = {}

    for mode in modes:
        med_errs: list[float] = []
        lm_errs: list[float] = []
        rmst_rel_errs: list[float] = []
        log_hr_errs: list[float] = []
        km_maes_all: list[float] = []
        exact_flags: list[bool] = []
        per_case_hr: dict[str, float] = {}
        n_arms_total = 0

        for case in cases:
            pred = predictions.get(case.case_id)

            use_pred_axes = mode in ("pred_axes_only", "end_to_end") and pred is not None and pred.pred_calibration is not None
            use_pred_risk = mode in ("pred_risk_only", "end_to_end") and pred is not None and pred.pred_risk_counts is not None
            use_pred_curves = mode in ("pred_curves_only", "end_to_end") and pred is not None and pred.pred_arms is not None

            calib = pred.pred_calibration if use_pred_axes else case.gt_calibration
            arms = pred.pred_arms if use_pred_curves else case.gt_arms
            assert calib is not None and arms is not None

            if use_pred_risk and pred is not None:
                r_times = pred.pred_risk_times if pred.pred_risk_times is not None else case.gt_risk_times
                r_counts: Optional[list[Optional[list[int]]]] = [rc for rc in (pred.pred_risk_counts or [])]
            else:
                r_times = case.gt_risk_times
                r_counts = [a.risk_counts for a in case.gt_arms]

            recon_ipd, km_maes, exacts = _reconstruct_case(
                case=case,
                calib=calib,
                arms=arms,
                risk_times=r_times,
                risk_counts_per_arm=r_counts,
                solver=solver,
                allow_gt_n_init_fallback=(not use_pred_risk),
            )
            km_maes_all.extend(km_maes)
            exact_flags.extend(exacts)

            max_t = float(case.gt_ipd["time"].max())
            lm_grid = [round(max_t * f, 4) for f in (0.25, 0.50, 0.75)]
            # Always compare RMST over the EXACT same horizon tau across GT and reconstructed IPD!
            gt_arm_ids = sorted(case.gt_ipd["arm_id"].unique().tolist())
            shared_tau = min(float(case.gt_ipd.loc[case.gt_ipd["arm_id"] == aid, "time"].max()) for aid in gt_arm_ids)
            gt_arms_st, gt_comps = compute_study_summary(case.gt_ipd, landmark_times=lm_grid, rmst_tau=shared_tau)
            pr_arms_st, pr_comps = compute_study_summary(recon_ipd, landmark_times=lm_grid, rmst_tau=shared_tau)

            gt_by_id = {s.arm_id: s for s in gt_arms_st}
            for ps in pr_arms_st:
                gs = gt_by_id.get(ps.arm_id)
                if gs is None:
                    continue
                n_arms_total += 1
                if gs.median is not None and ps.median is not None:
                    med_errs.append(abs(ps.median - gs.median))
                for lt, (g_sv, _, _) in gs.landmarks.items():
                    if lt in ps.landmarks:
                        lm_errs.append(abs(ps.landmarks[lt][0] - g_sv))
                if gs.rmst > 1e-9:
                    rmst_rel_errs.append(abs(ps.rmst - gs.rmst) / gs.rmst)

            if gt_comps and pr_comps:
                pr_comp_by_pair = {(c.ref_arm_id, c.comp_arm_id): c for c in pr_comps}
                case_hr_errs: list[float] = []
                for gc in gt_comps:
                    pc = pr_comp_by_pair.get((gc.ref_arm_id, gc.comp_arm_id))
                    if pc is None:
                        continue
                    if np.isfinite(gc.hazard_ratio) and np.isfinite(pc.hazard_ratio) and gc.hazard_ratio > 0 and pc.hazard_ratio > 0:
                        err = abs(float(np.log(pc.hazard_ratio)) - float(np.log(gc.hazard_ratio)))
                        log_hr_errs.append(err)
                        case_hr_errs.append(err)
                if case_hr_errs:
                    per_case_hr[case.case_id] = float(np.mean(case_hr_errs))

        reports[mode] = StageModeReport(
            mode=mode,
            n_cases=len(cases),
            n_arms=n_arms_total,
            median_err_p50=float(np.percentile(med_errs, 50)) if med_errs else None,
            median_err_p90=float(np.percentile(med_errs, 90)) if med_errs else None,
            landmark_err_mean=float(np.mean(lm_errs)) if lm_errs else 0.0,
            landmark_err_p90=float(np.percentile(lm_errs, 90)) if lm_errs else 0.0,
            rmst_rel_err_p50=float(np.percentile(rmst_rel_errs, 50)) if rmst_rel_errs else 0.0,
            rmst_rel_err_p90=float(np.percentile(rmst_rel_errs, 90)) if rmst_rel_errs else 0.0,
            abs_delta_log_hr_p50=float(np.percentile(log_hr_errs, 50)) if log_hr_errs else None,
            abs_delta_log_hr_p90=float(np.percentile(log_hr_errs, 90)) if log_hr_errs else None,
            risk_table_exact_match_rate=float(np.mean(exact_flags)) if exact_flags else 0.0,
            km_reproj_mae_mean=float(np.mean(km_maes_all)) if km_maes_all else 0.0,
            per_case_log_hr_err=per_case_hr,
        )

    return reports


def evaluate_uncertainty_calibration(
    uncertainty_scores: list[float] | np.ndarray,
    true_errors: list[float] | np.ndarray,
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7),
) -> UncertaintyCalibrationReport:
    """Measure whether scalar uncertainty/reprojection scores flag the actual bad cases.

    Higher uncertainty_scores should correlate positively with higher true_errors, so
    dropping the top (1 - coverage) most uncertain cases strictly lowers mean error.
    """
    u = np.asarray(uncertainty_scores, dtype=np.float64)
    e = np.asarray(true_errors, dtype=np.float64)
    valid = np.isfinite(u) & np.isfinite(e)
    u = u[valid]
    e = e[valid]
    n = len(u)
    if n < 2:
        return UncertaintyCalibrationReport(n_cases=n, spearman_rho=0.0, spearman_p_value=1.0, error_at_coverage={})

    rho_res = sp_stats.spearmanr(u, e)
    rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0
    pval = float(rho_res.pvalue) if np.isfinite(rho_res.pvalue) else 1.0

    # Sort from lowest uncertainty (most confident) to highest uncertainty (flagged for review)
    order = np.argsort(u, kind="mergesort")
    e_sorted = e[order]
    err_cov: dict[float, float] = {}
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        err_cov[float(cov)] = float(np.mean(e_sorted[:k]))

    return UncertaintyCalibrationReport(
        n_cases=n,
        spearman_rho=rho,
        spearman_p_value=pval,
        error_at_coverage=err_cov,
    )
