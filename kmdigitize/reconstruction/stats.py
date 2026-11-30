"""Summary survival statistics for verification against published clinical trial reports.

Pure NumPy/SciPy implementation (zero heavy dependencies, 100% offline):
- Per-arm Median survival + Brookmeyer-Crowley 95% CI (log-log Greenwood)
- Landmark survival probabilities (with 95% CI)
- Restricted Mean Survival Time (RMST)
- Two-arm / multi-arm Mantel-Haenszel Log-rank test (chi2, p-value)
- Pairwise Cox Proportional Hazards Hazard Ratio + 95% Wald CI + p-value (Efron ties default, matching R survival::coxph)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier


@dataclass
class ArmSummaryStats:
    arm_id: int
    arm_label: str
    n: int
    events: int
    censored: int
    median: Optional[float]
    median_ci_lower: Optional[float]
    median_ci_upper: Optional[float]
    rmst: float
    rmst_tau: float
    landmarks: dict[float, tuple[float, float, float]]  # t -> (S, lo, hi)


@dataclass
class PairwiseComparisonStats:
    ref_arm_label: str
    comp_arm_label: str
    hazard_ratio: float
    hr_ci_lower: float
    hr_ci_upper: float
    cox_p_value: float
    logrank_chi2: float
    logrank_p_value: float
    ref_arm_id: int = 0
    comp_arm_id: int = 1
    cox_converged: bool = True
    cox_separated: bool = False


def _km_eval_at(times: np.ndarray, values: np.ndarray, t_query: float) -> float:
    idx = int(np.searchsorted(times, t_query, side="right")) - 1
    idx = max(0, min(idx, len(values) - 1))
    return float(values[idx])


def _first_crossing(times: np.ndarray, values: np.ndarray, threshold: float = 0.5) -> Optional[float]:
    idx = np.where(values <= threshold + 1e-12)[0]
    if len(idx) == 0:
        return None
    i0 = int(idx[0])
    if abs(float(values[i0]) - threshold) <= 1e-12:
        below = np.where(values < threshold - 1e-12)[0]
        if len(below) > 0:
            return float(0.5 * (times[i0] + times[int(below[0])]))
    return float(times[i0])


def compute_arm_summary(
    ipd_arm: pd.DataFrame,
    landmark_times: Optional[list[float]] = None,
    rmst_tau: Optional[float] = None,
    start_time: float = 0.0,
) -> ArmSummaryStats:
    """Compute publication-comparable KM summary stats for a single arm over [start_time, tau]."""
    times = ipd_arm["time"].to_numpy(dtype=np.float64)
    status = ipd_arm["status"].to_numpy(dtype=np.int32)
    arm_id = int(ipd_arm["arm_id"].iloc[0]) if "arm_id" in ipd_arm.columns else 0
    arm_label = str(ipd_arm["arm_label"].iloc[0]) if "arm_label" in ipd_arm.columns else f"Arm {arm_id}"

    t0 = float(start_time)
    km = fit_kaplan_meier(times, status, start_time=t0)
    kt = km["times"]
    ks = km["survival"]
    klo = km["ci_lower"]
    khi = km["ci_upper"]

    median = _first_crossing(kt, ks, 0.5)
    med_lo = _first_crossing(kt, klo, 0.5)
    med_hi = _first_crossing(kt, khi, 0.5)

    t_max = float(np.max(times)) if len(times) > 0 else t0
    tau = max(t0, float(rmst_tau) if rmst_tau is not None else t_max)

    # Step-function integral of S(t) strictly over [start_time, tau] (H8: no fabricated [0, start_time] plateau!)
    in_tau = (kt >= t0 - 1e-12) & (kt <= tau)
    kt_in = kt[in_tau]
    ks_in = ks[in_tau]
    if len(kt_in) == 0:
        rmst = 0.0
    else:
        t_grid = np.concatenate((kt_in, [tau]))
        dt = np.maximum(np.diff(t_grid), 0.0)
        rmst = float(np.sum(dt * ks_in))

    lm_dict: dict[float, tuple[float, float, float]] = {}
    if landmark_times:
        for lt in landmark_times:
            lm_dict[float(lt)] = (
                _km_eval_at(kt, ks, lt),
                _km_eval_at(kt, klo, lt),
                _km_eval_at(kt, khi, lt),
            )

    return ArmSummaryStats(
        arm_id=arm_id,
        arm_label=arm_label,
        n=len(times),
        events=int(np.sum(status == 1)),
        censored=int(np.sum(status == 0)),
        median=median,
        median_ci_lower=med_lo,
        median_ci_upper=med_hi,
        rmst=rmst,
        rmst_tau=tau,
        landmarks=lm_dict,
    )


def logrank_test_two_arms(
    t1: np.ndarray,
    e1: np.ndarray,
    t2: np.ndarray,
    e2: np.ndarray,
) -> tuple[float, float]:
    """Exact Mantel-Haenszel two-sample log-rank test (returns chi2, two-sided p-value)."""
    t_all = np.concatenate([t1, t2])
    e_all = np.concatenate([e1, e2])
    event_times = np.unique(t_all[e_all == 1])

    O1_minus_E1 = 0.0
    V1 = 0.0
    for t in event_times:
        n1 = float(np.sum(t1 >= t))
        n2 = float(np.sum(t2 >= t))
        n = n1 + n2
        if n <= 1.0:
            continue
        d1 = float(np.sum((t1 == t) & (e1 == 1)))
        d2 = float(np.sum((t2 == t) & (e2 == 1)))
        d = d1 + d2
        e1_exp = d * (n1 / n)
        O1_minus_E1 += d1 - e1_exp
        V1 += (n1 * n2 * d * (n - d)) / (n * n * (n - 1.0))

    if V1 <= 1e-12:
        return 0.0, 1.0
    chi2 = float((O1_minus_E1 ** 2) / V1)
    pval = float(sp_stats.chi2.sf(chi2, df=1))
    return chi2, pval


def cox_ph_two_arms(
    t_ref: np.ndarray,
    e_ref: np.ndarray,
    t_comp: np.ndarray,
    e_comp: np.ndarray,
    max_iter: int = 30,
    ties: Literal["efron", "breslow"] = "efron",
) -> tuple[float, float, float, float]:
    """Two-arm Cox PH Hazard Ratio (comp vs ref) via Efron (default) or Breslow partial likelihood.

    Returns (HR, ci_lower, ci_upper, wald_p_value).
    """
    times = np.concatenate([t_ref, t_comp]).astype(np.float64)
    events = np.concatenate([e_ref, e_comp]).astype(np.int32)
    x = np.concatenate([np.zeros(len(t_ref)), np.ones(len(t_comp))]).astype(np.float64)

    order = np.argsort(times, kind="mergesort")
    times = times[order]
    events = events[order]
    x = x[order]

    event_times = np.unique(times[events == 1])
    if len(event_times) == 0:
        return 1.0, float("nan"), float("nan"), 1.0

    beta = 0.0
    info = 1.0
    for _ in range(max_iter):
        exp_bx = np.exp(np.clip(beta * x, -30.0, 30.0))
        grad = 0.0
        hess = 0.0
        for t in event_times:
            at_risk = times >= t
            is_ev = (times == t) & (events == 1)
            d_t = int(np.sum(is_ev))
            if d_t == 0:
                continue
            s0 = float(np.sum(exp_bx[at_risk]))
            s1 = float(np.sum((x * exp_bx)[at_risk]))
            s2 = float(np.sum((x * x * exp_bx)[at_risk]))

            if ties == "efron" and d_t > 1:
                d0 = float(np.sum(exp_bx[is_ev]))
                d1 = float(np.sum((x * exp_bx)[is_ev]))
                d2 = float(np.sum((x * x * exp_bx)[is_ev]))
                sum_mean = 0.0
                sum_var = 0.0
                inv_d = 1.0 / float(d_t)
                for ell in range(d_t):
                    w = ell * inv_d
                    a0 = max(s0 - w * d0, 1e-12)
                    a1 = s1 - w * d1
                    a2 = s2 - w * d2
                    mx = a1 / a0
                    vx = max((a2 / a0) - mx * mx, 0.0)
                    sum_mean += mx
                    sum_var += vx
                grad += float(np.sum(x[is_ev])) - sum_mean
                hess += sum_var
            else:
                mean_x = s1 / max(s0, 1e-12)
                var_x = max((s2 / max(s0, 1e-12)) - mean_x * mean_x, 0.0)
                grad += float(np.sum(x[is_ev])) - float(d_t) * mean_x
                hess += float(d_t) * var_x

        info = max(hess, 1e-12)
        step = grad / info
        beta = float(np.clip(beta + step, -10.0, 10.0))
        if abs(step) < 1e-8:
            break

    se = float(1.0 / np.sqrt(max(info, 1e-12)))
    z = 1.959963984540054
    hr = float(np.exp(beta))
    ci_lo = float(np.exp(beta - z * se))
    ci_hi = float(np.exp(beta + z * se))
    wald_p = float(2.0 * sp_stats.norm.sf(abs(beta / se)))
    return hr, ci_lo, ci_hi, wald_p


def compute_study_summary(
    ipd_df: pd.DataFrame,
    landmark_times: Optional[list[float]] = None,
    ref_arm_id: int = 0,
    rmst_tau: Optional[float] = None,
    start_time: float = 0.0,
) -> tuple[list[ArmSummaryStats], list[PairwiseComparisonStats]]:
    """Compute per-arm summary statistics and pairwise comparisons vs. ref_arm_id."""
    arm_ids = sorted(ipd_df["arm_id"].unique().tolist())
    max_t = float(ipd_df["time"].max())
    if landmark_times is None:
        span = max(max_t - start_time, 1e-6)
        landmark_times = [round(start_time + span * f, 2) for f in (0.25, 0.5, 0.75)]

    # Common RMST horizon = caller-specified rmst_tau OR min of arm max follow-ups
    eff_tau = (
        float(rmst_tau)
        if rmst_tau is not None
        else min(float(ipd_df.loc[ipd_df["arm_id"] == aid, "time"].max()) for aid in arm_ids)
    )

    arm_stats = [
        compute_arm_summary(
            ipd_df[ipd_df["arm_id"] == aid],
            landmark_times=landmark_times,
            rmst_tau=eff_tau,
            start_time=start_time,
        )
        for aid in arm_ids
    ]

    comparisons: list[PairwiseComparisonStats] = []
    if ref_arm_id in arm_ids and len(arm_ids) >= 2:
        ref_df = ipd_df[ipd_df["arm_id"] == ref_arm_id]
        ref_lbl = str(ref_df["arm_label"].iloc[0])
        t_ref = ref_df["time"].to_numpy(dtype=np.float64)
        e_ref = ref_df["status"].to_numpy(dtype=np.int32)

        for aid in arm_ids:
            if aid == ref_arm_id:
                continue
            comp_df = ipd_df[ipd_df["arm_id"] == aid]
            comp_lbl = str(comp_df["arm_label"].iloc[0])
            t_c = comp_df["time"].to_numpy(dtype=np.float64)
            e_c = comp_df["status"].to_numpy(dtype=np.int32)
            hr, lo, hi, cox_p = cox_ph_two_arms(t_ref, e_ref, t_c, e_c)
            chi2, lr_p = logrank_test_two_arms(t_ref, e_ref, t_c, e_c)
            log_hr = abs(float(np.log(hr))) if (np.isfinite(hr) and hr > 0) else 99.0
            separated = bool(log_hr >= 9.5 or not np.isfinite(hr) or int(np.sum(e_ref)) == 0 or int(np.sum(e_c)) == 0)
            comparisons.append(
                PairwiseComparisonStats(
                    ref_arm_label=ref_lbl,
                    comp_arm_label=comp_lbl,
                    hazard_ratio=hr,
                    hr_ci_lower=lo,
                    hr_ci_upper=hi,
                    cox_p_value=cox_p,
                    logrank_chi2=chi2,
                    logrank_p_value=lr_p,
                    ref_arm_id=int(ref_arm_id),
                    comp_arm_id=int(aid),
                    cox_converged=(not separated),
                    cox_separated=separated,
                )
            )

    return arm_stats, comparisons
