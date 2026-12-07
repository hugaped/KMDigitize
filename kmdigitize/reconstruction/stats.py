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
    idx = int(np.searchsorted(times, float(t_query) + 1e-12, side="right")) - 1
    idx = max(0, min(idx, len(values) - 1))
    return float(values[idx])


def _first_crossing(times: np.ndarray, values: np.ndarray, threshold: float = 0.5) -> Optional[float]:
    finite = np.isfinite(values)
    idx = np.where(finite & (values <= threshold + 1e-12))[0]
    if len(idx) == 0:
        return None
    i0 = int(idx[0])
    if abs(float(values[i0]) - threshold) <= 1e-12:
        below = np.where(finite & (values < threshold - 1e-12))[0]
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
    """Exact Mantel-Haenszel two-sample log-rank test in O(N log N) (returns chi2, two-sided p-value)."""
    t1_arr = np.asarray(t1, dtype=np.float64)
    e1_arr = (np.asarray(e1, dtype=np.int32) == 1).astype(np.int64)
    t2_arr = np.asarray(t2, dtype=np.float64)
    e2_arr = (np.asarray(e2, dtype=np.int32) == 1).astype(np.int64)

    if len(t1_arr) == 0 or len(t2_arr) == 0:
        return 0.0, 1.0

    t_all = np.concatenate([t1_arr, t2_arr])
    e_all = np.concatenate([e1_arr, e2_arr])
    g1 = np.concatenate([np.ones(len(t1_arr), dtype=np.int64), np.zeros(len(t2_arr), dtype=np.int64)])
    g2 = 1 - g1

    order = np.argsort(t_all, kind="mergesort")
    t_s = t_all[order]
    e_s = e_all[order]
    g1_s = g1[order]
    g2_s = g2[order]

    event_times = np.unique(t_s[e_s == 1])
    if len(event_times) == 0:
        return 0.0, 1.0

    idx_l = np.searchsorted(t_s, event_times, side="left")
    idx_r = np.searchsorted(t_s, event_times, side="right")

    pref_g1 = np.concatenate(([0], np.cumsum(g1_s)))
    pref_g2 = np.concatenate(([0], np.cumsum(g2_s)))
    pref_e1 = np.concatenate(([0], np.cumsum(e_s * g1_s)))
    pref_e2 = np.concatenate(([0], np.cumsum(e_s * g2_s)))

    n1 = (pref_g1[-1] - pref_g1[idx_l]).astype(np.float64)
    n2 = (pref_g2[-1] - pref_g2[idx_l]).astype(np.float64)
    n = n1 + n2
    valid = n > 1.0
    if not np.any(valid):
        return 0.0, 1.0

    d1 = (pref_e1[idx_r] - pref_e1[idx_l]).astype(np.float64)[valid]
    d2 = (pref_e2[idx_r] - pref_e2[idx_l]).astype(np.float64)[valid]
    n1_v = n1[valid]
    n2_v = n2[valid]
    n_v = n[valid]
    d_v = d1 + d2

    O1_minus_E1 = float(np.sum(d1 - d_v * (n1_v / n_v)))
    V1 = float(np.sum((n1_v * n2_v * d_v * (n_v - d_v)) / (n_v * n_v * (n_v - 1.0))))

    if V1 <= 1e-12:
        return 0.0, 1.0
    chi2 = float((O1_minus_E1 ** 2) / V1)
    pval = float(sp_stats.chi2.sf(chi2, df=1))
    return chi2, pval


def _cox_ph_two_arms_detailed(
    t_ref: np.ndarray,
    e_ref: np.ndarray,
    t_comp: np.ndarray,
    e_comp: np.ndarray,
    max_iter: int = 30,
    ties: Literal["efron", "breslow"] = "efron",
) -> tuple[float, float, float, float, bool]:
    """Internal two-arm Cox PH solver returning ``(HR, ci_lower, ci_upper, wald_p_value, converged)``."""
    t0 = np.asarray(t_ref, dtype=np.float64)
    ev0_in = (np.asarray(e_ref, dtype=np.int32) == 1).astype(np.int64)
    t1 = np.asarray(t_comp, dtype=np.float64)
    ev1_in = (np.asarray(e_comp, dtype=np.int32) == 1).astype(np.int64)

    if len(t0) == 0 or len(t1) == 0:
        return 1.0, float("nan"), float("nan"), 1.0, False

    times = np.concatenate([t0, t1])
    events = np.concatenate([ev0_in, ev1_in])
    x = np.concatenate([np.zeros(len(t0), dtype=np.int64), np.ones(len(t1), dtype=np.int64)])

    order = np.argsort(times, kind="mergesort")
    times = times[order]
    events = events[order]
    x = x[order]

    event_times = np.unique(times[events == 1])
    if len(event_times) == 0:
        return 1.0, float("nan"), float("nan"), 1.0, False

    # Precompute per-event-time risk counts & event counts once in O(N log N)
    idx_l = np.searchsorted(times, event_times, side="left")
    idx_r = np.searchsorted(times, event_times, side="right")

    pref_x1 = np.concatenate(([0], np.cumsum(x)))
    pref_x0 = np.concatenate(([0], np.cumsum(1 - x)))
    pref_ev1 = np.concatenate(([0], np.cumsum(events * x)))
    pref_ev0 = np.concatenate(([0], np.cumsum(events * (1 - x))))

    n0 = (pref_x0[-1] - pref_x0[idx_l]).astype(np.float64)
    n1 = (pref_x1[-1] - pref_x1[idx_l]).astype(np.float64)
    d0_cnt = (pref_ev0[idx_r] - pref_ev0[idx_l]).astype(np.float64)
    d1_cnt = (pref_ev1[idx_r] - pref_ev1[idx_l]).astype(np.float64)
    d_tot = d0_cnt + d1_cnt
    sum_ev1 = float(np.sum(d1_cnt))

    tied_idx = np.where(d_tot > 1.5)[0] if ties == "efron" else np.array([], dtype=np.int64)
    single_mask = d_tot <= 1.5 if ties == "efron" else np.ones(len(d_tot), dtype=bool)
    n0_s, n1_s, d_s = n0[single_mask], n1[single_mask], d_tot[single_mask]

    def _score_and_info(b: float) -> tuple[float, float]:
        eb = float(np.exp(np.clip(b, -30.0, 30.0)))
        if len(d_s) > 0:
            s0_s = np.maximum(n0_s + n1_s * eb, 1e-12)
            mx_s = (n1_s * eb) / s0_s
            vx_s = np.maximum(mx_s * (1.0 - mx_s), 0.0)
            s_mean = float(np.sum(d_s * mx_s))
            s_var = float(np.sum(d_s * vx_s))
        else:
            s_mean = 0.0
            s_var = 0.0

        for j in tied_idx:
            dt = int(round(d_tot[j]))
            w = np.arange(dt, dtype=np.float64) / float(dt)
            s0_j = n0[j] + n1[j] * eb
            s1_j = n1[j] * eb
            d0_j = d0_cnt[j] + d1_cnt[j] * eb
            d1_j = d1_cnt[j] * eb
            a0 = np.maximum(s0_j - w * d0_j, 1e-12)
            a1 = s1_j - w * d1_j
            mx_j = a1 / a0
            vx_j = np.maximum(mx_j * (1.0 - mx_j), 0.0)
            s_mean += float(np.sum(mx_j))
            s_var += float(np.sum(vx_j))
        return sum_ev1 - s_mean, max(s_var, 1e-12)

    beta = 0.0
    converged = False
    for _ in range(max_iter):
        grad, info = _score_and_info(beta)
        step = float(np.clip(grad / info, -2.5, 2.5))
        beta = float(np.clip(beta + step, -10.0, 10.0))
        if abs(step) < 1e-8:
            converged = True
            break

    # m13 fix: evaluate Fisher information at the FINAL beta (not the pre-final Newton step!)
    _, info_final = _score_and_info(beta)
    se = float(1.0 / np.sqrt(max(info_final, 1e-12)))
    z = 1.959963984540054
    hr = float(np.exp(beta))
    ci_lo = float(np.exp(beta - z * se))
    ci_hi = float(np.exp(beta + z * se))
    wald_p = float(2.0 * sp_stats.norm.sf(abs(beta / se)))
    return hr, ci_lo, ci_hi, wald_p, converged


def cox_ph_two_arms(
    t_ref: np.ndarray,
    e_ref: np.ndarray,
    t_comp: np.ndarray,
    e_comp: np.ndarray,
    max_iter: int = 30,
    ties: Literal["efron", "breslow"] = "efron",
) -> tuple[float, float, float, float]:
    """Two-arm Cox PH Hazard Ratio (comp vs ref) in O(N log N) via Efron (default) or Breslow partial likelihood.

    Returns (HR, ci_lower, ci_upper, wald_p_value).
    """
    hr, ci_lo, ci_hi, wald_p, _ = _cox_ph_two_arms_detailed(
        t_ref, e_ref, t_comp, e_comp, max_iter=max_iter, ties=ties
    )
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
            hr, lo, hi, cox_p, nr_conv = _cox_ph_two_arms_detailed(t_ref, e_ref, t_c, e_c)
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
                    cox_converged=(nr_conv and not separated),
                    cox_separated=separated,
                )
            )

    return arm_stats, comparisons
