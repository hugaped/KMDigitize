"""Guyot (2012) and censoring-tick-enhanced Guyot IPD reconstruction from digitized KM curves.

References:
- Guyot P, Ades AE, Ouwens MJNM, Welton NJ. Enhanced secondary analysis of survival data:
  reconstructing the data from published Kaplan-Meier survival curves. BMC Med Res Methodol. 2012;12:9.
- Liu N, Zhou Y, Lee JJ. IPDfromKM: reconstruct individual patient data from published
  Kaplan-Meier survival curves. BMC Med Res Methodol. 2021;21:111.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier


@dataclass
class GuyotResult:
    """Reconstructed individual participant data and self-consistency diagnostics for one arm."""

    arm_id: int
    arm_label: str
    ipd: pd.DataFrame               # columns: arm_id, arm_label, time, status
    km_mae: float                   # MAE between input digitized S(t) and refitted KM S_hat(t)
    km_max_err: float               # Max absolute discrepancy in S(t)
    risk_table_mae: Optional[float] # Mean abs error in n.risk across risk-table timepoints
    n_reconstructed: int
    n_events: int
    n_censored: int
    risk_table_warnings: list[str] = field(default_factory=list)


def _insert_risk_anchors(
    t_s: np.ndarray,
    s_vals: np.ndarray,
    rt_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure every risk-table timepoint <= t_max is explicitly present in (t_s, s_vals).

    Prevents the IPDfromKM boundary-misalignment bug where midpoint censoring times
    ``0.5 * (t_s[upper[i]] + t_s[lower[i+1]])`` spill past ``rt_arr[i+1]`` when the
    digitized curve has no vertex exactly at ``rt_arr[i+1]``.
    """
    if len(t_s) == 0 or len(rt_arr) == 0:
        return t_s, s_vals
    t_max = float(t_s[-1])
    add_t: list[float] = []
    add_s: list[float] = []
    for rt in rt_arr:
        rt_f = float(rt)
        if rt_f < -1e-9 or rt_f > t_max + 1e-9:
            continue
        rt_c = max(0.0, min(rt_f, t_max))
        if np.any(np.abs(t_s - rt_c) <= 1e-9):
            continue
        idx = int(np.searchsorted(t_s, rt_c, side="right")) - 1
        idx = max(0, min(idx, len(s_vals) - 1))
        add_t.append(rt_c)
        add_s.append(float(s_vals[idx]))
    if not add_t:
        return t_s, s_vals
    t_new = np.concatenate([t_s, np.asarray(add_t, dtype=np.float64)])
    s_new = np.concatenate([s_vals, np.asarray(add_s, dtype=np.float64)])
    order = np.argsort(t_new, kind="mergesort")
    t_new = t_new[order]
    s_new = np.minimum.accumulate(s_new[order])
    return t_new, s_new


def _allocate_cens_to_steps(
    est_c: int,
    t_lo: float,
    t_hi: float,
    step_times: np.ndarray,
    in_int_ticks: np.ndarray,
) -> np.ndarray:
    """Distribute ``est_c`` censorings across step bins in ``[t_lo, t_hi)``.

    Anchors 1 subject per detected censoring tick when ticks are available, then
    spreads any residual unaccounted censorings uniformly instead of piling them
    onto a small number of detected ticks.
    """
    n_bins = len(step_times)
    c_step = np.zeros(n_bins, dtype=np.int64)
    if est_c <= 0 or n_bins == 0:
        return c_step

    span = max(t_hi - t_lo, 1e-9)
    if len(in_int_ticks) > 0:
        ticks = np.clip(in_int_ticks, t_lo, t_hi)
        if len(ticks) >= est_c:
            idx = np.round(np.linspace(0, len(ticks) - 1, est_c)).astype(int)
            c_times = ticks[idx]
            step_idx = np.clip(np.searchsorted(step_times, c_times, side="right") - 1, 0, n_bins - 1)
            return np.bincount(step_idx, minlength=n_bins).astype(np.int64)
        extra = est_c - len(ticks)
        tick_idx = np.clip(np.searchsorted(step_times, ticks, side="right") - 1, 0, n_bins - 1)
        c_step = np.bincount(tick_idx, minlength=n_bins).astype(np.int64)
    else:
        extra = est_c

    if extra <= 2000:
        u_fill = t_lo + (np.arange(1, extra + 1, dtype=np.float64) * span / (extra + 1.0))
        u_idx = np.clip(np.searchsorted(step_times, u_fill, side="right") - 1, 0, n_bins - 1)
        c_step += np.bincount(u_idx, minlength=n_bins).astype(np.int64)
    else:
        # Exact O(n_bins) count of uniform points t_lo + k * span / (extra + 1) in each step bin (zero O(N) alloc!)
        def _count_lt(x_arr: np.ndarray) -> np.ndarray:
            r = (x_arr - t_lo) * float(extra + 1) / span
            return np.clip(np.ceil(r - 1e-12) - 1.0, 0.0, float(extra)).astype(np.int64)

        if n_bins == 1:
            c_step[0] += extra
        else:
            edges = step_times[1:]
            cum_before = _count_lt(edges)
            bin_counts = np.empty(n_bins, dtype=np.int64)
            bin_counts[0] = cum_before[0]
            bin_counts[1:-1] = np.diff(cum_before)
            bin_counts[-1] = extra - cum_before[-1]
            c_step += np.maximum(bin_counts, 0)
    return c_step


from kmdigitize.ml.stage2_ocr.calibration import y_scale_divisor


def _prepare_curve(
    times: np.ndarray,
    values: np.ndarray,
    curve_type: str = "survival",
    y_scale: str = "proportion",
    start_time: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize input curve to monotonic non-increasing survival S(t) in [0, 1] anchored at (start_time, 1)."""
    t = np.asarray(times, dtype=np.float64)
    s = np.asarray(values, dtype=np.float64)
    div = y_scale_divisor(y_scale)
    if len(s) > 0:
        if div > 1.0:
            s = s / div
        elif curve_type not in ("cumhaz", "cumulative_hazard") and float(np.max(s)) > 1.05:
            s = s / 100.0
    if curve_type in ("cumhaz", "cumulative_hazard"):
        # Exact Nelson-Aalen relation: S(t) = exp(-H(t)), supporting H(t) > 1.0 cleanly
        s = np.exp(-np.maximum(s, 0.0))
    elif curve_type in ("cuminc", "cumulative_incidence"):
        s = 1.0 - s
    s = np.clip(s, 0.0, 1.0)

    order = np.argsort(t, kind="mergesort")
    t = t[order]
    s = s[order]

    t0 = 0.0 if start_time is None else float(start_time)
    if len(t) == 0 or t[0] > t0 + 1e-9:
        t = np.concatenate(([t0], t))
        s = np.concatenate(([1.0], s))
    else:
        t[0] = t0
        s[0] = max(s[0], 1.0) if s[0] > 0.98 else s[0]

    # Enforce strict non-increasing monotonicity (handles tiny digitization jitter)
    s = np.minimum.accumulate(s)

    # Deduplicate identical times keeping the lowest S(t) (post-step value)
    uniq_t, inv = np.unique(t, return_inverse=True)
    uniq_s = np.ones_like(uniq_t)
    for idx in range(len(uniq_t)):
        uniq_s[idx] = float(np.min(s[inv == idx]))
    return uniq_t, uniq_s


def reconstruct_ipd_guyot(
    times: np.ndarray,
    survival: np.ndarray,
    risk_times: Optional[list[float]] = None,
    n_risk: Optional[list[int]] = None,
    censor_times: Optional[np.ndarray] = None,
    total_events: Optional[int] = None,
    n_init_fallback: Optional[int] = None,
    arm_id: int = 0,
    arm_label: str = "Arm 1",
    curve_type: str = "survival",
    y_scale: str = "proportion",
    start_time: Optional[float] = None,
) -> GuyotResult:
    """Reconstruct IPD for one arm using Guyot (2012) with optional censoring-tick refinement.

    Args:
        times: Digitized x-coordinates (time).
        survival: Digitized y-coordinates (survival or cuminc, proportion or percent).
        risk_times: Optional risk-table timepoints.
        n_risk: Optional numbers at risk corresponding to risk_times.
        censor_times: Optional digitized censoring tick times (from Stage 3 detector).
        total_events: Optional total number of events reported in publication.
        n_init_fallback: Used only if no risk table is available.
        arm_id: Integer arm identifier.
        arm_label: Human-readable arm name.
        curve_type: "survival" or "cuminc".
        y_scale: "proportion" or "percent".
        start_time: Optional non-zero study start time (e.g. landmark or age axis).
    """
    eff_start = float(start_time) if start_time is not None else 0.0
    t_s, s_vals = _prepare_curve(times, survival, curve_type=curve_type, y_scale=y_scale, start_time=eff_start)
    t_max = float(t_s[-1])
    rt_warnings: list[str] = []

    has_risk = risk_times is not None and n_risk is not None and len(risk_times) >= 1 and len(n_risk) == len(risk_times)

    if has_risk:
        rt_arr = np.asarray(risk_times, dtype=np.float64)
        nr_arr = np.asarray(n_risk, dtype=np.int64)
        order_r = np.argsort(rt_arr)
        rt_arr = rt_arr[order_r]
        nr_arr = nr_arr[order_r]
        # Drop trailing intervals strictly beyond last curve point if n_risk == 0
        valid_r = (rt_arr <= t_max + 1e-6) | (nr_arr > 0)
        if np.any(valid_r):
            rt_arr = rt_arr[valid_r]
            nr_arr = nr_arr[valid_r]
        if np.any(np.diff(nr_arr) > 0):
            rt_warnings.append("Non-monotonic risk table counts detected; clamping to non-increasing.")
            nr_arr = np.minimum.accumulate(np.maximum(nr_arr, 0))
        n_init = int(nr_arr[0])
        if n_init > 50_000_000:
            raise ValueError(f"Implausible starting N={n_init:,} exceeds safety limit (50,000,000).")
        # Anchor exact risk-table timepoints into (t_s, s_vals) so interval boundaries align cleanly
        t_s, s_vals = _insert_risk_anchors(t_s, s_vals, rt_arr)
    else:
        n_init = int(n_init_fallback if n_init_fallback is not None else 100)
        if n_init > 50_000_000:
            raise ValueError(f"Implausible starting N={n_init:,} exceeds safety limit (50,000,000).")
        rt_arr = np.array([eff_start], dtype=np.float64)
        nr_arr = np.array([n_init], dtype=np.int64)

    K = len(t_s)
    t_max = float(t_s[-1])
    n_int = len(rt_arr)

    # Map each risk-table interval i to index range [lower[i], upper[i]] in t_s
    lower = np.zeros(n_int, dtype=np.int64)
    upper = np.zeros(n_int, dtype=np.int64)
    for i in range(n_int):
        idx_ge = np.where(t_s >= rt_arr[i] - 1e-9)[0]
        lower[i] = int(idx_ge[0]) if len(idx_ge) > 0 else K - 1
    for i in range(n_int - 1):
        upper[i] = max(lower[i], lower[i + 1] - 1)
    upper[n_int - 1] = K - 1

    cens_ticks = (
        np.sort(np.asarray(censor_times, dtype=np.float64))
        if censor_times is not None and len(censor_times) > 0
        else np.array([], dtype=np.float64)
    )

    n_hat = np.zeros(K + 1, dtype=np.float64)
    d = np.zeros(K, dtype=np.int64)
    cens_per_step = np.zeros(K, dtype=np.int64)
    km_hat = np.ones(K, dtype=np.float64)
    n_hat[0] = float(n_init)

    # Guyot iterative loop over intervals 0 .. n_int - 2 (where next n_risk is known)
    n_censor_int = np.zeros(n_int, dtype=np.int64)
    for i in range(n_int - 1):
        lo, hi = int(lower[i]), int(upper[i])
        n_start = float(nr_arr[i]) if i == 0 else min(float(nr_arr[i]), max(0.0, n_hat[lo]))
        n_next = float(nr_arr[i + 1])
        max_c = max(0, int(round(n_start - n_next)))

        s_start = max(float(s_vals[lo]), 1e-6)
        s_end = float(s_vals[min(hi + 1, K - 1)])
        # Initial Guyot estimate of censored subjects in interval i
        est_c_raw = n_start * (s_end / s_start) - n_next if s_start > 1e-6 else 0.0
        if est_c_raw < -max(3.0, 0.05 * max(n_start, 1.0)):
            rt_warnings.append(
                f"Interval {i} ([{rt_arr[i]:.2g}, {rt_arr[i+1]:.2g}]): n_risk[{i+1}]={int(n_next)} "
                f"exceeds no-censor expectation {n_start * (s_end / s_start):.1f} (possible OCR or curve error)."
            )
        est_c = int(np.clip(round(est_c_raw), 0, max_c))

        t_lo = float(rt_arr[i])
        t_hi = float(rt_arr[i + 1])
        in_int_ticks = cens_ticks[(cens_ticks >= t_lo - 1e-9) & (cens_ticks < t_hi - 1e-9)]

        d_local = np.zeros(hi - lo + 1, dtype=np.int64)
        km_local = np.zeros(hi - lo + 1, dtype=np.float64)
        n_local = np.zeros(hi - lo + 2, dtype=np.float64)
        c_step = np.zeros(hi - lo + 1, dtype=np.int64)

        # Iterative refinement (Guyot eq. 4-6) with strict [0, max_c] bounds
        for _ in range(20):
            c_step = _allocate_cens_to_steps(est_c, t_lo, t_hi, t_s[lo : hi + 1], in_int_ticks)

            km_prev = km_hat[lo - 1] if lo > 0 else 1.0
            d_local = np.zeros(hi - lo + 1, dtype=np.int64)
            km_local = np.zeros(hi - lo + 1, dtype=np.float64)
            n_local = np.zeros(hi - lo + 2, dtype=np.float64)
            n_local[0] = n_start

            for offset, k in enumerate(range(lo, hi + 1)):
                n_k = max(0.0, n_local[offset])
                if k == 0:
                    d_k = 0
                elif km_prev > 1e-9 and n_k > 0:
                    d_k = int(round(n_k * (1.0 - s_vals[k] / km_prev)))
                    d_k = int(np.clip(d_k, 0, int(round(n_k))))
                else:
                    d_k = 0
                d_local[offset] = d_k
                km_k = km_prev * (1.0 - d_k / n_k) if n_k > 0 else km_prev
                km_local[offset] = km_k
                km_prev = km_k
                c_k = int(min(c_step[offset], max(0, int(round(n_k)) - d_k)))
                c_step[offset] = c_k
                n_local[offset + 1] = max(0.0, n_k - d_k - c_k)

            n_end_pred = n_local[-1]
            diff = int(round(n_end_pred - n_next))
            if diff == 0:
                break
            new_est = int(np.clip(est_c + diff, 0, max_c))
            if new_est == est_c:
                break
            est_c = new_est

        n_censor_int[i] = int(np.sum(c_step))
        d[lo : hi + 1] = d_local
        cens_per_step[lo : hi + 1] = c_step
        km_hat[lo : hi + 1] = km_local
        n_hat[lo : hi + 2] = n_local

    # Final interval (from rt_arr[-1] to t_max)
    lo_last, hi_last = int(lower[-1]), int(upper[-1])
    n_tail_start = float(nr_arr[-1]) if n_int == 1 else max(0.0, n_hat[lo_last])
    n_tail_int = int(round(n_tail_start))
    if n_int > 1:
        prev_span = max(rt_arr[-1] - rt_arr[0], 1e-6)
        last_span = max(t_max - rt_arr[-1], 0.0)
        in_tail_ticks = cens_ticks[cens_ticks >= rt_arr[-1] - 1e-9]
        if len(in_tail_ticks) > 0:
            est_c_last = min(n_tail_int, len(in_tail_ticks))
        else:
            avg_rate = float(np.sum(n_censor_int[:-1])) / prev_span
            est_c_last = int(np.clip(round(avg_rate * last_span), 0, n_tail_int))
    else:
        in_tail_ticks = cens_ticks
        est_c_last = min(n_init, len(in_tail_ticks)) if len(in_tail_ticks) > 0 else 0

    def _sim_tail(c_total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c_loc = _allocate_cens_to_steps(
            c_total, float(rt_arr[-1]), max(t_max, float(rt_arr[-1])), t_s[lo_last : hi_last + 1], in_tail_ticks
        )
        d_loc = np.zeros(hi_last - lo_last + 1, dtype=np.int64)
        km_loc = np.zeros(hi_last - lo_last + 1, dtype=np.float64)
        n_loc = np.zeros(hi_last - lo_last + 2, dtype=np.float64)
        n_loc[0] = n_tail_start
        km_prev_loc = km_hat[lo_last - 1] if lo_last > 0 else 1.0
        for offset, k in enumerate(range(lo_last, hi_last + 1)):
            n_k = max(0.0, n_loc[offset])
            if k == 0:
                d_k = 0
            elif km_prev_loc > 1e-9 and n_k > 0:
                d_k = int(round(n_k * (1.0 - s_vals[k] / km_prev_loc)))
                d_k = int(np.clip(d_k, 0, int(round(n_k))))
            else:
                d_k = 0
            d_loc[offset] = d_k
            km_k = km_prev_loc * (1.0 - d_k / n_k) if n_k > 0 else km_prev_loc
            km_loc[offset] = km_k
            km_prev_loc = km_k
            c_k = int(min(c_loc[offset], max(0, int(round(n_k)) - d_k)))
            c_loc[offset] = c_k
            n_loc[offset + 1] = max(0.0, n_k - d_k - c_k)
        return d_loc, c_loc, km_loc, n_loc

    # Guyot Steps 7-8: if total_events is known, iteratively adjust tail censorings
    events_before_tail = int(np.sum(d[:lo_last])) if lo_last > 0 else 0
    if total_events is not None and events_before_tail >= int(total_events):
        d_tail = np.zeros(hi_last - lo_last + 1, dtype=np.int64)
        c_tail = np.zeros(hi_last - lo_last + 1, dtype=np.int64)
        km_prev_val = km_hat[lo_last - 1] if lo_last > 0 else 1.0
        km_tail = np.full(hi_last - lo_last + 1, km_prev_val, dtype=np.float64)
        n_tail_arr = np.full(hi_last - lo_last + 2, n_tail_start, dtype=np.float64)
    else:
        d_tail, c_tail, km_tail, n_tail_arr = _sim_tail(est_c_last)
        if total_events is not None:
            tot_ev = int(total_events)
            for _ in range(25):
                sum_d = events_before_tail + int(np.sum(d_tail))
                if sum_d == tot_ev:
                    break
                next_c = int(np.clip(est_c_last + (sum_d - tot_ev), 0, n_tail_int))
                if next_c == est_c_last:
                    break
                est_c_last = next_c
                d_tail, c_tail, km_tail, n_tail_arr = _sim_tail(est_c_last)

    d[lo_last : hi_last + 1] = d_tail
    cens_per_step[lo_last : hi_last + 1] = c_tail
    km_hat[lo_last : hi_last + 1] = km_tail
    n_hat[lo_last : hi_last + 2] = n_tail_arr

    # Assemble individual participant event & censoring rows via vectorized np.repeat (O(N) C-speed, low RAM)
    ev_mask = d > 0
    ev_t = np.repeat(t_s[ev_mask], d[ev_mask]) if np.any(ev_mask) else np.empty(0, dtype=np.float64)
    ev_s = np.ones(len(ev_t), dtype=np.int32)

    mid_t = np.empty(K, dtype=np.float64)
    if K > 1:
        mid_t[:-1] = 0.5 * (t_s[:-1] + t_s[1:])
    if K > 0:
        mid_t[-1] = t_s[-1]
    ce_mask = cens_per_step > 0
    ce_t = np.repeat(mid_t[ce_mask], cens_per_step[ce_mask]) if np.any(ce_mask) else np.empty(0, dtype=np.float64)
    ce_s = np.zeros(len(ce_t), dtype=np.int32)

    # Remaining survivors at end of follow-up are administratively censored at t_max
    n_remaining = max(0, n_init - len(ev_t) - len(ce_t))
    rem_t = np.full(n_remaining, t_max, dtype=np.float64) if n_remaining > 0 else np.empty(0, dtype=np.float64)
    rem_s = np.zeros(n_remaining, dtype=np.int32)

    ipd_df = pd.DataFrame(
        {
            "arm_id": arm_id,
            "arm_label": arm_label,
            "time": np.concatenate([ev_t, ce_t, rem_t]),
            "status": np.concatenate([ev_s, ce_s, rem_s]),
        }
    )

    # Self-consistency verification: re-fit KM on reconstructed IPD and evaluate at input t_s
    refit = fit_kaplan_meier(ipd_df["time"].to_numpy(), ipd_df["status"].to_numpy(), start_time=eff_start)
    refit_idx = np.clip(np.searchsorted(refit["times"], t_s, side="right") - 1, 0, len(refit["times"]) - 1)
    s_refit = refit["survival"][refit_idx]
    diffs = np.abs(s_vals - s_refit)
    km_mae = float(np.mean(diffs))
    km_max_err = float(np.max(diffs))

    rt_mae: Optional[float] = None
    if has_risk:
        obs_t = ipd_df["time"].to_numpy()
        pred_nr = np.array([int(np.sum(obs_t >= rt - 1e-6)) for rt in rt_arr], dtype=np.float64)
        rt_mae = float(np.mean(np.abs(pred_nr - nr_arr)))

    return GuyotResult(
        arm_id=arm_id,
        arm_label=arm_label,
        ipd=ipd_df,
        km_mae=km_mae,
        km_max_err=km_max_err,
        risk_table_mae=rt_mae,
        n_reconstructed=len(ipd_df),
        n_events=int(ipd_df["status"].sum()),
        n_censored=int((ipd_df["status"] == 0).sum()),
        risk_table_warnings=rt_warnings,
    )
