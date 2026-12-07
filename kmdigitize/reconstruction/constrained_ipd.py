"""Hard-constraint censoring-aware IPD reconstruction and admissible ensemble uncertainty.

Upgrades classic Guyot (2012) and Rogula (2022) by combining:
- Exact risk-table interval conservation (`n_risk[i] - d_int[i] - c_int[i] == n_risk[i+1]`,
  achieving 0.0 risk-table MAE on all mathematically feasible tables),
- Exact sequential inverted-KM event allocation inside each interval (eliminating the
  within-interval hazard-weighting bias from unweighted log-drop apportionment),
- Anchoring censored subjects to detected censoring tick times (with confidence-ranked
  pruning when ticks exceed `C_i` and smooth residual fill when ticks are sparse),
- Optional `interval_events`, `aux_counts` (cumulative events/censoring), `total_events`,
  and Guyot average-rate tail fallback when tail ticks are absent,
- Stochastic admissible ensembles (propagating both censoring-timing and digitization
  uncertainty) for empirical 5th-95th percentile intervals on medians, landmarks, RMST, and HR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.reconstruction.guyot import GuyotResult, _prepare_curve
from kmdigitize.reconstruction.stats import compute_arm_summary, cox_ph_two_arms


@dataclass
class EnsembleIPDResult:
    """Admissible IPD reconstruction ensemble with empirical 5th-95th percentile intervals."""

    point_estimate: GuyotResult
    members: list[GuyotResult]
    exact_risk_table_match: bool
    median_p05: Optional[float]
    median_p50: Optional[float]
    median_p95: Optional[float]
    rmst_p05: float
    rmst_p50: float
    rmst_p95: float
    landmark_intervals: dict[float, tuple[float, float, float]] = field(default_factory=dict)


@dataclass
class PairwiseEnsembleHR:
    """Empirical HR uncertainty interval across paired admissible IPD ensembles."""

    ref_arm_label: str
    comp_arm_label: str
    hr_p05: float
    hr_p50: float
    hr_p95: float
    log_hr_std: float
    ref_arm_id: int = 0
    comp_arm_id: int = 1


def _hamilton_apportion(weights: np.ndarray, total: int) -> np.ndarray:
    """Exact largest-remainder integer apportionment summing identically to `total`."""
    n = len(weights)
    if n == 0 or total <= 0:
        return np.zeros(n, dtype=np.int64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    s = float(w.sum())
    if s <= 1e-12:
        w = np.ones(n, dtype=np.float64)
        s = float(n)
    exact = (w / s) * float(total)
    floors = np.floor(exact).astype(np.int64)
    rem = int(total - int(floors.sum()))
    if rem > 0:
        frac = exact - floors
        order = np.argsort(-frac, kind="mergesort")
        floors[order[:rem]] += 1
    return floors


MAX_RECONSTRUCT_N = 50_000_000
_UNIFORM_GRID_CAP = 1000


def _uniform_fill_grid(n_pts: int, t_lo: float, hi_safe: float) -> tuple[np.ndarray, np.ndarray]:
    """Return compact (timestamps, integer_counts) for ``n_pts`` uniform censorings in (t_lo, hi_safe).

    When ``n_pts <= _UNIFORM_GRID_CAP`` (all typical clinical trials), returns exact individual timestamps
    with count=1 each (bit-for-bit identical to classic spacing). For large EHR/registry cohorts
    (N up to millions), apportions counts evenly onto ``_UNIFORM_GRID_CAP`` uniform grid timestamps so
    downstream KM refitting and Cox PH stay O(1000) instead of iterating over millions of distinct floats.
    """
    if n_pts <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    span = max(hi_safe - t_lo, 0.0)
    if span <= 1e-9:
        return np.array([t_lo], dtype=np.float64), np.array([n_pts], dtype=np.int64)
    if n_pts <= _UNIFORM_GRID_CAP:
        grid = t_lo + (np.arange(1, n_pts + 1, dtype=np.float64) * span / (n_pts + 1.0))
        return grid, np.ones(n_pts, dtype=np.int64)
    grid = t_lo + (np.arange(1, _UNIFORM_GRID_CAP + 1, dtype=np.float64) * span / (_UNIFORM_GRID_CAP + 1.0))
    q, rem = divmod(n_pts, _UNIFORM_GRID_CAP)
    counts = np.full(_UNIFORM_GRID_CAP, q, dtype=np.int64)
    if rem > 0:
        # Spread remainder evenly across the grid
        idx = np.round(np.linspace(0, _UNIFORM_GRID_CAP - 1, rem)).astype(np.int64)
        counts[idx] += 1
    return grid, counts


def _fast_cum_c_for_interval(
    n_cens: int,
    t_lo: float,
    t_hi: float,
    step_times: np.ndarray,
    in_int_ticks: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute exact ``cum_c = searchsorted(c_times, step_times, side='left')`` in O(len(step_times)) without O(N) alloc."""
    n_steps = len(step_times)
    if n_cens <= 0 or n_steps == 0:
        return np.zeros(n_steps, dtype=np.int64)
    hi_safe = max(t_lo, t_hi - eps)
    span = max(hi_safe - t_lo, 0.0)
    if span <= 1e-9:
        return np.where(step_times > t_lo, n_cens, 0).astype(np.int64)

    ticks = np.clip(in_int_ticks, t_lo, hi_safe)
    n_ticks = len(ticks)
    if n_ticks == 0:
        grid, counts = _uniform_fill_grid(n_cens, t_lo, hi_safe)
        pref = np.concatenate(([0], np.cumsum(counts)))
        return pref[np.searchsorted(grid, step_times, side="left")].astype(np.int64)
    if n_ticks < n_cens:
        c_ticks = np.searchsorted(ticks, step_times, side="left").astype(np.int64)
        grid, counts = _uniform_fill_grid(n_cens - n_ticks, t_lo, hi_safe)
        pref = np.concatenate(([0], np.cumsum(counts)))
        return c_ticks + pref[np.searchsorted(grid, step_times, side="left")].astype(np.int64)
    # n_ticks >= n_cens (ticks is small, typically <= few hundred) -> exact direct placement
    c_t = _place_censor_times_in_interval(n_cens, t_lo, t_hi, in_int_ticks, None, eps=eps)
    return np.searchsorted(c_t, step_times, side="left").astype(np.int64)


def _place_censor_times_in_interval(
    n_cens: int,
    t_lo: float,
    t_hi: float,
    in_int_ticks: np.ndarray,
    rng: Optional[np.random.Generator],
    in_int_scores: Optional[np.ndarray] = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Place `n_cens` censoring timestamps strictly inside [t_lo, t_hi - eps].

    Strategy:
    - If `len(ticks) == n_cens`: anchor directly at the detected ticks.
    - If `len(ticks) > n_cens`: keep the `n_cens` highest-confidence ticks when
      `in_int_scores` is provided, otherwise subsample evenly without replacement.
    - If `0 < len(ticks) < n_cens`: anchor 1 censored subject at every detected tick
      and distribute the residual `n_cens - len(ticks)` smoothly across `[t_lo, hi_safe]`
      (avoids piling all censorings onto 1-2 sparse/false-positive ticks).
    - If no ticks are present: uniform (deterministic) or random uniform (stochastic) spacing.
    """
    if n_cens <= 0:
        return np.array([], dtype=np.float64)
    hi_safe = max(t_lo, t_hi - eps)
    span = max(hi_safe - t_lo, 0.0)
    if span <= 1e-9:
        return np.full(n_cens, t_lo, dtype=np.float64)

    ticks = np.clip(in_int_ticks, t_lo, hi_safe)
    n_ticks = len(ticks)
    if n_ticks > 0:
        if n_ticks == n_cens:
            chosen = ticks.copy()
        elif n_ticks > n_cens:
            if in_int_scores is not None and len(in_int_scores) == n_ticks:
                scores = np.maximum(np.asarray(in_int_scores, dtype=np.float64), 1e-6)
                if rng is None:
                    top_idx = np.argsort(-scores, kind="mergesort")[:n_cens]
                    chosen = np.sort(ticks[top_idx])
                else:
                    probs = scores / float(scores.sum())
                    sel = rng.choice(n_ticks, size=n_cens, replace=False, p=probs)
                    chosen = np.sort(ticks[sel])
            elif rng is None:
                idx = np.round(np.linspace(0, n_ticks - 1, n_cens)).astype(int)
                chosen = ticks[idx].copy()
            else:
                chosen = np.sort(rng.choice(ticks, size=n_cens, replace=False))
        else:
            extra = n_cens - n_ticks
            if rng is None:
                grid, counts = _uniform_fill_grid(extra, t_lo, hi_safe)
                fill = np.repeat(grid, counts)
            elif extra > _UNIFORM_GRID_CAP:
                grid = np.sort(rng.uniform(t_lo, hi_safe, size=_UNIFORM_GRID_CAP))
                q, rem = divmod(extra, _UNIFORM_GRID_CAP)
                counts = np.full(_UNIFORM_GRID_CAP, q, dtype=np.int64)
                if rem > 0:
                    counts[:rem] += 1
                fill = np.repeat(grid, counts)
            else:
                fill = rng.uniform(t_lo, hi_safe, size=extra)
            chosen = np.sort(np.concatenate([ticks, fill]))

        if rng is not None:
            if n_cens <= _UNIFORM_GRID_CAP:
                jitter = rng.normal(0.0, 0.015 * span, size=n_cens)
                chosen = np.sort(np.clip(chosen + jitter, t_lo, hi_safe))
            else:
                uniq_v, uniq_c = np.unique(chosen, return_counts=True)
                jitter = rng.normal(0.0, 0.015 * span, size=len(uniq_v))
                uniq_j = np.sort(np.clip(uniq_v + jitter, t_lo, hi_safe))
                chosen = np.repeat(uniq_j, uniq_c)
        return chosen

    if rng is None:
        grid, counts = _uniform_fill_grid(n_cens, t_lo, hi_safe)
        return np.repeat(grid, counts)

    if n_cens > _UNIFORM_GRID_CAP:
        u = np.sort(rng.uniform(0.02, 0.98, size=_UNIFORM_GRID_CAP))
        grid = t_lo + u * span
        q, rem = divmod(n_cens, _UNIFORM_GRID_CAP)
        counts = np.full(_UNIFORM_GRID_CAP, q, dtype=np.int64)
        if rem > 0:
            counts[:rem] += 1
        return np.repeat(grid, counts)

    u = np.sort(rng.uniform(0.02, 0.98, size=n_cens))
    return t_lo + u * span


def _eval_km_sequence(
    n_start: int,
    s_prev_end: float,
    step_survs: np.ndarray,
    cum_c: np.ndarray,
    total_c: int,
    d_vec: np.ndarray,
) -> tuple[float, float, bool]:
    """Evaluate exact KM squared error and feasibility for integer event counts `d_vec`."""
    n_steps = len(step_survs)
    n_cur = float(n_start)
    s_cur = float(s_prev_end)
    sq_err = 0.0
    prev_c = 0
    for k in range(n_steps):
        c_here = int(cum_c[k])
        n_cur -= float(c_here - prev_c)
        prev_c = c_here
        dk = int(d_vec[k])
        if dk < 0 or dk > n_cur + 1e-9:
            return float("inf"), s_cur, False
        if n_cur > 0.0 and dk > 0:
            s_cur *= 1.0 - dk / n_cur
            n_cur -= float(dk)
        diff = s_cur - float(step_survs[k])
        sq_err += diff * diff
    if n_cur - float(total_c - prev_c) < -1e-9:
        return float("inf"), s_cur, False
    return sq_err, s_cur, True


def _fit_events_exact_km(
    n_start: int,
    s_prev_end: float,
    step_times: np.ndarray,
    step_survs: np.ndarray,
    c_times: Optional[np.ndarray],
    d_target: Optional[int],
    cum_c_override: Optional[np.ndarray] = None,
    total_c_override: Optional[int] = None,
) -> tuple[np.ndarray, float, float, bool]:
    """Solve step event counts via exact inverted-KM recursion, optionally constrained to `sum(d) == d_target`.

    Unlike unweighted log-drop apportionment, this tracks the exact shrinking risk set
    `n_k` across the interval so early drops (large `n_k`) and late drops (small `n_k`)
    receive unbiased event counts. When `d_target` is specified and differs slightly from
    the unconstrained KM sum, greedy +-1 coordinate refinement minimizes interval KM SSE
    while strictly preserving risk-set feasibility.
    """
    n_steps = len(step_times)
    total_c = int(total_c_override) if total_c_override is not None else (len(c_times) if c_times is not None else 0)
    if n_steps == 0:
        ok = (d_target is None or d_target == 0) and (total_c <= n_start)
        return np.zeros(0, dtype=np.int64), 0.0, s_prev_end, ok

    if cum_c_override is not None:
        cum_c = cum_c_override
    else:
        assert c_times is not None
        cum_c = np.searchsorted(c_times, step_times, side="left")

    # 1. Exact unconstrained inverted-KM forward pass
    d_vec = np.zeros(n_steps, dtype=np.int64)
    n_before = np.zeros(n_steps, dtype=np.float64)
    s_before = np.zeros(n_steps, dtype=np.float64)
    n_cur = float(n_start)
    s_cur = float(s_prev_end)
    prev_c = 0
    for k in range(n_steps):
        c_here = int(cum_c[k])
        n_cur -= float(c_here - prev_c)
        prev_c = c_here
        if n_cur < -1e-9:
            return d_vec, float("inf"), s_cur, False
        n_before[k] = max(0.0, n_cur)
        s_before[k] = s_cur
        if s_cur > 1e-9 and n_cur > 0.0:
            dk = int(round(n_cur * max(0.0, 1.0 - float(step_survs[k]) / s_cur)))
            dk = int(np.clip(dk, 0, int(round(n_cur))))
        else:
            dk = 0
        d_vec[k] = dk
        if n_cur > 0.0 and dk > 0:
            s_cur *= 1.0 - dk / n_cur
            n_cur -= float(dk)

    # Ensure trailing censorings after last step fit in n_cur
    tail_c = total_c - prev_c
    if d_target is None:
        if n_cur - float(tail_c) < -1e-9:
            return d_vec, float("inf"), s_cur, False
        sq_err, s_end, ok = _eval_km_sequence(n_start, s_prev_end, step_survs, cum_c, total_c, d_vec)
        return d_vec, sq_err, s_end, ok

    if d_target < 0 or d_target + total_c > n_start:
        return d_vec, float("inf"), s_cur, False

    # Maximum cumulative events permitted up to step k: sum(d[:k+1]) <= n_start - cum_c[k]
    cap_cum = np.maximum(0, n_start - cum_c)
    if int(cap_cum[-1]) < d_target:
        return d_vec, float("inf"), s_cur, False

    # If unconstrained pass violated any intermediate cap (e.g. from tail censorings), trim back
    cur_cum = 0
    for k in range(n_steps):
        max_here = int(cap_cum[k]) - cur_cum
        if d_vec[k] > max_here:
            d_vec[k] = max(0, max_here)
        cur_cum += int(d_vec[k])

    rem = int(d_target) - int(d_vec.sum())

    # 2. Fast bulk adjustment when |rem| is large using risk-weighted expected drops
    if abs(rem) > 8:
        if rem < 0:
            # Scale down existing events proportionally, keeping at least 0
            keep_total = int(d_target)
            d_vec = _hamilton_apportion(d_vec.astype(np.float64), keep_total)
        else:
            # Expected additional events weighted by n_before * relative drop
            rel_drops = np.maximum(0.0, 1.0 - step_survs / np.maximum(s_before, 1e-6))
            weights = n_before * rel_drops
            if float(weights.sum()) <= 1e-12:
                weights = np.maximum(n_before, 1e-6)
            add_bulk = _hamilton_apportion(weights, rem - 4)
            d_vec = d_vec + add_bulk
            # Enforce cumulative capacity caps
            cur_cum = 0
            for k in range(n_steps):
                max_here = int(cap_cum[k]) - cur_cum
                if d_vec[k] > max_here:
                    d_vec[k] = max(0, max_here)
                cur_cum += int(d_vec[k])
        rem = int(d_target) - int(d_vec.sum())

    # 2b. Water-filling cap guard if bulk add got heavily clipped by intermediate capacity constraints
    if rem > 48:
        for _ in range(4):
            if rem <= 48:
                break
            cum_d = np.cumsum(d_vec)
            slack = cap_cum - cum_d
            min_slack_suffix = np.minimum.accumulate(slack[::-1])[::-1]
            avail = np.where(min_slack_suffix > 0)[0]
            if len(avail) == 0:
                return d_vec, float("inf"), s_cur, False
            chunk = min(rem - 8, int(min_slack_suffix[avail[0]]))
            if chunk <= 0:
                break
            add_w = np.maximum(n_before[avail], 1.0)
            add_vec = _hamilton_apportion(add_w, chunk)
            d_vec[avail] += add_vec
            cur_cum = 0
            for k in range(n_steps):
                max_here = int(cap_cum[k]) - cur_cum
                if d_vec[k] > max_here:
                    d_vec[k] = max(0, max_here)
                cur_cum += int(d_vec[k])
            new_rem = int(d_target) - int(d_vec.sum())
            if new_rem == rem:
                break
            rem = new_rem

    # 3. Exact greedy +-1 coordinate refinement minimizing interval KM SSE
    if rem != 0:
        sign = 1 if rem > 0 else -1
        # Candidate pool: prioritize steps with drops or non-zero events if n_steps is large
        s_ref = np.concatenate(([max(s_prev_end, 1e-6)], np.maximum(step_survs, 1e-6)))
        step_drops = np.maximum(0.0, s_ref[:-1] - s_ref[1:])
        for _ in range(abs(rem)):
            if sign > 0:
                cum_d = np.cumsum(d_vec)
                slack = cap_cum - cum_d
                # Step k can be incremented iff slack[j] >= 1 for all j >= k
                min_slack_suffix = np.minimum.accumulate(slack[::-1])[::-1]
                cand_idx = np.where(min_slack_suffix >= 1)[0]
            else:
                cand_idx = np.where(d_vec > 0)[0]

            if len(cand_idx) == 0:
                return d_vec, float("inf"), s_cur, False

            if len(cand_idx) > 24:
                # Score candidates by local drop magnitude + current event count to bound inner cost
                priority = step_drops[cand_idx] + 1e-4 * d_vec[cand_idx]
                top_local = np.argsort(-priority, kind="mergesort")[:24]
                cand_idx = cand_idx[top_local]

            best_k = -1
            best_err = float("inf")
            for k in cand_idx:
                d_vec[k] += sign
                err_k, _, ok_k = _eval_km_sequence(n_start, s_prev_end, step_survs, cum_c, total_c, d_vec)
                d_vec[k] -= sign
                if ok_k and err_k < best_err:
                    best_err = err_k
                    best_k = int(k)

            if best_k < 0:
                return d_vec, float("inf"), s_cur, False
            d_vec[best_k] += sign

    sq_err, s_end, ok = _eval_km_sequence(n_start, s_prev_end, step_survs, cum_c, total_c, d_vec)
    return d_vec, sq_err, s_end, ok


def _solve_interval_exact(
    n_start: int,
    n_next: int,
    s_prev_end: float,
    t_lo: float,
    t_hi: float,
    step_times: np.ndarray,
    step_survs: np.ndarray,
    in_int_ticks: np.ndarray,
    rng: Optional[np.random.Generator],
    in_int_scores: Optional[np.ndarray] = None,
    fixed_events: Optional[int] = None,
    fixed_censors: Optional[int] = None,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve one risk-table interval [t_lo, t_hi) with exact conservation D + C = n_start - n_next.

    Returns (event_times, censor_times, s_end_hat).
    """
    delta = max(0, int(n_start) - int(n_next))
    if delta == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), s_prev_end

    n_steps = len(step_times)
    if n_steps == 0:
        c_t = _place_censor_times_in_interval(
            delta, t_lo, t_hi, in_int_ticks, rng, in_int_scores=in_int_scores, eps=eps
        )
        return np.array([], dtype=np.float64), c_t, s_prev_end

    s_ref = np.concatenate(([max(s_prev_end, 1e-6)], np.maximum(step_survs, 1e-6)))
    log_drops = np.maximum(0.0, np.log(s_ref[:-1]) - np.log(s_ref[1:]))
    has_drop = float(log_drops.sum()) > 1e-7

    if not has_drop and fixed_events is None:
        c_t = _place_censor_times_in_interval(
            delta, t_lo, t_hi, in_int_ticks, rng, in_int_scores=in_int_scores, eps=eps
        )
        return np.array([], dtype=np.float64), c_t, s_prev_end

    # Analytical Guyot initial guess for C_i, or exact fixed count from aux_counts / interval_events
    s_end_target = float(step_survs[-1])
    c_guess = int(round(max(0.0, min(float(delta), n_start * (s_end_target / max(s_prev_end, 1e-6)) - n_next))))

    if fixed_censors is not None:
        cand_cs = [int(np.clip(fixed_censors, 0, delta))]
    elif fixed_events is not None:
        cand_cs = [int(np.clip(delta - fixed_events, 0, delta))]
    elif delta <= 80:
        cand_cs = list(range(0, delta + 1))
    else:
        rad = max(25, delta // 3)
        lo_c = max(0, c_guess - rad)
        hi_c = min(delta, c_guess + rad)
        if hi_c - lo_c <= 220:
            cand_cs = list(range(lo_c, hi_c + 1))
        else:
            # Coarse-to-fine grid around c_guess for large-N cohorts (e.g. N=17,662 -> 10x faster & exact)
            stride = max(1, (hi_c - lo_c) // 90)
            coarse = sorted(set(list(range(lo_c, hi_c + 1, stride)) + [c_guess, hi_c]))
            cand_cs = coarse

    best_loss = float("inf")
    best_d_vec: Optional[np.ndarray] = None
    best_s_end = s_prev_end
    best_c_cand = c_guess
    evaluated_cs: set[int] = set()

    sub_seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else None
    use_fast_cum = (rng is None) and (in_int_scores is None or len(in_int_ticks) < delta)

    def _eval_candidates(c_list: list[int]) -> None:
        nonlocal best_loss, best_d_vec, best_s_end, best_c_cand
        for c_cand in c_list:
            if c_cand in evaluated_cs:
                continue
            evaluated_cs.add(c_cand)
            d_cand = delta - c_cand
            if use_fast_cum and (len(in_int_ticks) <= c_cand or in_int_scores is None):
                cum_c = _fast_cum_c_for_interval(c_cand, t_lo, t_hi, step_times, in_int_ticks, eps=eps)
                d_vec, sq_err, s_cur, feasible = _fit_events_exact_km(
                    n_start=n_start,
                    s_prev_end=s_prev_end,
                    step_times=step_times,
                    step_survs=step_survs,
                    c_times=None,
                    d_target=d_cand,
                    cum_c_override=cum_c,
                    total_c_override=c_cand,
                )
            else:
                local_rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
                c_times = _place_censor_times_in_interval(
                    c_cand, t_lo, t_hi, in_int_ticks, local_rng, in_int_scores=in_int_scores, eps=eps
                )
                d_vec, sq_err, s_cur, feasible = _fit_events_exact_km(
                    n_start=n_start,
                    s_prev_end=s_prev_end,
                    step_times=step_times,
                    step_survs=step_survs,
                    c_times=c_times,
                    d_target=d_cand,
                )
            if not feasible:
                continue

            # Dimensionless tie-breaker toward observed tick count ONLY when KM MSE is virtually tied
            # (must stay << KM squared error even on large-N low-incidence 0-0.04 vaccine trials!)
            tick_prior = (
                1e-9 * abs(c_cand - len(in_int_ticks)) / float(max(delta, 1))
                if len(in_int_ticks) > 0
                else 0.0
            )
            loss = (sq_err / n_steps) + tick_prior
            if loss < best_loss:
                best_loss = loss
                best_s_end = s_cur
                best_c_cand = c_cand
                best_d_vec = d_vec.copy()

    _eval_candidates(cand_cs)
    if fixed_censors is None and fixed_events is None and delta > 80:
        rad = max(25, delta // 3)
        lo_c = max(0, c_guess - rad)
        hi_c = min(delta, c_guess + rad)
        if hi_c - lo_c > 220:
            # Logarithmic multi-level coarse-to-fine zoom (<= ~220 total evals even for N = 3,000,000!)
            cur_stride = max(1, (hi_c - lo_c) // 90)
            while cur_stride > 1:
                fine_lo = max(lo_c, best_c_cand - cur_stride)
                fine_hi = min(hi_c, best_c_cand + cur_stride)
                next_stride = max(1, (fine_hi - fine_lo) // 40)
                zoom_cands = sorted(
                    set(list(range(fine_lo, fine_hi + 1, next_stride)) + [best_c_cand, fine_hi])
                )
                _eval_candidates(zoom_cands)
                if next_stride >= cur_stride:
                    break
                cur_stride = next_stride

    if best_loss < float("inf") and best_d_vec is not None:
        t_ev_vec = np.minimum(step_times, max(t_lo, t_hi - eps))
        pos = best_d_vec > 0
        best_ev_t = np.repeat(t_ev_vec[pos], best_d_vec[pos]) if np.any(pos) else np.empty(0, dtype=np.float64)
        local_rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
        best_c_t = _place_censor_times_in_interval(
            best_c_cand, t_lo, t_hi, in_int_ticks, local_rng, in_int_scores=in_int_scores, eps=eps
        )
    else:
        # Guaranteed feasible fallback: events at step_times, censorings after last event before t_hi
        d_fb = max(0, delta - c_guess)
        if fixed_events is not None:
            d_fb = int(np.clip(fixed_events, 0, delta))
        elif fixed_censors is not None:
            d_fb = int(np.clip(delta - fixed_censors, 0, delta))
        d_vec = _hamilton_apportion(log_drops, d_fb)
        t_ev_vec = np.minimum(step_times, max(t_lo, t_hi - eps))
        pos = d_vec > 0
        best_ev_t = np.repeat(t_ev_vec[pos], d_vec[pos]) if np.any(pos) else np.empty(0, dtype=np.float64)
        c_rem = delta - len(best_ev_t)
        c_lo = float(best_ev_t.max()) if len(best_ev_t) > 0 else t_lo
        best_c_t = _place_censor_times_in_interval(c_rem, c_lo, t_hi, np.array([]), rng, eps=eps)
        best_s_end = float(step_survs[-1])

    return best_ev_t, best_c_t, best_s_end


def _solve_tail_interval(
    n_tail: int,
    s_cur: float,
    t_tail_start: float,
    t_max: float,
    tail_t: np.ndarray,
    tail_s: np.ndarray,
    tail_ticks: np.ndarray,
    tail_scores: Optional[np.ndarray],
    avg_censor_rate: float,
    has_prior_intervals: bool,
    remaining_total_events: Optional[int],
    rng: Optional[np.random.Generator],
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the final open tail interval [t_tail_start, t_max] with feasibility guards.

    - If `remaining_total_events` is known, finds tail censorings yielding exact event count.
    - If `tail_ticks` are present, searches around `len(tail_ticks)` so false-positive ticks
      never starve downstream survival drops.
    - If neither ticks nor `total_events` exist and prior intervals are available, falls back
      to Guyot's average censoring rate across prior intervals rather than assuming zero censoring.
    """
    if n_tail <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    t_end = max(t_max, t_tail_start)
    tail_span = max(t_end - t_tail_start, 0.0)
    n_steps = len(tail_t)

    if n_steps == 0:
        if len(tail_ticks) > 0:
            c_n = min(n_tail, len(tail_ticks))
            c_t = _place_censor_times_in_interval(
                c_n, t_tail_start, t_end + eps, tail_ticks, rng, in_int_scores=tail_scores, eps=eps
            )
            return np.array([], dtype=np.float64), c_t
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    sub_seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else None

    if remaining_total_events is not None:
        d_target = int(np.clip(remaining_total_events, 0, n_tail))
        if d_target == 0:
            c_n = min(n_tail, len(tail_ticks)) if len(tail_ticks) > 0 else 0
            c_t = _place_censor_times_in_interval(
                c_n, t_tail_start, t_end + eps, tail_ticks, rng, in_int_scores=tail_scores, eps=eps
            )
            return np.array([], dtype=np.float64), c_t

        max_c = max(0, n_tail - d_target)
        if len(tail_ticks) > 0:
            c_anchor = min(max_c, len(tail_ticks))
        elif has_prior_intervals:
            # avg_censor_rate is a per-subject-time censoring hazard (M5 fix): scale to n_tail!
            exp_tail_c = float(n_tail) * (1.0 - float(np.exp(-max(0.0, avg_censor_rate) * tail_span)))
            c_anchor = int(np.clip(round(exp_tail_c), 0, max_c))
        else:
            c_anchor = 0

        cand_cs = list(range(0, max_c + 1)) if max_c <= 60 else list(
            range(max(0, c_anchor - 25), min(max_c, c_anchor + 25) + 1)
        )
        best_loss = float("inf")
        best_d = np.zeros(n_steps, dtype=np.int64)
        best_c_cand = c_anchor
        use_fast_t = (rng is None) and (tail_scores is None)
        for c_cand in cand_cs:
            if use_fast_t:
                cum_c = _fast_cum_c_for_interval(c_cand, t_tail_start, t_end + eps, tail_t, tail_ticks, eps=eps)
                d_vec, sq_err, _, ok = _fit_events_exact_km(
                    n_start=n_tail,
                    s_prev_end=s_cur,
                    step_times=tail_t,
                    step_survs=tail_s,
                    c_times=None,
                    d_target=d_target,
                    cum_c_override=cum_c,
                    total_c_override=c_cand,
                )
            else:
                local_rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
                c_t = _place_censor_times_in_interval(
                    c_cand, t_tail_start, t_end + eps, tail_ticks, local_rng, in_int_scores=tail_scores, eps=eps
                )
                d_vec, sq_err, _, ok = _fit_events_exact_km(
                    n_start=n_tail,
                    s_prev_end=s_cur,
                    step_times=tail_t,
                    step_survs=tail_s,
                    c_times=c_t,
                    d_target=d_target,
                )
            if not ok:
                continue
            loss = (sq_err / n_steps) + 1e-9 * abs(c_cand - c_anchor) / float(max(n_tail, 1))
            if loss < best_loss:
                best_loss = loss
                best_d = d_vec
                best_c_cand = c_cand

        if best_loss < float("inf"):
            local_rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
            best_c = _place_censor_times_in_interval(
                best_c_cand, t_tail_start, t_end + eps, tail_ticks, local_rng, in_int_scores=tail_scores, eps=eps
            )
            pos = best_d > 0
            return (
                np.repeat(tail_t[pos], best_d[pos]) if np.any(pos) else np.empty(0, dtype=np.float64),
                best_c,
            )

    # General tail (no total_events): prefer detected tail ticks, else risk-set-scaled prior censoring hazard (M5)
    if len(tail_ticks) > 0:
        c_anchor = min(n_tail, len(tail_ticks))
        # Guard against false-positive tail ticks starving survival drops by checking c <= c_anchor
        rad = min(c_anchor, max(12, min(40, int(round(0.25 * c_anchor)))))
        cand_cs = list(range(max(0, c_anchor - rad), c_anchor + 1))
    elif has_prior_intervals and tail_span > 1e-9:
        exp_tail_c = float(n_tail) * (1.0 - float(np.exp(-max(0.0, avg_censor_rate) * tail_span)))
        c_anchor = int(np.clip(round(exp_tail_c), 0, n_tail))
        cand_cs = [c_anchor]
    else:
        c_anchor = 0
        cand_cs = [0]

    best_loss = float("inf")
    best_d = np.zeros(n_steps, dtype=np.int64)
    best_c = np.array([], dtype=np.float64)
    for c_cand in cand_cs:
        local_rng = np.random.default_rng(sub_seed) if sub_seed is not None else None
        c_t = _place_censor_times_in_interval(
            c_cand, t_tail_start, t_end + eps, tail_ticks, local_rng, in_int_scores=tail_scores, eps=eps
        )
        d_vec, sq_err, _, ok = _fit_events_exact_km(
            n_start=n_tail,
            s_prev_end=s_cur,
            step_times=tail_t,
            step_survs=tail_s,
            c_times=c_t,
            d_target=None,
        )
        if not ok:
            continue
        # Dimensionless tie-breaker toward detected ticks ONLY when KM fit is virtually tied
        loss = (sq_err / n_steps) + 1e-9 * abs(c_cand - c_anchor) / float(max(n_tail, 1))
        if loss < best_loss:
            best_loss = loss
            best_d = d_vec
            best_c = c_t

    if best_loss == float("inf"):
        # Clean zero-censoring tail fallback if ticks were completely infeasible
        best_d, _, _, _ = _fit_events_exact_km(
            n_start=n_tail,
            s_prev_end=s_cur,
            step_times=tail_t,
            step_survs=tail_s,
            c_times=np.array([], dtype=np.float64),
            d_target=None,
        )
        best_c = np.array([], dtype=np.float64)

    pos = best_d > 0
    return (
        np.repeat(tail_t[pos], best_d[pos]) if np.any(pos) else np.empty(0, dtype=np.float64),
        best_c,
    )


def _pava_nonincreasing(y: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators (PAVA) L2 projection onto non-increasing sequences.

    Unlike ``np.minimum.accumulate`` (which introduces a one-sided downward drift on noisy
    survival curves), PAVA pools adjacent upward jumps to their mean, keeping ensemble draws
    centered around the point estimate with zero systematic downward RMST bias.
    """
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        return arr.copy()
    # Standard O(n) stack PAVA for non-increasing: pool whenever block_mean[top-1] < block_mean[top]
    sums: list[float] = []
    counts: list[int] = []
    for val in arr:
        sums.append(float(val))
        counts.append(1)
        while len(sums) >= 2 and (sums[-2] / counts[-2]) < (sums[-1] / counts[-1]):
            s2 = sums.pop()
            c2 = counts.pop()
            sums[-1] += s2
            counts[-1] += c2
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s_val, cnt in zip(sums, counts):
        out[pos : pos + cnt] = s_val / cnt
        pos += cnt
    return np.clip(out, 0.0, 1.0)


def reconstruct_ipd_constrained(
    times: np.ndarray,
    survival: np.ndarray,
    risk_times: Optional[Sequence[float]] = None,
    n_risk: Optional[Sequence[Optional[int]]] = None,
    censor_times: Optional[np.ndarray] = None,
    censor_scores: Optional[np.ndarray] = None,
    total_events: Optional[int] = None,
    interval_events: Optional[Sequence[Optional[int]]] = None,
    aux_counts: Optional[Sequence[Optional[int]]] = None,
    aux_kind: Optional[Literal["cumevents", "cumcensor"]] = None,
    n_init_fallback: Optional[int] = None,
    arm_id: int = 0,
    arm_label: str = "Arm 1",
    curve_type: str = "survival",
    y_scale: str = "proportion",
    start_time: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> GuyotResult:
    """Hard-constraint censoring-aware IPD reconstruction (0.0 risk-table MAE when feasible).

    Strictly non-circular: uses only curve coordinates, risk-table counts (plus optional
    published auxiliary table counts / total events), and detected censoring ticks (never
    publication medians or HRs).
    """
    eff_start = float(start_time) if start_time is not None else 0.0
    t_s, s_vals = _prepare_curve(times, survival, curve_type=curve_type, y_scale=y_scale, start_time=eff_start)
    t_max = float(t_s[-1])
    rt_warnings: list[str] = []

    has_risk = (
        risk_times is not None
        and n_risk is not None
        and len(risk_times) >= 1
        and len(n_risk) == len(risk_times)
    )

    # Track original (non-redacted) risk-table columns and map optional per-interval constraints
    per_int_ev: list[Optional[int]] = []
    per_int_ce: list[Optional[int]] = []

    if has_risk:
        rt_raw = list(risk_times)
        nr_raw = list(n_risk)
        aux_raw = list(aux_counts) if (aux_counts is not None and len(aux_counts) == len(rt_raw)) else [None] * len(rt_raw)
        iv_raw = (
            list(interval_events)
            if (interval_events is not None and len(interval_events) == max(0, len(rt_raw) - 1))
            else [None] * max(0, len(rt_raw) - 1)
        )

        # Sort columns chronologically
        order_r = np.argsort(np.asarray(rt_raw, dtype=np.float64))
        rt_sorted = [float(rt_raw[idx]) for idx in order_r]
        nr_sorted = [nr_raw[idx] for idx in order_r]
        aux_sorted = [aux_raw[idx] for idx in order_r]
        # Keep interval_events only when input order was already monotonic
        iv_aligned = iv_raw if np.array_equal(order_r, np.arange(len(order_r))) else [None] * max(0, len(rt_raw) - 1)

        # Filter out privacy-redacted None cells AND trailing n_risk==0 strictly beyond t_max (matches guyot.py!)
        kept_indices = [
            idx
            for idx, val in enumerate(nr_sorted)
            if val is not None and (rt_sorted[idx] <= t_max + 1e-6 or int(val) > 0)
        ]
        if not kept_indices:
            has_risk = False
            n_init = int(n_init_fallback if n_init_fallback is not None else 100)
            rt_arr = np.array([eff_start], dtype=np.float64)
            nr_arr = np.array([n_init], dtype=np.int64)
            nr_mon = nr_arr.copy()
        else:
            if any(v is None for v in nr_sorted):
                rt_warnings.append("Skipped redacted (None) risk-table cells by merging adjacent intervals.")
            rt_arr = np.asarray([rt_sorted[idx] for idx in kept_indices], dtype=np.float64)
            nr_arr = np.asarray([int(nr_sorted[idx]) for idx in kept_indices], dtype=np.int64)  # type: ignore[arg-type]
            if np.any(np.diff(nr_arr) > 0):
                rt_warnings.append("Non-monotonic risk table counts detected; clamping to non-increasing.")
            nr_mon = np.minimum.accumulate(np.maximum(nr_arr, 0))
            n_init = int(nr_mon[0])

            for j in range(len(kept_indices) - 1):
                orig_a = kept_indices[j]
                orig_b = kept_indices[j + 1]
                # Exact interval events if contiguous or all spanned sub-intervals are known
                sub_ivs = iv_aligned[orig_a:orig_b]
                ev_constraint: Optional[int] = (
                    int(sum(int(v) for v in sub_ivs)) if (sub_ivs and all(v is not None for v in sub_ivs)) else None
                )
                ce_constraint: Optional[int] = None
                if aux_kind == "cumevents" and aux_sorted[orig_a] is not None and aux_sorted[orig_b] is not None:
                    ev_constraint = max(0, int(aux_sorted[orig_b]) - int(aux_sorted[orig_a]))  # type: ignore[arg-type]
                elif aux_kind == "cumcensor" and aux_sorted[orig_a] is not None and aux_sorted[orig_b] is not None:
                    ce_constraint = max(0, int(aux_sorted[orig_b]) - int(aux_sorted[orig_a]))  # type: ignore[arg-type]
                per_int_ev.append(ev_constraint)
                per_int_ce.append(ce_constraint)
    else:
        n_init = int(n_init_fallback if n_init_fallback is not None else 100)
        rt_arr = np.array([eff_start], dtype=np.float64)
        nr_arr = np.array([n_init], dtype=np.int64)
        nr_mon = nr_arr.copy()

    if n_init > MAX_RECONSTRUCT_N:
        raise ValueError(f"Implausible starting N={n_init:,} exceeds safety limit ({MAX_RECONSTRUCT_N:,}).")

    if censor_times is not None and len(censor_times) > 0:
        c_raw = np.asarray(censor_times, dtype=np.float64)
        c_order = np.argsort(c_raw, kind="mergesort")
        cens_ticks = c_raw[c_order]
        if censor_scores is not None and len(censor_scores) == len(c_raw):
            cens_scores_sorted: Optional[np.ndarray] = np.asarray(censor_scores, dtype=np.float64)[c_order]
        else:
            cens_scores_sorted = None
    else:
        cens_ticks = np.array([], dtype=np.float64)
        cens_scores_sorted = None

    time_chunks: list[np.ndarray] = []
    status_chunks: list[np.ndarray] = []
    n_obs_so_far = 0
    events_so_far = 0
    s_cur = 1.0
    eps = max(1e-6, 1e-6 * max(t_max, 1.0))
    cens_before_tail = 0

    n_int = len(rt_arr)
    for i in range(n_int - 1):
        t_lo = float(rt_arr[i])
        t_hi = float(rt_arr[i + 1])
        if i == 0:
            mask = (t_s > t_lo + 1e-9) & (t_s < t_hi - 1e-9)
        else:
            mask = (t_s >= t_lo - 1e-9) & (t_s < t_hi - 1e-9)

        step_t = t_s[mask]
        step_s = s_vals[mask]

        # Sanity check: flag OCR risk-table count far above no-censor expectation
        if len(step_s) > 0 and s_cur > 1e-6:
            exp_nocens = float(nr_mon[i]) * (float(step_s[-1]) / s_cur)
            if float(nr_mon[i + 1]) > exp_nocens + max(3.0, 0.05 * max(float(nr_mon[i]), 1.0)):
                rt_warnings.append(
                    f"Interval {i} ([{t_lo:.2g}, {t_hi:.2g}]): n_risk[{i+1}]={int(nr_mon[i+1])} "
                    f"exceeds no-censor expectation {exp_nocens:.1f} (possible OCR or curve error)."
                )

        tick_mask = (cens_ticks >= t_lo - 1e-9) & (cens_ticks < t_hi - 1e-9)
        in_ticks = cens_ticks[tick_mask]
        in_scores = cens_scores_sorted[tick_mask] if cens_scores_sorted is not None else None

        ev_t, c_t, s_cur = _solve_interval_exact(
            n_start=int(nr_mon[i]),
            n_next=int(nr_mon[i + 1]),
            s_prev_end=s_cur,
            t_lo=t_lo,
            t_hi=t_hi,
            step_times=step_t,
            step_survs=step_s,
            in_int_ticks=in_ticks,
            rng=rng,
            in_int_scores=in_scores,
            fixed_events=per_int_ev[i] if i < len(per_int_ev) else None,
            fixed_censors=per_int_ce[i] if i < len(per_int_ce) else None,
            eps=eps,
        )
        if len(ev_t) > 0:
            time_chunks.append(ev_t)
            status_chunks.append(np.ones(len(ev_t), dtype=np.int32))
            n_obs_so_far += len(ev_t)
            events_so_far += len(ev_t)
        if len(c_t) > 0:
            time_chunks.append(c_t)
            status_chunks.append(np.zeros(len(c_t), dtype=np.int32))
            n_obs_so_far += len(c_t)
        cens_before_tail += len(c_t)

    # Final open tail interval [rt_arr[-1], t_max]
    t_tail_start = float(rt_arr[-1])
    n_tail = int(nr_mon[-1])
    if n_tail > 0:
        tail_mask = t_s >= t_tail_start - 1e-9
        if len(rt_arr) == 1:
            tail_mask = t_s > t_tail_start + 1e-9
        tail_t = t_s[tail_mask]
        tail_s = s_vals[tail_mask]
        t_tick_mask = cens_ticks >= t_tail_start - 1e-9
        tail_ticks = cens_ticks[t_tick_mask]
        tail_scores = cens_scores_sorted[t_tick_mask] if cens_scores_sorted is not None else None

        # M5 fix: compute per-subject-time censoring hazard (cens_before_tail / prior_person_time)
        # so tail censoring scales proportionally with the shrinking risk set n_tail / n_bar!
        if n_int > 1:
            prior_person_time = float(
                sum(
                    0.5 * (float(nr_mon[k_i]) + float(nr_mon[k_i + 1])) * max(float(rt_arr[k_i + 1] - rt_arr[k_i]), 0.0)
                    for k_i in range(n_int - 1)
                )
            )
            avg_rate = float(cens_before_tail) / max(prior_person_time, 1e-6)
        else:
            avg_rate = 0.0
        rem_tot_ev = max(0, int(total_events) - events_so_far) if total_events is not None else None

        ev_tail, c_tail = _solve_tail_interval(
            n_tail=n_tail,
            s_cur=s_cur,
            t_tail_start=t_tail_start,
            t_max=t_max,
            tail_t=tail_t,
            tail_s=tail_s,
            tail_ticks=tail_ticks,
            tail_scores=tail_scores,
            avg_censor_rate=avg_rate,
            has_prior_intervals=(n_int > 1),
            remaining_total_events=rem_tot_ev,
            rng=rng,
            eps=eps,
        )
        if len(ev_tail) > 0:
            time_chunks.append(ev_tail)
            status_chunks.append(np.ones(len(ev_tail), dtype=np.int32))
            n_obs_so_far += len(ev_tail)
        if len(c_tail) > 0:
            time_chunks.append(c_tail)
            status_chunks.append(np.zeros(len(c_tail), dtype=np.int32))
            n_obs_so_far += len(c_tail)

        # Remaining survivors administratively censored at max(t_max, t_tail_start)
        t_admin = max(t_max, t_tail_start)
        n_rem = max(0, n_init - n_obs_so_far)
        if n_rem > 0:
            time_chunks.append(np.full(n_rem, t_admin, dtype=np.float64))
            status_chunks.append(np.zeros(n_rem, dtype=np.int32))

    times_arr = np.concatenate(time_chunks) if time_chunks else np.empty(0, dtype=np.float64)
    status_arr = np.concatenate(status_chunks) if status_chunks else np.empty(0, dtype=np.int32)
    ipd_df = pd.DataFrame(
        {
            "arm_id": arm_id,
            "arm_label": arm_label,
            "time": times_arr,
            "status": status_arr,
        }
    )

    refit = fit_kaplan_meier(ipd_df["time"].to_numpy(), ipd_df["status"].to_numpy(), start_time=eff_start)
    refit_idx = np.clip(np.searchsorted(refit["times"], t_s, side="right") - 1, 0, len(refit["times"]) - 1)
    s_refit = refit["survival"][refit_idx]
    diffs = np.abs(s_vals - s_refit)

    rt_mae: Optional[float] = None
    if has_risk:
        obs_t = ipd_df["time"].to_numpy()
        pred_nr = np.array([int(np.sum(obs_t >= rt - 1e-9)) for rt in rt_arr], dtype=np.float64)
        rt_mae = float(np.mean(np.abs(pred_nr - nr_arr)))

    return GuyotResult(
        arm_id=arm_id,
        arm_label=arm_label,
        ipd=ipd_df,
        km_mae=float(np.mean(diffs)),
        km_max_err=float(np.max(diffs)),
        risk_table_mae=rt_mae,
        n_reconstructed=len(ipd_df),
        n_events=int(ipd_df["status"].sum()),
        n_censored=int((ipd_df["status"] == 0).sum()),
        risk_table_warnings=rt_warnings,
    )


def reconstruct_ipd_ensemble(
    times: np.ndarray,
    survival: np.ndarray,
    risk_times: Optional[Sequence[float]] = None,
    n_risk: Optional[Sequence[Optional[int]]] = None,
    censor_times: Optional[np.ndarray] = None,
    censor_scores: Optional[np.ndarray] = None,
    total_events: Optional[int] = None,
    interval_events: Optional[Sequence[Optional[int]]] = None,
    aux_counts: Optional[Sequence[Optional[int]]] = None,
    aux_kind: Optional[Literal["cumevents", "cumcensor"]] = None,
    n_init_fallback: Optional[int] = None,
    arm_id: int = 0,
    arm_label: str = "Arm 1",
    curve_type: str = "survival",
    y_scale: str = "proportion",
    start_time: Optional[float] = None,
    n_samples: int = 25,
    surv_jitter_sd: float = 0.002,
    landmark_times: Optional[list[float]] = None,
    rmst_tau: Optional[float] = None,
    seed: int = 42,
) -> EnsembleIPDResult:
    """Generate a point estimate plus `n_samples` admissible constrained IPD realizations.

    Uses PAVA isotonic projection (L2-optimal, unbiased) rather than ``minimum.accumulate``
    so vertical digitization jitter remains centered on the point estimate without downward
    survival or RMST drift.
    """
    eff_start = float(start_time) if start_time is not None else 0.0
    point = reconstruct_ipd_constrained(
        times=times,
        survival=survival,
        risk_times=risk_times,
        n_risk=n_risk,
        censor_times=censor_times,
        censor_scores=censor_scores,
        total_events=total_events,
        interval_events=interval_events,
        aux_counts=aux_counts,
        aux_kind=aux_kind,
        n_init_fallback=n_init_fallback,
        arm_id=arm_id,
        arm_label=arm_label,
        curve_type=curve_type,
        y_scale=y_scale,
        start_time=eff_start,
        rng=None,
    )

    t_norm, s_norm = _prepare_curve(times, survival, curve_type=curve_type, y_scale=y_scale, start_time=eff_start)
    rng = np.random.default_rng(seed)
    members: list[GuyotResult] = []
    medians_all: list[float] = []
    rmsts: list[float] = []
    lm_collect: dict[float, list[float]] = {float(lt): [] for lt in (landmark_times or [])}

    for _ in range(max(1, n_samples)):
        if surv_jitter_sd > 0.0 and len(s_norm) > 1:
            s_pert = s_norm.copy()
            # Combine mild global y-calibration jitter + local step jitter, then PAVA isotonic project (unbiased!)
            global_shift = float(rng.normal(0.0, surv_jitter_sd * 0.5))
            local_noise = rng.normal(0.0, surv_jitter_sd * 0.866, size=len(s_norm) - 1)
            s_pert[1:] = np.clip(s_pert[1:] + global_shift + local_noise, 0.0, 1.0)
            s_pert[1:] = _pava_nonincreasing(s_pert[1:])
            s_pert[0] = s_norm[0]
            s_pert[1:] = np.minimum(s_pert[1:], s_pert[0])
        else:
            s_pert = s_norm

        res = reconstruct_ipd_constrained(
            times=t_norm,
            survival=s_pert,
            risk_times=risk_times,
            n_risk=n_risk,
            censor_times=censor_times,
            censor_scores=censor_scores,
            total_events=total_events,
            interval_events=interval_events,
            aux_counts=aux_counts,
            aux_kind=aux_kind,
            n_init_fallback=n_init_fallback,
            arm_id=arm_id,
            arm_label=arm_label,
            curve_type="survival",
            y_scale="proportion",
            start_time=eff_start,
            rng=rng,
        )
        members.append(res)
        st = compute_arm_summary(res.ipd, landmark_times=landmark_times, rmst_tau=rmst_tau, start_time=eff_start)
        # Keep Not Reached (None) draws as +inf so percentiles never condition only on finite draws!
        medians_all.append(float(st.median) if st.median is not None else float("inf"))
        rmsts.append(st.rmst)
        for lt, (sv, _, _) in st.landmarks.items():
            lm_collect[lt].append(sv)

    def _pcts(vals: list[float]) -> tuple[float, float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return (
            float(np.percentile(arr, 5)),
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 95)),
        )

    def _median_pcts(vals: list[float]) -> tuple[Optional[float], Optional[float], Optional[float]]:
        if not vals:
            return (None, None, None)
        arr = np.sort(np.asarray(vals, dtype=np.float64))
        n = len(arr)
        out: list[Optional[float]] = []
        for q in (5.0, 50.0, 95.0):
            pos = (q / 100.0) * (n - 1)
            lo = int(np.floor(pos))
            hi = int(np.ceil(pos))
            if not np.isfinite(arr[lo]) or not np.isfinite(arr[hi]):
                out.append(None)
            else:
                frac = pos - lo
                out.append(float(arr[lo] + frac * (arr[hi] - arr[lo])))
        return (out[0], out[1], out[2])

    med_p05, med_p50, med_p95 = _median_pcts(medians_all)
    rmst_p05, rmst_p50, rmst_p95 = _pcts(rmsts)
    lm_intervals = {lt: _pcts(vs) for lt, vs in lm_collect.items() if vs}
    exact_match = (point.risk_table_mae is None) or (point.risk_table_mae <= 1e-9)

    return EnsembleIPDResult(
        point_estimate=point,
        members=members,
        exact_risk_table_match=exact_match,
        median_p05=med_p05,
        median_p50=med_p50,
        median_p95=med_p95,
        rmst_p05=rmst_p05,
        rmst_p50=rmst_p50,
        rmst_p95=rmst_p95,
        landmark_intervals=lm_intervals,
    )


def compute_ensemble_pairwise_hr(
    ref_ensemble: EnsembleIPDResult,
    comp_ensemble: EnsembleIPDResult,
) -> PairwiseEnsembleHR:
    """Compute empirical 5th-95th percentile Cox HR across paired ensemble draws."""
    n = min(len(ref_ensemble.members), len(comp_ensemble.members))
    log_hrs: list[float] = []
    for i in range(n):
        df_r = ref_ensemble.members[i].ipd
        df_c = comp_ensemble.members[i].ipd
        hr, _, _, _ = cox_ph_two_arms(
            df_r["time"].to_numpy(),
            df_r["status"].to_numpy(),
            df_c["time"].to_numpy(),
            df_c["status"].to_numpy(),
        )
        if np.isfinite(hr) and hr > 0:
            log_hrs.append(float(np.log(hr)))

    if not log_hrs:
        return PairwiseEnsembleHR(
            ref_arm_label=ref_ensemble.point_estimate.arm_label,
            comp_arm_label=comp_ensemble.point_estimate.arm_label,
            hr_p05=float("nan"),
            hr_p50=float("nan"),
            hr_p95=float("nan"),
            log_hr_std=float("nan"),
            ref_arm_id=int(ref_ensemble.point_estimate.arm_id),
            comp_arm_id=int(comp_ensemble.point_estimate.arm_id),
        )

    arr = np.asarray(log_hrs, dtype=np.float64)
    return PairwiseEnsembleHR(
        ref_arm_label=ref_ensemble.point_estimate.arm_label,
        comp_arm_label=comp_ensemble.point_estimate.arm_label,
        hr_p05=float(np.exp(np.percentile(arr, 5))),
        hr_p50=float(np.exp(np.percentile(arr, 50))),
        hr_p95=float(np.exp(np.percentile(arr, 95))),
        log_hr_std=float(np.std(arr)),
        ref_arm_id=int(ref_ensemble.point_estimate.arm_id),
        comp_arm_id=int(comp_ensemble.point_estimate.arm_id),
    )
