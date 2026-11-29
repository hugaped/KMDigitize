"""Regression tests for Stage 4 IPD reconstruction upgrades (Guyot, constrained_ipd, stats)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from kmdigitize.data_gen.py_generator.simulate_survival import fit_kaplan_meier
from kmdigitize.reconstruction.constrained_ipd import (
    reconstruct_ipd_constrained,
    reconstruct_ipd_ensemble,
)
from kmdigitize.reconstruction.guyot import reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import compute_arm_summary, cox_ph_two_arms


def test_exact_km_event_allocation_eliminates_log_drop_bias() -> None:
    """Two equal 20% drops separated by 10 censorings (n=100 -> 50) must give d=(20, 14), not (17, 17)."""
    # Exact ground truth:
    # t=2: 20 events out of 100 -> S=0.80, n=80
    # t=3..4: 10 censorings -> n=70
    # t=6: 14 events out of 70 -> S=0.64, n=56
    # t=7..9: 6 censorings -> n=50 at t=10
    # t=12: 50 survivors censored at t_max=12
    step_t = np.array([0.0, 2.0, 6.0, 12.0])
    step_s = np.array([1.0, 0.80, 0.64, 0.64])
    cens_t = np.concatenate([np.linspace(3.0, 4.5, 10), np.linspace(7.0, 9.0, 6)])

    res = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0],
        n_risk=[100, 50],
        censor_times=cens_t,
    )
    assert res.risk_table_mae == 0.0
    assert res.km_mae < 1e-9
    ev_df = res.ipd[res.ipd["status"] == 1]
    d_at_2 = int(np.sum(np.isclose(ev_df["time"], 2.0)))
    d_at_6 = int(np.sum(np.isclose(ev_df["time"], 6.0)))
    assert d_at_2 == 20
    assert d_at_6 == 14


def test_sparse_censoring_ticks_do_not_pile_and_scores_rank_excess_ticks() -> None:
    """Verify sparse ticks anchor 1 subject each (no piling) and excess ticks prune by score."""
    # Case A: 20 censorings in [0, 10), only 2 detected ticks at t=2.0 and t=8.0
    res_sparse = reconstruct_ipd_constrained(
        times=np.array([0.0, 5.0, 10.0]),
        survival=np.array([1.0, 0.90, 0.90]),
        risk_times=[0.0, 10.0],
        n_risk=[100, 70],
        censor_times=np.array([2.0, 8.0]),
    )
    assert res_sparse.risk_table_mae == 0.0
    cens_in_int = res_sparse.ipd[(res_sparse.ipd["status"] == 0) & (res_sparse.ipd["time"] < 10.0)]["time"].to_numpy()
    assert len(cens_in_int) >= 18
    # Neither tick should have > 2 subjects piled onto it
    assert int(np.sum(np.isclose(cens_in_int, 2.0, atol=0.05))) <= 2
    assert int(np.sum(np.isclose(cens_in_int, 8.0, atol=0.05))) <= 2

    # Case B: Excess ticks (10 ticks) when only 3 censorings occurred -> top-3 scores kept
    ticks = np.linspace(1.0, 9.0, 10)
    scores = np.array([0.1, 0.95, 0.2, 0.1, 0.92, 0.15, 0.1, 0.98, 0.1, 0.1])
    res_excess = reconstruct_ipd_constrained(
        times=np.array([0.0, 5.0, 10.0]),
        survival=np.array([1.0, 1.0, 1.0]),
        risk_times=[0.0, 10.0],
        n_risk=[50, 47],
        censor_times=ticks,
        censor_scores=scores,
    )
    assert res_excess.risk_table_mae == 0.0
    kept = np.sort(res_excess.ipd[(res_excess.ipd["status"] == 0) & (res_excess.ipd["time"] < 10.0)]["time"].to_numpy())
    expected = np.sort(ticks[[1, 4, 7]])
    assert np.allclose(kept, expected, atol=1e-4)


def test_tail_fallback_false_positive_guard_and_total_events() -> None:
    """Verify tail average-rate fallback, false-positive tick guard, and total_events constraint."""
    # Prior intervals [0, 10) and [10, 20) have heavy censoring (20/interval); tail [20, 30] has drop
    step_t = np.array([0.0, 5.0, 15.0, 25.0, 30.0])
    step_s = np.array([1.0, 0.90, 0.81, 0.60, 0.60])

    # 1. No tail ticks -> should infer non-zero tail censorings via Guyot average rate
    res_notick = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0, 20.0],
        n_risk=[100, 70, 43],
    )
    tail_cens = res_notick.ipd[
        (res_notick.ipd["status"] == 0) & (res_notick.ipd["time"] >= 20.0) & (res_notick.ipd["time"] < 29.99)
    ]
    assert len(tail_cens) > 0
    assert res_notick.km_mae < 0.02

    # 2. Excessive false-positive ticks before the tail drop at t=25 -> must not starve tail drop!
    fp_ticks = np.linspace(20.1, 24.9, 43)
    res_fp = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0, 20.0],
        n_risk=[100, 70, 43],
        censor_times=fp_ticks,
    )
    assert res_fp.km_mae < 0.03
    assert int(np.sum((res_fp.ipd["status"] == 1) & (res_fp.ipd["time"] >= 20.0))) > 0

    # 3. Exact total_events constraint
    res_tot = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0, 20.0],
        n_risk=[100, 70, 43],
        total_events=25,
    )
    assert res_tot.n_events == 25
    assert res_tot.risk_table_mae == 0.0


def test_interval_events_aux_counts_redacted_cells_and_ocr_warnings() -> None:
    """Verify exact aux_counts / interval_events constraints, redacted None cells, and OCR warnings."""
    step_t = np.array([0.0, 4.0, 8.0, 14.0, 22.0, 30.0])
    step_s = np.array([1.0, 0.90, 0.80, 0.65, 0.50, 0.45])

    # Exact interval_events + redacted None cell at t=20
    res_iv = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0, 20.0, 30.0],
        n_risk=[100, 75, None, 25],
        interval_events=[18, 12, 10],
    )
    assert res_iv.risk_table_mae == 0.0
    assert any("redacted" in w.lower() for w in res_iv.risk_table_warnings)
    ev_int0 = int(np.sum((res_iv.ipd["status"] == 1) & (res_iv.ipd["time"] < 10.0)))
    assert ev_int0 == 18

    # Exact aux_counts (cumulative events)
    res_aux = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0, 20.0],
        n_risk=[100, 75, 45],
        aux_counts=[0, 18, 30],
        aux_kind="cumevents",
    )
    assert res_aux.risk_table_mae == 0.0
    ev_0_10 = int(np.sum((res_aux.ipd["status"] == 1) & (res_aux.ipd["time"] < 10.0)))
    ev_10_20 = int(np.sum((res_aux.ipd["status"] == 1) & (res_aux.ipd["time"] >= 10.0) & (res_aux.ipd["time"] < 20.0)))
    assert ev_0_10 == 18
    assert ev_10_20 == 12

    # Impossible OCR count (n_risk jumps UP or exceeds no-censor bound) -> triggers warning
    res_bad = reconstruct_ipd_constrained(
        times=step_t,
        survival=step_s,
        risk_times=[0.0, 10.0, 20.0],
        n_risk=[100, 95, 98],
    )
    assert len(res_bad.risk_table_warnings) >= 2


def test_guyot_inserts_missing_risk_anchors_for_exact_alignment() -> None:
    """Verify guyot.py aligns n_risk at trisk even when digitized curve lacks vertices at exact trisk."""
    rng = np.random.default_rng(777)
    ev_t = rng.exponential(20.0, size=150)
    cens_t = rng.uniform(5.0, 35.0, size=150)
    obs_t = np.minimum(ev_t, cens_t)
    status = (ev_t <= cens_t).astype(np.int32)
    km = fit_kaplan_meier(obs_t, status)

    # Deliberately choose risk times that do NOT coincide with any event time in km["times"]
    rt = [0.0, 7.5, 15.0, 22.5]
    nr = [int(np.sum(obs_t >= r)) for r in rt]

    res = reconstruct_ipd_guyot(
        times=km["times"],
        survival=km["survival"],
        risk_times=rt,
        n_risk=nr,
    )
    assert res.risk_table_mae is not None and res.risk_table_mae <= 0.5
    assert res.km_mae < 0.015


def test_efron_ties_and_plateau_median_convention() -> None:
    """Verify Efron ties differ properly from Breslow on heavy ties and exact-0.5 plateau uses midpoint."""
    # Heavy ties at t=5 and t=10
    t_ref = np.array([5.0] * 10 + [10.0] * 10 + [15.0] * 10)
    e_ref = np.array([1] * 10 + [1] * 10 + [0] * 10, dtype=np.int32)
    t_comp = np.array([5.0] * 4 + [10.0] * 6 + [15.0] * 20)
    e_comp = np.array([1] * 4 + [1] * 6 + [0] * 20, dtype=np.int32)

    hr_efron, lo_e, hi_e, p_e = cox_ph_two_arms(t_ref, e_ref, t_comp, e_comp, ties="efron")
    hr_breslow, _, _, _ = cox_ph_two_arms(t_ref, e_ref, t_comp, e_comp, ties="breslow")
    assert np.isfinite(hr_efron) and 0.1 < hr_efron < 1.0
    assert lo_e < hr_efron < hi_e
    assert 0.0 <= p_e <= 1.0
    # Under heavy ties with protective effect (HR < 1), Breslow attenuates toward 1 relative to Efron
    assert hr_efron < hr_breslow

    # Exact 0.5 plateau from t=4 to t=10 -> R survfit midpoint median = 7.0
    ipd_plat = pd.DataFrame({
        "arm_id": [0] * 4,
        "arm_label": ["A"] * 4,
        "time": [2.0, 4.0, 10.0, 12.0],
        "status": [1, 1, 1, 0],
    })
    st = compute_arm_summary(ipd_plat)
    assert st.median is not None and np.isclose(st.median, 7.0)


def test_ensemble_surv_jitter_preserves_exact_risk_table() -> None:
    """Verify ensemble vertical jitter explores admissible splits while keeping 0.0 risk-table MAE."""
    rng = np.random.default_rng(55)
    ev_t = rng.weibull(1.2, size=100) * 25.0
    cens_t = rng.uniform(10.0, 40.0, size=100)
    obs_t = np.minimum(ev_t, cens_t)
    status = (ev_t <= cens_t).astype(np.int32)
    km = fit_kaplan_meier(obs_t, status)
    rt = [0.0, 10.0, 20.0, 30.0]
    nr = [int(np.sum(obs_t >= r)) for r in rt]

    ens = reconstruct_ipd_ensemble(
        times=km["times"],
        survival=km["survival"],
        risk_times=rt,
        n_risk=nr,
        n_samples=10,
        surv_jitter_sd=0.004,
        seed=99,
    )
    assert ens.exact_risk_table_match is True
    assert all(m.risk_table_mae == 0.0 for m in ens.members)
    assert ens.rmst_p05 <= ens.rmst_p50 <= ens.rmst_p95
