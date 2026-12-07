"""Survival data simulation & exact Kaplan-Meier fitting for v1.5 synthetic datasets.

Covers oncology, NICE HTA dossiers, orthopaedics (high-survival 80-100% plateaus),
osteoporosis/vaccine low-incidence cumulative incidence (0-5%, 0-30%), rheumatology
(age-on-x-axis concave curves), landmark non-zero start times, flat 100% arms,
large-N registry cohorts (for comma-formatted risk tables), and crossing/overlapping hazards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


CLINICAL_LABEL_POOLS: list[list[str]] = [
    ["Placebo", "Treatment A", "Treatment B", "Combination", "High Dose", "Low Dose"],
    ["Control", "Intervention", "Active Comparator", "Arm D", "Arm E", "Arm F"],
    ["Nivolumab + chemotherapy", "Chemotherapy alone", "Chemo + IO", "Targeted", "Maintenance", "BSC"],
    ["Standard of Care", "Investigational", "Dual Therapy", "Cohort 4", "Cohort 5", "Cohort 6"],
    ["Stage I", "Stage II", "Stage III", "Stage IV", "Stage V", "Stage VI"],
    ["Low Risk", "Intermediate Risk", "High Risk", "Very High Risk", "Q5", "Q6"],
    ["TKA", "UKA", "PFA", "Hinged", "Constrained", "Revision"],
    ["Unconstrained", "Condylar constrained", "Hinged", "Hybrid", "Cemented", "Uncemented"],
    ["Revision from primary anatomic shoulder arthroplasty to RTSA", "Revision from primary RTSA to RTSA", "Primary TSA", "Hemiarthroplasty", "Arm 5", "Arm 6"],
    ["RA", "PsA", "axSpA", "Whole Population", "OA", "Control"],
    ["Placebo", "AZD1222", "ZF2001", "Active Vaccine", "Arm 5", "Arm 6"],
    ["Nivolumab + chemo (pCR)", "Chemo (pCR)", "Nivolumab + chemo (no pCR)", "Chemo (no pCR)", "Arm 5", "Arm 6"],
    ["Biomarker Positive", "Biomarker Negative", "Indeterminate", "Group 4", "Group 5", "Group 6"],
    [
        "Atezolizumab + bevacizumab + carboplatin + paclitaxel",
        "Bevacizumab + carboplatin + paclitaxel",
        "Atezolizumab + carboplatin + paclitaxel",
        "Standard chemotherapy alone",
        "Arm 5",
        "Arm 6",
    ],
    [
        "Pembrolizumab + pemetrexed-platinum (N=410)",
        "Placebo + pemetrexed-platinum (N=206)",
        "Monotherapy maintenance",
        "Historical control",
        "Arm 5",
        "Arm 6",
    ],
    [
        "GLP-1 receptor agonist (n=215,814)",
        "SGLT2 inhibitor comparator (n=215,814)",
        "DPP-4 inhibitor reference",
        "Sulfonylurea cohort",
        "Arm 5",
        "Arm 6",
    ],
    [
        "Alendronate 5-10 mg daily",
        "Placebo control group",
        "Raloxifene 60 mg daily",
        "Raloxifene 120 mg daily",
        "Arm 5",
        "Arm 6",
    ],
]


@dataclass
class KMArmData:
    """Exact Kaplan-Meier curve & censoring data for one treatment arm."""

    arm_id: int
    label: str
    n_init: int
    times: np.ndarray          # Starts at start_time (usually 0.0)
    survival: np.ndarray       # Starts at 1.0
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    n_risk: np.ndarray
    n_event: np.ndarray
    n_censor: np.ndarray
    median_true: Optional[float]


@dataclass
class SimulatedStudy:
    """Complete simulated multi-arm survival study with exact IPD and risk table."""

    n_arms: int
    time_unit: str
    start_time: float
    max_time: float
    is_age_axis: bool
    arms: list[KMArmData]
    ipd: pd.DataFrame
    risk_times: list[float]
    risk_counts: dict[int, list[int]]
    cum_events_at_risk: dict[int, list[int]]
    cum_censor_at_risk: dict[int, list[int]]
    x_axis_ticks: list[float] = field(default_factory=list)
    difficulty_tags: list[str] = field(default_factory=list)


def fit_kaplan_meier(
    times: np.ndarray,
    status: np.ndarray,
    start_time: float = 0.0,
) -> dict[str, np.ndarray | Optional[float]]:
    """Compute exact Kaplan-Meier survival curve and Greenwood log-log 95% CIs in O(N log N)."""
    times = np.asarray(times, dtype=np.float64)
    status = np.asarray(status, dtype=np.int32)
    n_total = len(times)
    if n_total == 0:
        return {
            "times": np.asarray([float(start_time)], dtype=np.float64),
            "survival": np.asarray([1.0], dtype=np.float64),
            "ci_lower": np.asarray([1.0], dtype=np.float64),
            "ci_upper": np.asarray([1.0], dtype=np.float64),
            "n_risk": np.asarray([0], dtype=np.int32),
            "n_event": np.asarray([0], dtype=np.int32),
            "n_censor": np.asarray([0], dtype=np.int32),
            "median_true": None,
        }

    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    s_sorted = status[order]
    uniq_times, first_idx, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    ev_per_t = np.add.reduceat((s_sorted == 1).astype(np.int64), first_idx)
    cens_per_t = counts - ev_per_t

    out_times = [float(start_time)]
    out_surv = [1.0]
    out_lo = [1.0]
    out_hi = [1.0]
    out_nrisk = [n_total]
    out_nevent = [0]
    out_ncensor = [0]

    n_at_risk = n_total
    surv = 1.0
    greenwood_sum = 0.0
    z = 1.959963984540054

    for t, d_i_raw, c_i_raw in zip(uniq_times.tolist(), ev_per_t.tolist(), cens_per_t.tolist()):
        d_i = int(d_i_raw)
        c_i = int(c_i_raw)

        if n_at_risk > 0 and d_i > 0:
            surv *= 1.0 - d_i / n_at_risk
            if n_at_risk > d_i:
                greenwood_sum += d_i / (n_at_risk * (n_at_risk - d_i))

        if 0.0 < surv < 1.0 and greenwood_sum > 0.0:
            se_log_neglog = np.sqrt(greenwood_sum) / abs(np.log(surv))
            lo = float(np.clip(surv ** np.exp(z * se_log_neglog), 0.0, 1.0))
            hi = float(np.clip(surv ** np.exp(-z * se_log_neglog), 0.0, 1.0))
        elif surv >= 1.0:
            lo, hi = 1.0, 1.0
        else:
            # Match R survival::survfit: confidence limits at S == 0 are undefined (NaN), not 0.0,
            # so Brookmeyer-Crowley upper median CIs are never falsely closed by a terminal drop to 0!
            lo, hi = float("nan"), float("nan")

        if abs(t - start_time) < 1e-12:
            out_surv[0] = surv
            out_lo[0] = lo
            out_hi[0] = hi
            out_nevent[0] = d_i
            out_ncensor[0] = c_i
        else:
            out_times.append(float(t))
            out_surv.append(float(surv))
            out_lo.append(lo)
            out_hi.append(hi)
            out_nrisk.append(int(n_at_risk))
            out_nevent.append(d_i)
            out_ncensor.append(c_i)

        n_at_risk -= (d_i + c_i)

    arr_t = np.asarray(out_times, dtype=np.float64)
    arr_s = np.asarray(out_surv, dtype=np.float64)
    below_half = np.where(arr_s <= 0.5)[0]
    median_val = float(arr_t[below_half[0]]) if len(below_half) > 0 else None

    return {
        "times": arr_t,
        "survival": arr_s,
        "ci_lower": np.asarray(out_lo, dtype=np.float64),
        "ci_upper": np.asarray(out_hi, dtype=np.float64),
        "n_risk": np.asarray(out_nrisk, dtype=np.int32),
        "n_event": np.asarray(out_nevent, dtype=np.int32),
        "n_censor": np.asarray(out_ncensor, dtype=np.int32),
        "median_true": median_val,
    }


def _sample_event_times(
    rng: np.random.Generator,
    n: int,
    span: float,
    dist_id: int,
    hazard_mult: float = 1.0,
    low_event_rate: bool = False,
) -> np.ndarray:
    """Draw n positive event times from one of 9 parametric/flexible distributions."""
    p1 = float(rng.normal(0.0, 0.35))
    p2 = float(rng.normal(0.0, 0.35))

    if dist_id == 0:  # Exponential
        raw = rng.exponential(scale=1.0 / (np.exp(p1) * hazard_mult), size=n)
    elif dist_id == 1:  # Weibull
        shape = float(np.clip(np.exp(p1), 0.45, 3.0))
        raw = rng.weibull(shape, size=n) * (np.exp(p2) / hazard_mult)
    elif dist_id == 2:  # Log-normal
        raw = rng.lognormal(mean=p1, sigma=float(np.clip(np.exp(p2) * 0.55, 0.2, 1.3)), size=n) / hazard_mult
    elif dist_id == 3:  # Log-logistic
        u = rng.uniform(1e-4, 1.0 - 1e-4, size=n)
        beta = float(np.clip(np.exp(p1) * 1.4, 0.7, 4.0))
        alpha = float(np.exp(p2) / hazard_mult)
        raw = alpha * ((u / (1.0 - u)) ** (1.0 / beta))
    elif dist_id == 4:  # Gompertz
        u = rng.uniform(1e-5, 1.0 - 1e-5, size=n)
        shape = float(rng.uniform(-0.15, 0.35))
        rate = float(np.exp(p2) * 0.4 * hazard_mult)
        if abs(shape) < 1e-3:
            raw = -np.log(1.0 - u) / rate
        else:
            inner = 1.0 - (shape / rate) * np.log(1.0 - u)
            raw = np.where(inner > 1e-9, np.log(np.maximum(inner, 1e-9)) / shape, span * 2.0)
    elif dist_id == 5:  # Gamma
        shape = float(np.clip(np.exp(p1) * 1.5, 0.5, 5.0))
        scale = float(np.exp(p2) / hazard_mult)
        raw = rng.gamma(shape, scale, size=n)
    elif dist_id == 6:  # Cure-fraction / immunotherapy plateau
        cure_frac = float(rng.uniform(0.18, 0.48))
        is_cured = rng.random(n) < cure_frac
        shape = float(rng.uniform(0.8, 2.2))
        raw = rng.weibull(shape, size=n) * (np.exp(p2) / hazard_mult)
        raw = np.where(is_cured, span * 5.0, raw)
    elif dist_id == 7:  # Piecewise exponential
        n_pieces = int(rng.integers(3, 7))
        knots = np.sort(rng.uniform(0.05, 0.95, size=n_pieces - 1)) * span
        edges = np.concatenate(([0.0], knots, [span * 3.0]))
        rates = np.exp(rng.normal(np.log(1.0 / max(span * 0.6, 1.0)), 0.7, size=n_pieces)) * hazard_mult
        raw = np.empty(n, dtype=np.float64)
        for i in range(n):
            u = float(rng.uniform(1e-6, 1.0))
            t_out = edges[-1]
            for j in range(n_pieces):
                w = edges[j + 1] - edges[j]
                s_j = np.exp(-rates[j] * w)
                if u <= s_j:
                    u /= s_j
                else:
                    t_out = edges[j] - np.log(u) / rates[j]
                    break
            raw[i] = t_out
        if low_event_rate:
            return np.clip(raw * float(rng.uniform(4.0, 12.0)), 1e-4, span * 20.0)
        return np.clip(raw, 1e-4, span * 4.0)
    else:  # Bimodal / flexible mixture
        w_mix = float(rng.uniform(0.25, 0.75))
        comp = rng.random(n) < w_mix
        t_a = rng.weibull(float(rng.uniform(0.6, 1.3)), size=n) * 0.5
        t_b = rng.weibull(float(rng.uniform(1.8, 3.5)), size=n) * 1.8
        raw = np.where(comp, t_a, t_b) / hazard_mult

    raw = np.asarray(raw, dtype=np.float64)
    raw = np.where(np.isfinite(raw) & (raw > 1e-5), raw, 1e-3)
    q75 = float(np.quantile(raw, 0.75))
    if not np.isfinite(q75) or q75 <= 1e-6:
        q75 = 1.0
    if low_event_rate:
        # Orthopaedic implant survival (85-98% intact) or vaccine/osteoporosis low event rate (2-20%)
        target_q75 = span * float(rng.uniform(4.5, 18.0))
    else:
        target_q75 = span * float(rng.uniform(0.6, 1.5))
    return raw * (target_q75 / q75)


def _choose_nice_ticks(
    start_time: float,
    max_time: float,
    rng: np.random.Generator,
    dense_ok: bool = True,
) -> list[float]:
    """Generate journal-realistic x-axis / risk-table timepoints (including dense 15-17 col tables)."""
    if start_time > 0.0:
        span = max_time - start_time
        if abs(start_time - 15.0) < 1e-3 and abs(max_time - 135.0) < 1e-3:
            return [15.0, 45.0, 75.0, 105.0, 135.0]
        if abs(start_time - 20.0) < 1e-3 and abs(max_time - 100.0) < 1e-3:
            return [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
        step = round(span / float(rng.choice([4, 5, 6])), 1)
        return [float(round(start_time + k * step, 2)) for k in range(int(round(span / step)) + 1)]

    # Dense oncology RCT risk tables (CheckMate 816: 0, 3, 6, ..., 42/48 -> 15-17 cols!)
    if dense_ok and max_time in (42.0, 48.0) and rng.random() < 0.45:
        return [float(x) for x in range(0, int(max_time) + 1, 3)]
    if dense_ok and max_time in (15.0, 20.0) and rng.random() < 0.35:
        return [float(x) for x in range(0, int(max_time) + 1, 1)]

    candidates = [
        (3.0, [0, 0.5, 1, 1.5, 2, 2.5, 3]),
        (5.0, [0, 1, 2, 3, 4, 5]),
        (6.0, [0, 1, 2, 3, 4, 5, 6]),
        (8.0, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        (10.0, [0, 2, 4, 6, 8, 10]),
        (12.0, [0, 2, 4, 6, 8, 10, 12]),
        (15.0, [0, 3, 6, 9, 12, 15]),
        (18.0, [0, 3, 6, 9, 12, 15, 18]),
        (20.0, [0, 4, 8, 12, 16, 20]),
        (24.0, [0, 4, 8, 12, 16, 20, 24]),
        (30.0, [0, 5, 10, 15, 20, 25, 30]),
        (36.0, [0, 6, 12, 18, 24, 30, 36]),
        (42.0, [0, 6, 12, 18, 24, 30, 36, 42]),
        (48.0, [0, 6, 12, 18, 24, 30, 36, 42, 48]),
        (60.0, [0, 12, 24, 36, 48, 60]),
        (72.0, [0, 12, 24, 36, 48, 60, 72]),
        (120.0, [0, 24, 48, 72, 96, 120]),
        (200.0, [0, 50, 100, 150, 200]),
        (365.0, [0, 60, 120, 180, 240, 300, 360]),
        (730.0, [0, 100, 200, 300, 400, 500, 600, 700]),
        (1000.0, [0, 200, 400, 600, 800, 1000]),
        (1500.0, [0, 300, 600, 900, 1200, 1500]),
    ]
    for cap, ticks in candidates:
        if abs(max_time - cap) < 1e-3:
            if cap == 24.0 and rng.random() < 0.25:
                return [0.0, 3.0, 6.0, 12.0, 18.0, 24.0]
            if cap == 36.0 and rng.random() < 0.25:
                return [0.0, 3.0, 6.0, 12.0, 24.0, 36.0]
            return [float(x) for x in ticks]
    n_ticks = int(rng.choice([5, 6, 7]))
    return [float(x) for x in np.linspace(0.0, max_time, n_ticks)]


def simulate_study(
    rng: np.random.Generator,
    hard_case: bool = False,
    profile: str = "default",
    force_archetype: Optional[str] = None,
) -> SimulatedStudy:
    """Simulate a realistic multi-arm survival dataset spanning oncology & non-oncology domains."""
    if force_archetype == "hard_risk_table":
        n_arms = int(rng.choice([2, 3, 4, 5], p=[0.30, 0.35, 0.25, 0.10]))
    elif force_archetype == "vintage_scan":
        n_arms = int(rng.choice([2, 3], p=[0.78, 0.22]))
    else:
        n_arms = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.11, 0.48, 0.20, 0.13, 0.05, 0.03]))

    # Domain-inspired regime (oncology standard, high-survival ortho/registry, low-event vaccine/osteo, age-axis, EHR mega-cohort)
    if force_archetype == "hard_risk_table" and rng.random() < 0.45:
        cohort_mode = "ehr_mega_cohort"
    elif force_archetype == "vintage_scan" and rng.random() < 0.65:
        cohort_mode = "low_event_high_surv"
    elif force_archetype == "cumhaz_stata":
        cohort_mode = "standard"
    elif profile == "sprint_c":
        cohort_mode = str(
            rng.choice(
                ["standard", "low_event_high_surv", "large_registry", "ehr_mega_cohort", "age_axis", "landmark_start"],
                p=[0.46, 0.24, 0.10, 0.10, 0.05, 0.05],
            )
        )
    else:
        cohort_mode = str(
            rng.choice(
                ["standard", "low_event_high_surv", "large_registry", "ehr_mega_cohort", "age_axis", "landmark_start"],
                p=[0.52, 0.22, 0.11, 0.03, 0.06, 0.06],
            )
        )

    ehr_display_scale = 1
    if cohort_mode == "ehr_mega_cohort":
        # Simulate exact 2,500-4,000 IPD trajectories and scale displayed counts to 100k-1.5M EHR cohorts!
        n1 = int(rng.integers(2200, 3800))
        ehr_display_scale = int(rng.integers(40, 380))
    elif cohort_mode == "large_registry":
        # Full exact large-N simulation (1,200 - 6,000) so IPD, KM step heights, and comma risk tables match identically!
        n1 = int(rng.integers(1200, 6000))
    else:
        regime_n = str(rng.choice(["small", "medium", "large"], p=[0.24, 0.54, 0.22]))
        if regime_n == "small":
            n1 = int(rng.integers(18, 60))
        elif regime_n == "medium":
            n1 = int(rng.integers(60, 260))
        else:
            n1 = int(rng.integers(260, 700))

    arm_ns = [n1]
    for _ in range(1, n_arms):
        ratio = float(0.42 + 0.58 * rng.beta(5, 1))
        arm_ns.append(max(12, int(round(ratio * n1))))

    is_age_axis = cohort_mode == "age_axis"
    if is_age_axis:
        time_unit = "Age"
        start_time = 20.0
        max_time = 100.0
    elif cohort_mode == "landmark_start":
        time_unit = "Days"
        start_time = float(rng.choice([14.0, 15.0, 30.0]))
        max_time = start_time + float(rng.choice([120.0, 180.0, 360.0]))
    else:
        start_time = 0.0
        time_unit = str(rng.choice(["Months", "Years", "Days", "Weeks"], p=[0.52, 0.26, 0.14, 0.08]))
        scale_choices = {
            "Years": [3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0],
            "Months": [12.0, 18.0, 24.0, 36.0, 42.0, 48.0, 60.0, 72.0, 120.0, 200.0],
            "Weeks": [24.0, 48.0, 60.0],
            "Days": [365.0, 730.0, 1000.0, 1500.0],
        }
        max_time = float(rng.choice(scale_choices[time_unit]))

    span = max_time - start_time
    risk_times = _choose_nice_ticks(start_time, max_time, rng)
    x_axis_ticks = list(risk_times)

    # Optional dense sub-tick risk table (e.g. 1-month or 3-month RT beneath coarser major X-axis ticks!)
    # Avoid pairing 15+ dense sub-tick columns with 7-digit EHR mega-cohort numbers so cells never collide.
    dense_subtick_prob = 0.55 if force_archetype == "hard_risk_table" else (0.20 if profile == "sprint_c" else 0.06)
    max_dense_cols = 9 if cohort_mode == "ehr_mega_cohort" else 17
    is_dense_subtick = False
    if (
        start_time == 0.0
        and 5 <= len(risk_times) <= 9
        and rng.random() < dense_subtick_prob
    ):
        # Insert midpoint columns into risk_times while keeping x_axis_ticks at major ticks
        diffs = np.diff(risk_times)
        if np.allclose(diffs, diffs[0], rtol=1e-3) and diffs[0] >= 2.0:
            half_step = 0.5 * float(diffs[0])
            if abs(half_step - round(half_step)) < 1e-6:
                dense_rt: list[float] = []
                for j_rt in range(len(risk_times) - 1):
                    dense_rt.append(float(risk_times[j_rt]))
                    dense_rt.append(float(round(risk_times[j_rt] + half_step, 4)))
                dense_rt.append(float(risk_times[-1]))
                if len(dense_rt) <= max_dense_cols:
                    risk_times = dense_rt
                    is_dense_subtick = True

    cens_regime = str(rng.choice(["none", "low", "moderate", "heavy"], p=[0.08, 0.24, 0.42, 0.26]))
    if cens_regime == "none":
        target_cens = 0.0
    elif cens_regime == "low":
        target_cens = float(rng.uniform(0.05, 0.15))
    elif cens_regime == "moderate":
        target_cens = float(rng.uniform(0.15, 0.40))
    else:
        target_cens = float(rng.uniform(0.40, 0.72))

    difficulty_tags: list[str] = []
    if cohort_mode == "low_event_high_surv":
        difficulty_tags.append("high_surv_low_event")
    elif cohort_mode == "age_axis":
        difficulty_tags.append("age_axis")
    elif cohort_mode == "landmark_start":
        difficulty_tags.append("nonzero_x_start")
    elif cohort_mode == "large_registry":
        difficulty_tags.append("large_n_registry")
    elif cohort_mode == "ehr_mega_cohort":
        difficulty_tags.append("ehr_mega_cohort")
    if is_dense_subtick:
        difficulty_tags.append("dense_subtick_rt")

    force_crossing = hard_case and n_arms >= 2 and (not is_age_axis) and rng.random() < 0.42
    force_delayed_sep = (not force_crossing) and hard_case and n_arms >= 2 and rng.random() < 0.35
    discrete_visits = hard_case and rng.random() < 0.16
    include_flat_100_arm = hard_case and n_arms >= 3 and rng.random() < 0.20

    if force_archetype == "hard_risk_table" and rng.random() < 0.60:
        long_pools = [p for p in CLINICAL_LABEL_POOLS if max(len(x) for x in p[:n_arms]) >= 26]
        pool = long_pools[int(rng.integers(0, len(long_pools)))]
    else:
        pool = CLINICAL_LABEL_POOLS[int(rng.integers(0, len(CLINICAL_LABEL_POOLS)))]
    arm_labels = pool[:n_arms]

    same_dist = rng.random() < 0.35
    shared_dist = int(rng.integers(0, 9))

    arms_out: list[KMArmData] = []
    ipd_rows: list[pd.DataFrame] = []
    risk_counts: dict[int, list[int]] = {}
    cum_events_at_risk: dict[int, list[int]] = {}
    cum_censor_at_risk: dict[int, list[int]] = {}

    if force_crossing:
        difficulty_tags.append("crossing")
    if force_delayed_sep:
        difficulty_tags.append("overlapping_early")
    if discrete_visits:
        difficulty_tags.append("heavy_ties")
    if include_flat_100_arm:
        difficulty_tags.append("flat_100_arm")

    for arm_id in range(n_arms):
        n_sim = arm_ns[arm_id]
        scale_factor = float(ehr_display_scale)
        n_disp = int(round(n_sim * scale_factor))

        if include_flat_100_arm and arm_id == n_arms - 1:
            # Zero-event arm staying completely flat at 1.0 (like CheckMate 816 Chemo pCR!)
            obs_t = start_time + rng.uniform(0.35, 1.0, size=n_sim) * span
            status = np.zeros(n_sim, dtype=np.int32)
        else:
            if is_age_axis:
                # Concave aging curve (flat near 1.0 until age 60, drops sharply 70-95)
                ev_delta = rng.weibull(float(rng.uniform(4.5, 6.5)), size=n_sim) * float(rng.uniform(58.0, 68.0))
            elif force_crossing and arm_id < 2:
                if arm_id == 0:
                    ev_delta = rng.weibull(0.68, size=n_sim) * (span * 0.58)
                else:
                    ev_delta = rng.weibull(2.15, size=n_sim) * (span * 0.46)
            elif force_delayed_sep and arm_id < 2:
                delay_t = span * float(rng.uniform(0.15, 0.30))
                base_rate = 1.0 / (span * 0.85)
                ev_delta = rng.exponential(scale=1.0 / base_rate, size=n_sim)
                late_mask = ev_delta > delay_t
                mult = 0.45 if arm_id == 0 else 1.45
                ev_delta[late_mask] = delay_t + (ev_delta[late_mask] - delay_t) / mult
            else:
                dist_id = shared_dist if same_dist else int(rng.integers(0, 9))
                h_mult = float(np.exp(rng.normal(0.0, 0.35)))
                ev_delta = _sample_event_times(
                    rng,
                    n_sim,
                    span,
                    dist_id,
                    hazard_mult=h_mult,
                    low_event_rate=(cohort_mode == "low_event_high_surv"),
                )

            if discrete_visits:
                step_grid = span / float(rng.choice([4, 6, 10, 12]))
                ev_delta = np.maximum(step_grid * 0.5, np.round(ev_delta / step_grid) * step_grid)

            if target_cens <= 0.0:
                cens_delta = np.full(n_sim, np.inf)
            else:
                med_ev = float(np.median(ev_delta))
                c_rate = (target_cens / max(1.0 - target_cens, 0.05)) / max(med_ev, 1e-4)
                cens_delta = rng.exponential(scale=1.0 / c_rate, size=n_sim)

            obs_delta = np.minimum(ev_delta, cens_delta)
            status = (ev_delta <= cens_delta).astype(np.int32)

            admin_cut = span * float(rng.uniform(0.84, 1.0))
            after_cut = obs_delta > admin_cut
            obs_delta[after_cut] = admin_cut
            status[after_cut] = 0

            obs_t = start_time + np.maximum(obs_delta, span * 1e-4)

        km = fit_kaplan_meier(obs_t, status, start_time=start_time)
        arms_out.append(
            KMArmData(
                arm_id=arm_id,
                label=arm_labels[arm_id],
                n_init=n_disp,
                times=km["times"],
                survival=km["survival"],
                ci_lower=km["ci_lower"],
                ci_upper=km["ci_upper"],
                n_risk=km["n_risk"],
                n_event=km["n_event"],
                n_censor=km["n_censor"],
                median_true=km["median_true"],
            )
        )

        nr_list, ce_list, cc_list = [], [], []
        for rt in risk_times:
            nr_list.append(int(round(np.sum(obs_t >= rt - 1e-9) * scale_factor)))
            ce_list.append(int(round(np.sum((obs_t <= rt + 1e-9) & (status == 1)) * scale_factor)))
            cc_list.append(int(round(np.sum((obs_t <= rt + 1e-9) & (status == 0)) * scale_factor)))
        risk_counts[arm_id] = nr_list
        cum_events_at_risk[arm_id] = ce_list
        cum_censor_at_risk[arm_id] = cc_list

        ipd_rows.append(
            pd.DataFrame(
                {
                    "arm_id": arm_id,
                    "arm_label": arm_labels[arm_id],
                    "time": obs_t,
                    "status": status,
                }
            )
        )

    return SimulatedStudy(
        n_arms=n_arms,
        time_unit=time_unit,
        start_time=start_time,
        max_time=max_time,
        is_age_axis=is_age_axis,
        arms=arms_out,
        ipd=pd.concat(ipd_rows, ignore_index=True),
        risk_times=risk_times,
        risk_counts=risk_counts,
        cum_events_at_risk=cum_events_at_risk,
        cum_censor_at_risk=cum_censor_at_risk,
        x_axis_ticks=x_axis_ticks,
        difficulty_tags=difficulty_tags,
    )
