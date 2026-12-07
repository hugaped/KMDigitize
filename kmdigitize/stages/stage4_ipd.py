"""Stage 4: Curve-guided risk-table sanitization, constrained/Guyot IPD reconstruction, and survival summaries."""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from kmdigitize.ml.stage2_ocr.calibration import y_scale_divisor
from kmdigitize.ml.stage2_ocr.risk_table import sanitize_risk_row_with_curve
from kmdigitize.reconstruction.constrained_ipd import (
    compute_ensemble_pairwise_hr,
    reconstruct_ipd_constrained,
    reconstruct_ipd_ensemble,
)
from kmdigitize.reconstruction.guyot import _prepare_curve, reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import compute_arm_summary, compute_study_summary
from kmdigitize.stages.state import (
    DigitizationState,
    ExtractedArm,
    _choose_shared_default_landmarks,
    _effective_curve_type,
    compute_direct_curve_summary,
)


_GENERIC_ARM_LABEL_RE = re.compile(r"^Arm \d+$")


def refresh_needs_review(state: DigitizationState, skipped_ipd_arms: Sequence[str] = ()) -> None:
    """Re-evaluate ``state.needs_review`` and ``state.review_reasons`` monotonically.

    Combines persistent ``state.latched_review_reasons`` (which can ONLY be cleared by explicit
    user confirmation or targeted edits) with live structural/statistical quality checks.
    """
    reasons: list[str] = []

    def _add(reason: str) -> None:
        if reason not in reasons:
            reasons.append(reason)

    # 1. Preserve all latched upstream reasons (never silently dropped by downstream recomputes!)
    for lr in sorted(state.latched_review_reasons):
        _add(lr)

    # 2. Calibration checks (fallback, wrong slope sign, high residual, low RANSAC inliers)
    if state.calibration is None:
        _add("calibration_missing")
    else:
        cal = state.calibration
        if cal.is_fallback:
            _add("calibration_fallback")
        if cal.x_slope <= 0.0 or cal.y_slope >= 0.0:
            _add("calibration_bad_slope")
        if cal.x_residual_px > 3.0 or cal.y_residual_px > 3.0:
            _add("calibration_high_residual")
        if any(
            "Low x-axis RANSAC inlier" in w
            or "Low y-axis RANSAC inlier" in w
            or "RANSAC fallback" in w
            for w in cal.warnings
        ):
            _add("calibration_low_inliers")

    # 3. Stage 1 plot_panel fallback warning check (m1)
    if any("did not detect plot_panel" in w for w in state.warnings):
        _add("plot_panel_fallback")

    # 4. Curve & arm-identity checks
    if len(state.extracted_arms) == 0:
        _add("no_arms_detected")
    if any(
        a.uncertainty_fraction > 0.15 and a.prompt_source not in ("user_patch", "user_click")
        for a in state.extracted_arms
    ):
        _add("high_curve_uncertainty")
    if any(m.needs_review for m in state.arm_matches):
        _add("arm_match_uncertain")
    if len(state.extracted_arms) >= 2:
        match_by_arm = {m.arm_id: m for m in state.arm_matches}
        eff_labels = [
            (match_by_arm[a.arm_id].arm_label if a.arm_id in match_by_arm else a.label) or ""
            for a in state.extracted_arms
        ]
        if any(_GENERIC_ARM_LABEL_RE.match(lbl.strip()) for lbl in eff_labels):
            _add("generic_arm_labels")

    # 5. Stage 4 IPD & Cox checks
    if skipped_ipd_arms:
        _add("skipped_ipd_arms")
    if any(r.km_mae > 0.03 for r in state.arm_results_constrained):
        _add("high_ipd_km_mae")
    if any(c.cox_separated or not c.cox_converged for c in state.pairwise_comparisons):
        _add("cox_non_converged_or_separated")

    state.review_reasons = reasons
    state.needs_review = bool(reasons)


def recompute_summaries_only(
    state: DigitizationState,
    landmark_times: Optional[list[float]] = None,
    ref_arm_id: Optional[int] = None,
) -> None:
    """Recompute direct curve summaries, IPD arm summaries, and pairwise HRs in milliseconds without re-running Stage 4 IPD."""
    state.direct_curve_summaries = []
    state.arm_summaries = []
    state.pairwise_comparisons = []
    state.ensemble_pairwise_hrs = []

    if not state.extracted_arms or state.calibration is None:
        return

    y_scale = state.calibration.y_scale
    match_by_arm = {m.arm_id: m for m in state.arm_matches}
    valid_max_ts = [float(np.max(a.times)) for a in state.extracted_arms if len(a.times) > 0]
    shared_curve_tau = min(valid_max_ts) if valid_max_ts else state.start_time
    eff_landmarks = (
        list(landmark_times)
        if landmark_times
        else _choose_shared_default_landmarks(
            state.start_time,
            shared_curve_tau,
            risk_timepoints=state.risk_table.timepoints if state.risk_table else None,
        )
    )
    for arm in state.extracted_arms:
        if len(arm.times) < 2:
            continue
        m = match_by_arm.get(arm.arm_id)
        lbl = m.arm_label if m is not None else arm.label
        arm_copy = ExtractedArm(
            arm_id=arm.arm_id,
            label=lbl,
            steps_px=arm.steps_px,
            times=arm.times,
            values=arm.values,
        )
        state.direct_curve_summaries.append(
            compute_direct_curve_summary(
                arm_copy,
                curve_type=_effective_curve_type(state),
                y_scale=y_scale,
                start_time=state.start_time,
                landmark_times=eff_landmarks,
                rmst_tau=shared_curve_tau,
            )
        )

    if state.ipd_constrained is not None and not state.ipd_constrained.empty:
        avail_ids = sorted(int(v) for v in state.ipd_constrained["arm_id"].unique())
        if ref_arm_id is not None and int(ref_arm_id) in avail_ids:
            ref_id = int(ref_arm_id)
        else:
            ev_counts = state.ipd_constrained.groupby("arm_id")["status"].sum().to_dict()
            non_zero = [aid for aid in avail_ids if int(ev_counts.get(aid, 0)) > 0]
            ref_id = non_zero[0] if non_zero else avail_ids[0]
        state.arm_summaries, state.pairwise_comparisons = compute_study_summary(
            state.ipd_constrained,
            landmark_times=eff_landmarks,
            ref_arm_id=ref_id,
            start_time=state.start_time,
        )
        if state.ensemble_results:
            for ens in state.ensemble_results.values():
                if ens.members and eff_landmarks:
                    lm_c: dict[float, list[float]] = {float(lt): [] for lt in eff_landmarks}
                    for mem in ens.members:
                        st_m = compute_arm_summary(
                            mem.ipd,
                            landmark_times=eff_landmarks,
                            rmst_tau=shared_curve_tau,
                            start_time=state.start_time,
                        )
                        for lt, (sv, _, _) in st_m.landmarks.items():
                            lm_c[lt].append(sv)
                    ens.landmark_intervals = {
                        lt: (
                            float(np.percentile(vs, 5)),
                            float(np.percentile(vs, 50)),
                            float(np.percentile(vs, 95)),
                        )
                        for lt, vs in lm_c.items()
                        if vs
                    }
            if ref_id in state.ensemble_results:
                state.ensemble_pairwise_hrs = [
                    compute_ensemble_pairwise_hr(state.ensemble_results[ref_id], state.ensemble_results[cid])
                    for cid in avail_ids
                    if cid != ref_id and cid in state.ensemble_results
                ]


def run_stage4(
    pipeline: Any,
    state: DigitizationState,
    compare_guyot: bool = False,
    run_ensemble: bool = False,
    ensemble_samples: int = 25,
    landmark_times: Optional[list[float]] = None,
    ref_arm_id: Optional[int] = None,
) -> None:
    """Run Stage 4 IPD reconstruction & summary stats on current state (re-runnable in <1s after edits!)."""
    # Strip prior Stage 4 warnings cleanly so repeated edits never accumulate duplicates
    if state._stage4_warnings:
        prior_s4 = set(state._stage4_warnings)
        state.warnings = [w for w in state.warnings if w not in prior_s4]
        state._stage4_warnings = []

    state.direct_curve_summaries = []
    state.arm_results_constrained = []
    state.arm_results_guyot = []
    state.ensemble_results = {}
    state.ensemble_pairwise_hrs = []
    state.arm_summaries = []
    state.pairwise_comparisons = []
    state.ipd_constrained = None
    state.ipd_guyot = None

    if not state.extracted_arms or state.calibration is None:
        pipeline._refresh_needs_review(state)
        return

    y_scale = state.calibration.y_scale
    match_by_arm = {m.arm_id: m for m in state.arm_matches}

    # Always compute direct curve summaries (median, landmarks, RMST) on a SINGLE shared landmark grid!
    valid_max_ts = [float(np.max(a.times)) for a in state.extracted_arms if len(a.times) > 0]
    shared_curve_tau = min(valid_max_ts) if valid_max_ts else state.start_time
    eff_landmarks = (
        list(landmark_times)
        if landmark_times
        else _choose_shared_default_landmarks(
            state.start_time,
            shared_curve_tau,
            risk_timepoints=state.risk_table.timepoints if state.risk_table else None,
        )
    )
    for arm in state.extracted_arms:
        if len(arm.times) < 2:
            continue
        m = match_by_arm.get(arm.arm_id)
        lbl = m.arm_label if m is not None else arm.label
        arm_copy = ExtractedArm(
            arm_id=arm.arm_id,
            label=lbl,
            steps_px=arm.steps_px,
            times=arm.times,
            values=arm.values,
        )
        state.direct_curve_summaries.append(
            compute_direct_curve_summary(
                arm_copy,
                curve_type=_effective_curve_type(state),
                y_scale=y_scale,
                start_time=state.start_time,
                landmark_times=eff_landmarks,
                rmst_tau=shared_curve_tau,
            )
        )

    # Reconstruct IPD for each arm ONLY when we have either a matched risk-table row, legend n=, or user override!
    c_dfs: list[pd.DataFrame] = []
    g_dfs: list[pd.DataFrame] = []
    skipped_ipd_arms: list[str] = []
    new_s4_warnings: list[str] = []

    for arm in state.extracted_arms:
        if len(arm.times) < 2:
            continue
        m = match_by_arm.get(arm.arm_id)
        lbl = m.arm_label if m is not None else arm.label

        r_times: Optional[list[float]] = None
        n_risk_row: Optional[list[Optional[int]]] = None
        aux_row: Optional[list[Optional[int]]] = None
        aux_kind_use: Optional[Literal["cumevents", "cumcensor"]] = None
        iv_row: Optional[list[Optional[int]]] = None
        if m is not None and m.risk_row_idx is not None and state.risk_table is not None:
            ri = m.risk_row_idx
            r_times = state.risk_table.timepoints
            n_risk_row = state.risk_table.n_risk_matrix[ri]
            if (
                state.risk_table.aux_matrix is not None
                and state.risk_table.aux_kind is not None
                and ri < len(state.risk_table.aux_matrix)
            ):
                aux_row = state.risk_table.aux_matrix[ri]
                aux_kind_use = state.risk_table.aux_kind
            if state.risk_table.interval_events_matrix is not None and ri < len(state.risk_table.interval_events_matrix):
                iv_row = state.risk_table.interval_events_matrix[ri]

        # Guard Stage 4 against missing starting N(0) (late first risk timepoint treated as N0!)
        # and obvious OCR-concatenated upward jumps (e.g. '121010' after '89').
        n_override = state.n_init_overrides.get(arm.arm_id)
        n_hint = n_override if n_override is not None else arm.n_init_hint
        eff_r_times: Optional[list[float]] = list(r_times) if r_times is not None else None
        eff_n_risk: Optional[list[Optional[int]]] = list(n_risk_row) if n_risk_row is not None else None
        has_valid_rt = False
        if eff_r_times is not None and eff_n_risk is not None and len(eff_r_times) == len(eff_n_risk):
            # First run exact curve-guided KM monotonicity & envelope check on the full un-mutated row
            # (handles multi-cell valleys like '4564 -> 433 -> 2096 -> 3572' cleanly before fallback checks!)
            eff_ct_pre = _effective_curve_type(state)
            if len(arm.times) >= 2:
                t_pre, s_pre = _prepare_curve(
                    arm.times, arm.values, curve_type=eff_ct_pre, y_scale=y_scale, start_time=state.start_time
                )
                san_pre, san_pre_warns = sanitize_risk_row_with_curve(
                    eff_r_times, eff_n_risk, t_pre, s_pre, arm_label=lbl
                )
                if san_pre_warns:
                    eff_n_risk = san_pre
                    new_s4_warnings.extend(san_pre_warns)
                    state.flag_review("risk_table_sanitized", latch=True)
            # Fallback 2-sided monotonicity sanitizer for any remaining extreme spikes (e.g. '89 -> 121010')
            prev_ok: Optional[int] = None
            for j_c, val_c in enumerate(eff_n_risk):
                if val_c is None:
                    continue
                if prev_ok is not None and prev_ok >= 2 and val_c > max(prev_ok * 2.2, prev_ok + 10):
                    eff_n_risk[j_c] = None
                    new_s4_warnings.append(
                        f"Arm '{lbl}': ignored non-monotonic risk-table spike ({prev_ok} -> {val_c} at t={eff_r_times[j_c]:g})."
                    )
                    state.flag_review("risk_table_sanitized", latch=True)
                else:
                    prev_ok = val_c
            # If col 0 itself is strictly smaller than col 1 (e.g. clipped leading digits on N0), drop col 0
            valid_idxs = [j_c for j_c, v_c in enumerate(eff_n_risk) if v_c is not None]
            if len(valid_idxs) >= 2 and eff_n_risk[valid_idxs[0]] is not None and eff_n_risk[valid_idxs[1]] is not None:
                if int(eff_n_risk[valid_idxs[0]]) < int(eff_n_risk[valid_idxs[1]]):
                    bad_n0 = int(eff_n_risk[valid_idxs[0]])
                    next_n = int(eff_n_risk[valid_idxs[1]])
                    eff_n_risk[valid_idxs[0]] = None
                    valid_idxs = valid_idxs[1:]
                    new_s4_warnings.append(
                        f"Arm '{lbl}': dropped clipped starting N0={bad_n0} (< next count {next_n}) — confirm starting N."
                    )
                    state.flag_review("risk_table_sanitized", latch=True)
            if valid_idxs:
                first_t = float(eff_r_times[valid_idxs[0]])
                arm_t_span = max(float(np.max(arm.times)) - float(state.start_time), 1e-6)
                rt_steps = [b - a for a, b in zip(eff_r_times, eff_r_times[1:]) if (b - a) > 1e-6]
                min_rt_step = float(np.min(rt_steps)) if rt_steps else arm_t_span
                # Starting N(0) MUST sit right at start_time (never mistake the 2nd risk-table timepoint for N0!)
                start_tol = min(0.05 * arm_t_span, 0.30 * min_rt_step)
                if first_t <= float(state.start_time) + max(start_tol, 1e-6):
                    has_valid_rt = True
                elif n_hint is not None:
                    # Risk table missed t=0, but legend/user supplied N0 -> anchor t=start_time with n_hint!
                    eff_r_times = [float(state.start_time)] + [eff_r_times[j_c] for j_c in valid_idxs]
                    eff_n_risk = [int(n_hint)] + [eff_n_risk[j_c] for j_c in valid_idxs]
                    has_valid_rt = True
                    new_s4_warnings.append(
                        f"Arm '{lbl}': anchored missing t={state.start_time:g} risk-table count with N={n_hint}."
                    )
                else:
                    new_s4_warnings.append(
                        f"Arm '{lbl}': risk table missing starting N near t={state.start_time:g} "
                        f"(first count at t={first_t:g}) — skipped IPD until N is confirmed."
                    )
        r_times = eff_r_times
        n_risk_row = eff_n_risk

        if not has_valid_rt and n_hint is None:
            # Per design spec: NEVER fabricate a fake N=100 or treat a late t>0 count as N(0)!
            skipped_ipd_arms.append(lbl)
            continue

        eff_n_init = int(n_risk_row[0]) if (has_valid_rt and n_risk_row and n_risk_row[0] is not None) else (n_hint or 0)
        if eff_n_init > 50_000_000:
            new_s4_warnings.append(
                f"Arm '{lbl}': implausible starting N={eff_n_init:,} (>50M, likely merged OCR counts) — skipped IPD until N is confirmed."
            )
            skipped_ipd_arms.append(lbl)
            continue

        if not has_valid_rt and n_hint is not None:
            new_s4_warnings.append(
                f"Arm '{lbl}': reconstructed IPD from starting N={n_hint} only (no risk table — censoring inferred from ticks/uniform)."
            )

        use_ct = arm.censor_times if (state.use_censoring_ticks and len(arm.censor_times) > 0) else None
        use_cs = arm.censor_scores if (state.use_censoring_ticks and len(arm.censor_scores) > 0) else None

        eff_ct_s4 = _effective_curve_type(state)
        c_res = reconstruct_ipd_constrained(
            times=arm.times,
            survival=arm.values,
            risk_times=r_times if has_valid_rt else None,
            n_risk=n_risk_row if has_valid_rt else None,
            censor_times=use_ct,
            censor_scores=use_cs,
            interval_events=iv_row,
            aux_counts=aux_row,
            aux_kind=aux_kind_use,
            n_init_fallback=n_hint,
            arm_id=arm.arm_id,
            arm_label=lbl,
            curve_type=eff_ct_s4,
            y_scale=y_scale,
            start_time=state.start_time,
        )
        state.arm_results_constrained.append(c_res)
        c_dfs.append(c_res.ipd)

        if run_ensemble and eff_n_init > 250_000:
            new_s4_warnings.append(
                f"Arm '{lbl}': skipped 25-draw IPD ensemble for large cohort (N={eff_n_init:,} > 250,000) to avoid excessive runtime/RAM."
            )
        elif run_ensemble:
            ens = reconstruct_ipd_ensemble(
                times=arm.times,
                survival=arm.values,
                risk_times=r_times if has_valid_rt else None,
                n_risk=n_risk_row if has_valid_rt else None,
                censor_times=use_ct,
                censor_scores=use_cs,
                interval_events=iv_row,
                aux_counts=aux_row,
                aux_kind=aux_kind_use,
                n_init_fallback=n_hint,
                arm_id=arm.arm_id,
                arm_label=lbl,
                curve_type=eff_ct_s4,
                y_scale=y_scale,
                start_time=state.start_time,
                n_samples=ensemble_samples,
                landmark_times=eff_landmarks,
                rmst_tau=shared_curve_tau,
            )
            state.ensemble_results[arm.arm_id] = ens

        if compare_guyot:
            # Guyot expects concrete integer counts; drop None redacted columns
            g_rt = None
            g_nr = None
            if has_valid_rt and r_times is not None and n_risk_row is not None:
                pairs = [(rt, int(nr)) for rt, nr in zip(r_times, n_risk_row) if nr is not None]
                if pairs:
                    g_rt = [p[0] for p in pairs]
                    g_nr = [p[1] for p in pairs]
            g_res = reconstruct_ipd_guyot(
                times=arm.times,
                survival=arm.values,
                risk_times=g_rt,
                n_risk=g_nr,
                censor_times=use_ct,
                n_init_fallback=n_hint,
                arm_id=arm.arm_id,
                arm_label=lbl,
                curve_type=eff_ct_s4,
                y_scale=y_scale,
                start_time=state.start_time,
            )
            state.arm_results_guyot.append(g_res)
            g_dfs.append(g_res.ipd)

    if skipped_ipd_arms:
        new_s4_warnings.append(
            f"Skipped IPD reconstruction for arm(s) {skipped_ipd_arms}: neither risk table nor starting N found. "
            "Digitized curves & direct summaries are available; enter N per arm to run Stage 4 IPD."
        )

    state._stage4_warnings = new_s4_warnings
    for w in new_s4_warnings:
        if w not in state.warnings:
            state.warnings.append(w)

    if c_dfs:
        state.ipd_constrained = pd.concat(c_dfs, ignore_index=True)
        avail_ids = sorted(int(v) for v in state.ipd_constrained["arm_id"].unique())
        if ref_arm_id is not None and int(ref_arm_id) in avail_ids:
            ref_id = int(ref_arm_id)
        else:
            # Default to lowest arm_id that has >= 1 event so a flat 0-event arm doesn't separate all pairwise HRs
            ev_counts = state.ipd_constrained.groupby("arm_id")["status"].sum().to_dict()
            non_zero = [aid for aid in avail_ids if int(ev_counts.get(aid, 0)) > 0]
            ref_id = non_zero[0] if non_zero else avail_ids[0]
        state.arm_summaries, state.pairwise_comparisons = compute_study_summary(
            state.ipd_constrained,
            landmark_times=eff_landmarks,
            ref_arm_id=ref_id,
            start_time=state.start_time,
        )
        if state.ensemble_results and ref_id in state.ensemble_results:
            state.ensemble_pairwise_hrs = [
                compute_ensemble_pairwise_hr(state.ensemble_results[ref_id], state.ensemble_results[cid])
                for cid in avail_ids
                if cid != ref_id and cid in state.ensemble_results
            ]
    if g_dfs:
        state.ipd_guyot = pd.concat(g_dfs, ignore_index=True)

    pipeline._refresh_needs_review(state, skipped_ipd_arms=skipped_ipd_arms)
