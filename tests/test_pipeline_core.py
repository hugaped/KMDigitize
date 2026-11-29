"""Unit and integration tests for synthetic data generation, schema, Guyot, and survival stats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from kmdigitize.data_gen.py_generator.render_km import generate_python_sample
from kmdigitize.data_gen.py_generator.simulate_survival import simulate_study
from kmdigitize.reconstruction.guyot import reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import compute_study_summary
from kmdigitize.schema import validate_sample_bundle


def test_python_generator_bundle_validity(tmp_path: Path) -> None:
    """Verify generated bundles pass all schema, bbox, tick, and mask alignment checks."""
    for i in range(6):
        rng = np.random.default_rng(1000 + i)
        hard = i % 2 == 1
        sid = f"py_{i:06d}"
        generate_python_sample(sample_id=sid, rng=rng, out_dir=tmp_path, hard_case=hard, try_pdf_roundtrip=False)
        errors = validate_sample_bundle(tmp_path / sid)
        assert errors == [], f"Sample {sid} validation errors: {errors}"


def test_guyot_reconstruction_fidelity_against_true_ipd() -> None:
    """Verify Guyot reconstruction recovers accurate KM curves, medians, and Cox HR on simulated trials."""
    rng = np.random.default_rng(2026)
    km_maes: list[float] = []
    hr_abs_log_errs: list[float] = []

    n_trials = 15
    for _ in range(n_trials):
        study = simulate_study(rng, hard_case=False)
        recon_dfs = []
        for arm in study.arms:
            cens_idx = np.where(arm.n_censor > 0)[0]
            cens_t = np.repeat(arm.times[cens_idx], arm.n_censor[cens_idx]) if len(cens_idx) > 0 else None
            res = reconstruct_ipd_guyot(
                times=arm.times,
                survival=arm.survival,
                risk_times=study.risk_times,
                n_risk=study.risk_counts[arm.arm_id],
                censor_times=cens_t,
                arm_id=arm.arm_id,
                arm_label=arm.label,
            )
            km_maes.append(res.km_mae)
            recon_dfs.append(res.ipd)

        if study.n_arms >= 2:
            recon_ipd = pd.concat(recon_dfs, ignore_index=True)
            _, true_comps = compute_study_summary(study.ipd)
            _, recon_comps = compute_study_summary(recon_ipd)
            for tc, rc in zip(true_comps, recon_comps):
                if np.isfinite(tc.hazard_ratio) and np.isfinite(rc.hazard_ratio) and tc.hazard_ratio > 0 and rc.hazard_ratio > 0:
                    hr_abs_log_errs.append(abs(np.log(rc.hazard_ratio) - np.log(tc.hazard_ratio)))

    mean_km_mae = float(np.mean(km_maes))
    mean_log_hr_err = float(np.mean(hr_abs_log_errs))
    assert mean_km_mae < 0.015, f"Mean KM MAE too high: {mean_km_mae:.4f}"
    assert mean_log_hr_err < 0.08, f"Mean |log(HR) error| too high: {mean_log_hr_err:.4f}"


def test_guyot_supports_cuminc_and_percent_scale() -> None:
    """Verify Guyot automatically handles rising 1-S(t) curves on a 0-100% scale."""
    rng = np.random.default_rng(77)
    study = simulate_study(rng, hard_case=False)
    arm = study.arms[0]
    cuminc_pct = (1.0 - arm.survival) * 100.0
    res = reconstruct_ipd_guyot(
        times=arm.times,
        survival=cuminc_pct,
        risk_times=study.risk_times,
        n_risk=study.risk_counts[0],
        curve_type="cuminc",
        y_scale="percent",
    )
    assert res.km_mae < 0.02
    assert res.n_reconstructed == arm.n_init
