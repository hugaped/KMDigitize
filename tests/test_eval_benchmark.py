"""Unit tests for upgraded external blind-validation harness (`kmdigitize.eval_benchmark`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from kmdigitize.eval_benchmark import (
    compute_curve_agreement,
    evaluate_figure_detailed,
    evaluate_risk_table,
    run_benchmark,
)
from kmdigitize.reconstruction.guyot import reconstruct_ipd_guyot
from kmdigitize.reconstruction.stats import cox_ph_two_arms


def _write_curve(path: Path, t: list[float], v: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time": t, "value": v}).to_csv(path, index=False)


def test_curve_agreement_survival_and_cuminc() -> None:
    t = np.array([0.0, 6.0, 12.0, 24.0])
    s_ref = np.array([1.0, 0.80, 0.60, 0.40])
    s_pred = np.array([1.0, 0.82, 0.58, 0.42])
    m = compute_curve_agreement(t, s_ref, t, s_pred, curve_type="survival")
    assert 0.01 < m["mae"] < 0.025
    assert abs(m["max_err"] - 0.02) < 1e-6
    assert m["x_span_coverage"] == 1.0

    # Cumulative incidence exact match
    f_ref = np.array([0.0, 0.02, 0.05, 0.09])
    m_ci = compute_curve_agreement(t, f_ref, t, f_ref, curve_type="cuminc")
    assert m_ci["mae"] < 1e-6
    assert m_ci["rmst_abs_diff"] < 1e-6


def test_evaluate_risk_table_exact_partial_and_missing() -> None:
    gt_rt = {
        "timepoints": [0, 6, 12, 18],
        "rows": [
            {"label": "Drug A", "counts": [120, 95, 62, 30]},
            {"label": "Placebo", "counts": [118, 84, 48, 19]},
        ],
    }
    # Swapped row order + 1-cell error (63 vs 62) + missing last timepoint
    pred_rt = {
        "timepoints": [0.0, 6.0, 12.0],
        "rows": [
            {"label": "Placebo", "counts": [118, 84, 48]},
            {"label": "Drug A", "counts": [120, 95, 63]},
        ],
    }
    res = evaluate_risk_table(gt_rt, pred_rt)
    assert res["rt_detected"] is True
    assert res["rt_row_count_exact"] is True
    assert abs(res["rt_timepoint_recall"] - 0.75) < 1e-6
    assert abs(res["rt_cell_exact_rate"] - (5.0 / 8.0)) < 1e-6  # 5 exact out of 8 total GT cells
    assert abs(res["rt_cell_mae"] - (1.0 / 6.0)) < 1e-6         # 1 total abs err across 6 matched cells
    assert res["rt_n0_exact_rate"] == 1.0

    # Missing risk table
    res_miss = evaluate_risk_table(gt_rt, None)
    assert res_miss["rt_detected"] is False
    assert res_miss["rt_cell_exact_rate"] == 0.0


def test_full_curve_partial_arms_tier_ab_and_4way_hitl(tmp_path: Path) -> None:
    """Verify full-curve scoring with generic arm labels, partial ref arms (3 pred vs 2 ref),
    Tier A vs Tier B unprinted-N HR, HR vs RR stratification, and --pred-dir + --hitl-dir 4-way scoring.
    """
    t = np.linspace(0.0, 36.0, 37)
    s_act = np.exp(-0.025 * t)
    s_ref = np.exp(-0.045 * t)
    s_extra = np.exp(-0.035 * t)  # 3rd plotted arm not digitized in WPD ref

    # Generate true reference Guyot HR to serve as published HR
    ipd_a = reconstruct_ipd_guyot(t, s_act, n_init_fallback=300, total_events=180, arm_id=1, arm_label="Active").ipd
    ipd_r = reconstruct_ipd_guyot(t, s_ref, n_init_fallback=300, total_events=240, arm_id=0, arm_label="Placebo").ipd
    true_hr, lo_hr, hi_hr, _ = cox_ph_two_arms(
        ipd_r["time"].to_numpy(), ipd_r["status"].to_numpy(),
        ipd_a["time"].to_numpy(), ipd_a["status"].to_numpy(),
    )

    _write_curve(tmp_path / "ref_curves" / "fig1__Active.csv", t.tolist(), s_act.tolist())
    _write_curve(tmp_path / "ref_curves" / "fig1__Placebo.csv", t.tolist(), s_ref.tolist())

    manifest = {
        "schema_version": 2,
        "figures": [
            {
                "id": "fig1",
                "domain": "oncology",
                "sub_domain": "nsclc_os",
                "study": "Trial X",
                "image": "dummy.png",
                "curve_type": "survival",
                "n_arms": 3,
                "n_ref_curves": 2,
                "partial_ref_arms": True,
                "has_printed_risk_table": False,
                "comparisons": [
                    {
                        "active_arm": "Active",
                        "ref_arm": "Placebo",
                        "effect_type": "HR",
                        "published_effect": float(true_hr),
                        "published_ci": [float(lo_hr), float(hi_hr)],
                        "x_max_for_hr": None,
                    }
                ],
                "published_hr": float(true_hr),
                "ref_arm_label": "Placebo",
                "arms": [
                    {"label": "Active", "ref_curve_csv": "ref_curves/fig1__Active.csv", "n": 300, "tot_events": 180},
                    {"label": "Placebo", "ref_curve_csv": "ref_curves/fig1__Placebo.csv", "n": 300, "tot_events": 240},
                ],
            }
        ],
    }
    manifest_path = tmp_path / "ground_truth.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Build saved Auto export (with generic "Arm 1/2/3" labels and percent Y-scale in curves.csv!)
    auto_dir = tmp_path / "auto_pred" / "fig1"
    auto_dir.mkdir(parents=True)
    # Arm 0 = Placebo (with slight 0.015 perturbation), Arm 1 = Extra 3rd arm, Arm 2 = Active
    curves_auto = pd.concat([
        pd.DataFrame({"arm_id": 0, "arm_label": "Arm 1", "time": t, "value": np.clip(s_ref + 0.015, 0, 1) * 100.0}),
        pd.DataFrame({"arm_id": 1, "arm_label": "Arm 2", "time": t, "value": s_extra * 100.0}),
        pd.DataFrame({"arm_id": 2, "arm_label": "Arm 3", "time": t, "value": np.clip(s_act - 0.01, 0, 1) * 100.0}),
    ])
    curves_auto.to_csv(auto_dir / "curves.csv", index=False)
    # Tier A IPD used default N=100 fallback
    ipd_a0 = reconstruct_ipd_guyot(t, np.clip(s_ref + 0.015, 0, 1), n_init_fallback=100, arm_id=0, arm_label="Arm 1").ipd
    ipd_a2 = reconstruct_ipd_guyot(t, np.clip(s_act - 0.01, 0, 1), n_init_fallback=100, arm_id=2, arm_label="Arm 3").ipd
    pd.concat([ipd_a0, ipd_a2]).to_csv(auto_dir / "ipd.csv", index=False)
    (auto_dir / "summary.json").write_text(
        json.dumps({
            "source_kind": "raster_ml",
            "curve_type": "survival",
            "needs_review": False,
            "calibration": {"y_scale": "percent", "x_residual_px": 0.4, "y_residual_px": 0.3},
            "direct_curve_summaries": [
                {"arm_id": 0, "arm_label": "Arm 1", "median": None, "landmarks": {}},
                {"arm_id": 1, "arm_label": "Arm 2", "median": None, "landmarks": {}},
                {"arm_id": 2, "arm_label": "Arm 3", "median": None, "landmarks": {}},
            ],
            "arm_summaries": [],
            "pairwise_comparisons": [],
        }),
        encoding="utf-8",
    )

    # Build saved HITL export (perfect curves!)
    hitl_dir = tmp_path / "hitl_pred" / "fig1"
    hitl_dir.mkdir(parents=True)
    curves_hitl = pd.concat([
        pd.DataFrame({"arm_id": 0, "arm_label": "Placebo", "time": t, "value": s_ref}),
        pd.DataFrame({"arm_id": 1, "arm_label": "Active", "time": t, "value": s_act}),
    ])
    curves_hitl.to_csv(hitl_dir / "curves.csv", index=False)
    pd.concat([ipd_r, ipd_a]).to_csv(hitl_dir / "ipd.csv", index=False)
    (hitl_dir / "summary.json").write_text(
        json.dumps({
            "source_kind": "raster_ml",
            "curve_type": "survival",
            "needs_review": False,
            "calibration": {"y_scale": "proportion", "x_residual_px": 0.2, "y_residual_px": 0.2},
            "direct_curve_summaries": [
                {"arm_id": 0, "arm_label": "Placebo", "median": None, "landmarks": {}},
                {"arm_id": 1, "arm_label": "Active", "median": None, "landmarks": {}},
            ],
            "arm_summaries": [],
            "pairwise_comparisons": [],
        }),
        encoding="utf-8",
    )

    out_dir = tmp_path / "report"
    rows, agg = run_benchmark(
        manifest_path=manifest_path,
        out_dir=out_dir,
        pred_dir=tmp_path / "auto_pred",
        hitl_dir=tmp_path / "hitl_pred",
    )
    assert len(rows) == 1
    r = rows[0]
    # Generic labels matched via curve proximity + partial 3-vs-2 arms handled cleanly!
    assert r.arm_count_exact is True
    assert r.curve_type_exact is True
    assert r.curve_mae is not None and 0.008 < r.curve_mae < 0.018
    assert r.hitl_curve_mae is not None and r.hitl_curve_mae < 1e-5
    assert r.wpd_hr is not None and abs(r.wpd_hr - true_hr) < 1e-4
    assert r.pred_hr is not None and r.tier_b_hr is not None
    assert r.hitl_hr is not None and abs(r.hitl_hr - true_hr) < 1e-4
    assert "oncology" in agg["by_domain"]
    assert "hitl" in agg["hr_comparison_hr_only"]
    assert (out_dir / "benchmark_comparisons.csv").exists()
    qc_png = out_dir / "qc_plots" / "fig1_qc.png"
    assert qc_png.exists() and qc_png.stat().st_size > 2000
    assert r.qc_plot == "qc_plots/fig1_qc.png"
    md = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    assert "KMDigitize Auto — Tier A" in md
    assert "KMDigitize Auto — Tier B" in md
    assert "KMDigitize HITL" in md
    assert "[QC](qc_plots/fig1_qc.png)" in md


def test_wpd_flagged_arm_and_null_risk_table_cells(tmp_path: Path) -> None:
    """Ensure flagged/excluded WPD curves and trailing None risk-table cells score & plot cleanly."""
    from PIL import Image
    from kmdigitize.eval_benchmark import compute_wpd_baseline_hr

    t = np.array([0.0, 6.0, 12.0, 18.0, 24.0])
    f_zol = np.array([0.0, 0.005, 0.012, 0.020, 0.028])
    f_pbo = np.array([0.0, 0.008, 0.018, 0.030, 0.045])
    _write_curve(tmp_path / "ref_curves" / "lyles__Zoledronic.csv", t.tolist(), f_zol.tolist())
    Image.new("RGB", (320, 240), color=(245, 245, 245)).save(tmp_path / "lyles.png")

    manifest = {
        "schema_version": 2,
        "figures": [
            {
                "id": "lyles_test",
                "domain": "osteoporosis",
                "sub_domain": "osteo_hip",
                "study": "Lyles2007_hip",
                "image": "lyles.png",
                "curve_type": "cuminc",
                "n_arms": 2,
                "n_ref_curves": 1,
                "partial_ref_arms": True,
                "wpd_flagged": True,
                "has_printed_risk_table": True,
                "x_unit_plot": "months",
                "risk_table": {
                    "timepoints": [0.0, 6.0, 12.0, 18.0, 24.0],
                    "rows": [
                        {"label": "Zoledronic", "counts": [1065, 980, 900, 750, 500]},
                        {"label": "Placebo", "counts": [1062, 975, 895, 740, None]},
                    ],
                },
                "comparisons": [
                    {
                        "active_arm": "Zoledronic",
                        "ref_arm": "Placebo",
                        "effect_type": "HR",
                        "published_effect": 0.70,
                        "published_ci": [0.41, 1.19],
                    }
                ],
                "arms": [
                    {"label": "Zoledronic", "ref_curve_csv": "ref_curves/lyles__Zoledronic.csv", "n": 1065},
                    {"label": "Placebo", "ref_curve_csv": None, "n": 1062, "wpd_flagged": True},
                ],
            }
        ],
    }
    mp = tmp_path / "gt.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")

    # Saved pred for both arms
    pdir = tmp_path / "pred" / "lyles_test"
    pdir.mkdir(parents=True)
    pd.concat([
        pd.DataFrame({"arm_id": 0, "arm_label": "Zoledronic", "time": t, "value": f_zol}),
        pd.DataFrame({"arm_id": 1, "arm_label": "Placebo", "time": t, "value": f_pbo}),
    ]).to_csv(pdir / "curves.csv", index=False)
    ipd_z = reconstruct_ipd_guyot(t, f_zol, risk_times=[0, 6, 12, 18, 24], n_risk=[1065, 980, 900, 750, 500], arm_id=0, arm_label="Zoledronic", curve_type="cuminc").ipd
    ipd_p = reconstruct_ipd_guyot(t, f_pbo, risk_times=[0, 6, 12, 18], n_risk=[1062, 975, 895, 740], arm_id=1, arm_label="Placebo", curve_type="cuminc").ipd
    pd.concat([ipd_z, ipd_p]).to_csv(pdir / "ipd.csv", index=False)
    (pdir / "summary.json").write_text(
        json.dumps({
            "source_kind": "raster_ml",
            "curve_type": "cuminc",
            "needs_review": False,
            "calibration": {"y_scale": "proportion"},
            "direct_curve_summaries": [
                {"arm_id": 0, "arm_label": "Zoledronic", "median": None, "landmarks": {}},
                {"arm_id": 1, "arm_label": "Placebo", "median": None, "landmarks": {}},
            ],
            "arm_summaries": [],
            "risk_table": {
                "timepoints": [0.0, 6.0, 12.0, 18.0, 24.0],
                "rows": [
                    {"label": "Zoledronic", "counts": [1065, 980, 900, 750, 500]},
                    {"label": "Placebo", "counts": [1062, 975, 895, 740, 490]},
                ],
            },
        }),
        encoding="utf-8",
    )

    # Also verify compute_wpd_baseline_hr handles None cell cleanly when both curves exist
    wpd_hr = compute_wpd_baseline_hr(
        manifest["figures"][0],
        {"Zoledronic": (t, f_zol), "Placebo": (t, f_pbo)},
        manifest["figures"][0]["comparisons"][0],
    )
    assert wpd_hr is not None and 0.4 < wpd_hr < 0.9

    out = tmp_path / "out_lyles"
    rows, _agg = run_benchmark(mp, out, pred_dir=tmp_path / "pred")
    assert len(rows) == 1
    assert rows[0].wpd_hr is None  # Placebo WPD curve excluded
    assert rows[0].pred_hr is not None and 0.4 < rows[0].pred_hr < 0.9
    assert rows[0].rt_cell_exact_rate == 1.0  # 9/9 non-null GT cells matched
    assert (out / "qc_plots" / "lyles_test_qc.png").exists()


def test_p0_full_span_mae_nmae_and_rt_precision_f1() -> None:
    """Verify full-span MAE catches tail truncation, nMAE scales CumInc by peak, and RT penalizes extra cols."""
    # 1. Prematurely truncated survival arm (matches perfectly on [0, 6] then drops to 0.10 in ref)
    t_ref = np.array([0.0, 6.0, 12.0, 24.0])
    s_ref = np.array([1.0, 0.80, 0.30, 0.10])
    t_pred = np.array([0.0, 6.0])
    s_pred = np.array([1.0, 0.80])
    cm = compute_curve_agreement(t_ref, s_ref, t_pred, s_pred, curve_type="survival")
    assert cm["mae"] < 1e-6                  # Overlap MAE hides truncation completely
    # Right-continuous step: 0 err on [0,12), 0.50 err on [12,24) -> exact full-span MAE ~ 0.25
    assert abs(cm["full_span_mae"] - 0.25) < 0.01
    assert abs(cm["nmae"] - cm["full_span_mae"]) < 1e-6  # Survival divides by 1.0
    assert abs(cm["x_span_coverage"] - 0.25) < 1e-6

    # 2. Low-incidence CumInc (peak 5%: right-continuous step has 0 err on [0,12) and 0.0125 on [12,24) -> MAE=0.00625, nMAE=12.5%!)
    f_ref = np.array([0.0, 0.025, 0.050])
    f_pred = np.array([0.0, 0.0125, 0.025])
    cm_ci = compute_curve_agreement(np.array([0.0, 12.0, 24.0]), f_ref, np.array([0.0, 12.0, 24.0]), f_pred, curve_type="cuminc")
    assert abs(cm_ci["full_span_mae"] - 0.00625) < 0.001   # Raw MAE looks "sub-1%"
    assert abs(cm_ci["nmae"] - 0.125) < 0.01               # Relative nMAE exposes 12.5% error vs 5% peak

    # 3. Hallucinated extra risk-table columns penalized by precision & F1 (mcclung2001 pattern)
    gt_rt = {
        "timepoints": [0.0, 12.0, 24.0, 36.0],
        "rows": [
            {"label": "Placebo", "counts": [1821, 1526, 1339, 1210]},
            {"label": "Risedronate", "counts": [3624, 3040, 2681, 2464]},
        ],
    }
    pred_rt = {
        "timepoints": [0.0, 12.0, 15.0, 18.0, 24.0, 33.0, 36.0],
        "rows": [
            {"label": "Risedronate", "counts": [3624, 3040, None, None, 2681, 2, 2464]},
            {"label": "Placebo", "counts": [1821, 1526, 6, None, 1339, 1, 1210]},
        ],
    }
    rt = evaluate_risk_table(gt_rt, pred_rt)
    assert rt["rt_timepoint_recall"] == 1.0
    assert abs(rt["rt_timepoint_precision"] - (4.0 / 7.0)) < 1e-6
    assert rt["rt_extra_cols"] == 3
    assert rt["rt_cell_exact_rate"] == 1.0
    assert abs(rt["rt_cell_precision"] - (8.0 / 11.0)) < 1e-6
    assert rt["rt_cell_f1"] < 0.85


def test_p0_degenerate_cox_rejection_strict_tier_a_and_tier_b_fallback(tmp_path: Path) -> None:
    """Verify 0-event separation & non-converged pw_list[0] rejection, Strict Tier A label-swap detection,
    Tier B paper-N fallback when printed RT OCR fails (with tot_events > 100), and ITT aggregation.
    """
    from kmdigitize.eval_benchmark import aggregate_benchmark_metrics

    t = np.linspace(0.0, 24.0, 25)
    s_act = np.exp(-0.03 * t)
    s_ref = np.exp(-0.05 * t)

    # True HR with N=250 per arm, tot_events > 100 (previously crashed Tier B when n_fallback=100!)
    ipd_a = reconstruct_ipd_guyot(t, s_act, n_init_fallback=250, total_events=125, arm_id=1, arm_label="DrugA").ipd
    ipd_r = reconstruct_ipd_guyot(t, s_ref, n_init_fallback=250, total_events=170, arm_id=0, arm_label="Control").ipd
    true_hr, lo_hr, hi_hr, _ = cox_ph_two_arms(
        ipd_r["time"].to_numpy(), ipd_r["status"].to_numpy(),
        ipd_a["time"].to_numpy(), ipd_a["status"].to_numpy(),
    )
    _write_curve(tmp_path / "ref_curves" / "f_sep__DrugA.csv", t.tolist(), s_act.tolist())
    _write_curve(tmp_path / "ref_curves" / "f_sep__Control.csv", t.tolist(), s_ref.tolist())

    spec_sep = {
        "id": "f_sep",
        "domain": "oncology",
        "sub_domain": "nsclc_pfs",
        "study": "SepTrial",
        "image": "dummy.png",
        "curve_type": "survival",
        "n_arms": 2,
        "has_printed_risk_table": True,
        "comparisons": [
            {
                "active_arm": "DrugA",
                "ref_arm": "Control",
                "effect_type": "HR",
                "published_effect": float(true_hr),
                "published_ci": [float(lo_hr), float(hi_hr)],
            }
        ],
        "arms": [
            {"label": "DrugA", "ref_curve_csv": "ref_curves/f_sep__DrugA.csv", "n": 250, "tot_events": 125},
            {"label": "Control", "ref_curve_csv": "ref_curves/f_sep__Control.csv", "n": 250, "tot_events": 170},
        ],
    }

    # Case 1: 0 events in Control IPD + non-converged pw_list[0] with HR=1.0 + missing printed RT OCR
    curves_df = pd.concat([
        pd.DataFrame({"arm_id": 0, "arm_label": "Control", "time": t, "value": s_ref}),
        pd.DataFrame({"arm_id": 1, "arm_label": "DrugA", "time": t, "value": s_act}),
    ])
    ipd_zero_ev = pd.DataFrame({
        "arm_id": [0, 0, 1, 1],
        "arm_label": ["Control", "Control", "DrugA", "DrugA"],
        "time": [10.0, 20.0, 5.0, 15.0],
        "status": [0, 0, 1, 1],
    })
    summary_sep = {
        "source_kind": "raster_ml",
        "curve_type": "survival",
        "needs_review": True,
        "calibration": {"y_scale": "proportion"},
        "direct_curve_summaries": [
            {"arm_id": 0, "arm_label": "Control", "median": None, "landmarks": {}},
            {"arm_id": 1, "arm_label": "DrugA", "median": None, "landmarks": {}},
        ],
        "arm_summaries": [],
        "risk_table": None,  # Printed RT failed OCR!
        "pairwise_comparisons": [
            {
                "ref_arm_id": 0,
                "ref_arm_label": "Control",
                "comp_arm_id": 1,
                "comp_arm_label": "DrugA",
                "hazard_ratio": 1.0,
                "hr_ci_lower": 0.0,
                "hr_ci_upper": float("inf"),
                "cox_converged": False,
            }
        ],
    }
    m1, comps1 = evaluate_figure_detailed(spec_sep, summary_sep, ipd_df=ipd_zero_ev, curves_df=curves_df, base_dir=tmp_path)
    assert len(comps1) == 1
    assert comps1[0].auto_tier_a_hr is None            # Rejected 0-event separation & non-converged HR=1.0!
    assert comps1[0].auto_tier_a_separated is True
    assert comps1[0].auto_tier_a_strict_hr is None
    # Tier B falls back to paper N=250 + tot_events (125/170) with constrained IPD -> recovers true HR!
    assert comps1[0].auto_tier_b_hr is not None
    assert abs(comps1[0].auto_tier_b_hr - true_hr) / true_hr < 0.15

    # Case 2: Swapped text labels on valid IPD -> Tier A Strict catches swap (1/HR), Oracle fixes it
    ipd_swapped = pd.concat([
        ipd_r.assign(arm_id=0, arm_label="DrugA"),      # Control curve mislabeled as DrugA!
        ipd_a.assign(arm_id=1, arm_label="Control"),    # DrugA curve mislabeled as Control!
    ])
    curves_swapped = pd.concat([
        pd.DataFrame({"arm_id": 0, "arm_label": "DrugA", "time": t, "value": s_ref}),
        pd.DataFrame({"arm_id": 1, "arm_label": "Control", "time": t, "value": s_act}),
    ])
    summary_swapped = {
        "source_kind": "raster_ml",
        "curve_type": "survival",
        "needs_review": False,
        "calibration": {"y_scale": "proportion"},
        "direct_curve_summaries": [
            {"arm_id": 0, "arm_label": "DrugA", "median": None, "landmarks": {}},
            {"arm_id": 1, "arm_label": "Control", "median": None, "landmarks": {}},
        ],
        "arm_summaries": [],
        "pairwise_comparisons": [],
    }
    m2, comps2 = evaluate_figure_detailed(spec_sep, summary_swapped, ipd_df=ipd_swapped, curves_df=curves_swapped, base_dir=tmp_path)
    assert comps2[0].auto_tier_a_label_status == "swapped_vs_oracle"
    assert comps2[0].auto_tier_a_hr is not None and abs(comps2[0].auto_tier_a_hr - true_hr) < 1e-4
    assert comps2[0].auto_tier_a_strict_hr is not None
    assert abs(comps2[0].auto_tier_a_strict_hr - (1.0 / true_hr)) < 1e-4

    # Verify ITT aggregation across both comparisons (n_total = 2, n_evaluated = 1 for Tier A)
    agg = aggregate_benchmark_metrics([m1, m2], comparisons=comps1 + comps2)
    ta = agg["hr_comparison_hr_only"]["auto_tier_a"]
    assert ta["n_total"] == 2
    assert ta["n_evaluated"] == 1
    assert ta["n_separated"] == 1
    assert abs(ta["within_10pct_rate"] - 1.0) < 1e-6
    assert abs(ta["itt_within_10pct_rate"] - 0.5) < 1e-6
    assert "auto_tier_a_strict" in agg["hr_comparison_hr_only"]
    assert "oncology" in agg["hr_comparison_hr_only_by_domain"]
