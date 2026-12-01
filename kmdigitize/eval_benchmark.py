"""Offline External Blind-Validation & Benchmark Harness (`kmdigitize-eval`).

Evaluates KMDigitize automatically (or compares saved Human-in-the-Loop exports) against a
ground-truth manifest (`ground_truth.json`) of published KM figures with known arm counts,
starting N, medians, landmark survival/incidence probabilities, and published Cox Hazard Ratios.

Usage:
    # Create a starter ground_truth.json template for a new blind external validation folder:
    kmdigitize-eval --init-template benchmarks/external_blind/ground_truth.json

    # Run fully automatic evaluation on a blind external validation suite:
    kmdigitize-eval benchmarks/external_blind/ground_truth.json --out-dir outputs/eval_blind_auto

    # Score saved Human-in-the-Loop (HITL) exported folders against the same ground truth:
    kmdigitize-eval benchmarks/external_blind/ground_truth.json --pred-dir outputs/eval_blind_hitl --out-dir outputs/eval_blind_hitl_report
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from kmdigitize.pipeline import KMDigitizePipeline, _text_similarity, export_outputs
from kmdigitize.reconstruction.stats import compute_study_summary


@dataclass
class FigureEvalMetrics:
    """Quantitative accuracy and diagnostic metrics for one evaluated external figure."""

    figure_id: str
    source_image: str
    mode: str                                 # "auto" or "saved_pred"
    source_kind: str = "unknown"
    gt_n_arms: int = 0
    pred_n_arms: int = 0
    arm_count_exact: bool = False
    x_residual_px: Optional[float] = None
    y_residual_px: Optional[float] = None
    needs_review: bool = False
    direct_landmark_mae: Optional[float] = None
    ipd_landmark_mae: Optional[float] = None
    direct_median_ae: Optional[float] = None
    ipd_median_ae: Optional[float] = None
    n_init_exact_frac: Optional[float] = None
    ipd_refit_km_mae: Optional[float] = None
    gt_hr: Optional[float] = None
    pred_hr: Optional[float] = None
    log_hr_abs_err: Optional[float] = None
    hr_rel_err_pct: Optional[float] = None
    elapsed_s: float = 0.0
    error: Optional[str] = None
    notes: list[str] = field(default_factory=list)


def _match_gt_to_pred_arms(
    gt_arms: list[dict[str, Any]],
    pred_arms: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Match ground-truth arm records 1-to-1 with predicted arm records via label + landmark similarity."""
    if not gt_arms or not pred_arms:
        return []
    n_g, n_p = len(gt_arms), len(pred_arms)
    score = np.zeros((n_g, n_p), dtype=np.float64)
    for i, ga in enumerate(gt_arms):
        g_lbl = str(ga.get("label", ""))
        g_lms = {float(k): float(v) for k, v in (ga.get("landmarks") or {}).items()}
        for j, pa in enumerate(pred_arms):
            p_lbl = str(pa.get("arm_label", ""))
            t_sim = _text_similarity(g_lbl, p_lbl)
            p_lms = {float(k): float(v) for k, v in (pa.get("landmarks") or {}).items()}
            common = sorted(set(g_lms.keys()) & set(p_lms.keys()))
            if common:
                lm_mae = float(np.mean([abs(g_lms[t] - p_lms[t]) for t in common]))
                v_sim = float(np.exp(-5.0 * lm_mae))
            else:
                v_sim = 0.5
            score[i, j] = 0.60 * t_sim + 0.40 * v_sim
    r_ind, c_ind = linear_sum_assignment(-score)
    return [(gt_arms[int(r)], pred_arms[int(c)]) for r, c in zip(r_ind.tolist(), c_ind.tolist())]


def evaluate_summary_payload(
    fig_spec: dict[str, Any],
    summary: dict[str, Any],
    ipd_df: Optional[pd.DataFrame] = None,
    mode: str = "auto",
    elapsed_s: float = 0.0,
) -> FigureEvalMetrics:
    """Compare one figure's exported ``summary.json`` (+ optional ``ipd.csv``) against ground truth."""
    fig_id = str(fig_spec.get("id", "unknown"))
    img_rel = str(fig_spec.get("image", ""))
    gt_arms: list[dict[str, Any]] = list(fig_spec.get("arms") or [])
    gt_n_arms = int(fig_spec.get("n_arms", len(gt_arms)))

    cal = summary.get("calibration") or {}
    direct_preds: list[dict[str, Any]] = list(summary.get("direct_curve_summaries") or [])
    ipd_preds: list[dict[str, Any]] = list(summary.get("arm_summaries") or [])
    pred_n_arms = len(direct_preds) or len(summary.get("arm_matches") or [])

    m = FigureEvalMetrics(
        figure_id=fig_id,
        source_image=img_rel,
        mode=mode,
        source_kind=str(summary.get("source_kind", "unknown")),
        gt_n_arms=gt_n_arms,
        pred_n_arms=pred_n_arms,
        arm_count_exact=(pred_n_arms == gt_n_arms),
        x_residual_px=float(cal["x_residual_px"]) if "x_residual_px" in cal else None,
        y_residual_px=float(cal["y_residual_px"]) if "y_residual_px" in cal else None,
        needs_review=bool(summary.get("needs_review", False)),
        elapsed_s=float(elapsed_s),
    )

    # 1. Direct digitized curve landmark & median accuracy
    if gt_arms and direct_preds:
        d_norm = [
            {
                "arm_label": dp.get("arm_label", ""),
                "median": dp.get("median"),
                "landmarks": {float(k): float(v) for k, v in (dp.get("landmarks") or {}).items()},
            }
            for dp in direct_preds
        ]
        pairs_d = _match_gt_to_pred_arms(gt_arms, d_norm)
        lm_errs: list[float] = []
        med_errs: list[float] = []
        for ga, pa in pairs_d:
            g_lms = {float(k): float(v) for k, v in (ga.get("landmarks") or {}).items()}
            p_lms = pa["landmarks"]
            for lt, gv in g_lms.items():
                # Match within 1e-3 time tolerance
                match_k = next((pk for pk in p_lms if abs(pk - lt) <= 1e-3), None)
                if match_k is not None:
                    lm_errs.append(abs(float(p_lms[match_k]) - gv))
            if ga.get("median") is not None and pa.get("median") is not None:
                med_errs.append(abs(float(pa["median"]) - float(ga["median"])))
        if lm_errs:
            m.direct_landmark_mae = float(np.mean(lm_errs))
        if med_errs:
            m.direct_median_ae = float(np.mean(med_errs))

    # 2. Reconstructed IPD landmark, median, N, and KM MAE accuracy
    if gt_arms and ipd_preds:
        i_norm = []
        for ip in ipd_preds:
            raw_lms = ip.get("landmarks") or {}
            parsed_lms = {
                float(k): float(v["estimate"] if isinstance(v, dict) else v)
                for k, v in raw_lms.items()
            }
            i_norm.append(
                {
                    "arm_id": ip.get("arm_id"),
                    "arm_label": ip.get("arm_label", ""),
                    "n": ip.get("n"),
                    "median": ip.get("median"),
                    "landmarks": parsed_lms,
                }
            )
        pairs_i = _match_gt_to_pred_arms(gt_arms, i_norm)
        ipd_lm_errs: list[float] = []
        ipd_med_errs: list[float] = []
        n_exact_hits: list[float] = []
        for ga, pa in pairs_i:
            g_lms = {float(k): float(v) for k, v in (ga.get("landmarks") or {}).items()}
            p_lms = pa["landmarks"]
            for lt, gv in g_lms.items():
                match_k = next((pk for pk in p_lms if abs(pk - lt) <= 1e-3), None)
                if match_k is not None:
                    ipd_lm_errs.append(abs(float(p_lms[match_k]) - gv))
            if ga.get("median") is not None and pa.get("median") is not None:
                ipd_med_errs.append(abs(float(pa["median"]) - float(ga["median"])))
            if ga.get("n") is not None and pa.get("n") is not None:
                n_exact_hits.append(1.0 if int(pa["n"]) == int(ga["n"]) else 0.0)
        if ipd_lm_errs:
            m.ipd_landmark_mae = float(np.mean(ipd_lm_errs))
        if ipd_med_errs:
            m.ipd_median_ae = float(np.mean(ipd_med_errs))
        if n_exact_hits:
            m.n_init_exact_frac = float(np.mean(n_exact_hits))

    # 3. Published vs Reconstructed Cox Hazard Ratio (handles ref-arm direction cleanly!)
    gt_hr_raw = fig_spec.get("published_hr")
    if gt_hr_raw is not None:
        gt_hr = float(gt_hr_raw)
        m.gt_hr = gt_hr
        ref_lbl = str(fig_spec.get("ref_arm_label", ""))
        pw_list: list[dict[str, Any]] = list(summary.get("pairwise_comparisons") or [])

        # If ipd_df is available and ref_arm_label is specified, orient HR directly against that ref arm
        pred_hr: Optional[float] = None
        if ipd_df is not None and not ipd_df.empty and ref_lbl:
            arm_labels_in_ipd = ipd_df.groupby("arm_id")["arm_label"].first().to_dict()
            best_ref_id = max(
                arm_labels_in_ipd.keys(),
                key=lambda aid: _text_similarity(ref_lbl, str(arm_labels_in_ipd[aid])),
            )
            if _text_similarity(ref_lbl, str(arm_labels_in_ipd[best_ref_id])) >= 0.40:
                _, comps = compute_study_summary(ipd_df, ref_arm_id=int(best_ref_id))
                if comps and comps[0].cox_converged and np.isfinite(comps[0].hazard_ratio):
                    pred_hr = float(comps[0].hazard_ratio)

        if pred_hr is None and pw_list:
            c0 = pw_list[0]
            hr_raw = float(c0.get("hazard_ratio", float("nan")))
            if np.isfinite(hr_raw) and hr_raw > 0:
                if ref_lbl:
                    sim_ref = _text_similarity(ref_lbl, str(c0.get("ref_arm_label", "")))
                    sim_comp = _text_similarity(ref_lbl, str(c0.get("comp_arm_label", "")))
                    pred_hr = (1.0 / hr_raw) if (sim_comp > sim_ref + 0.15) else hr_raw
                else:
                    pred_hr = hr_raw

        if pred_hr is not None and np.isfinite(pred_hr) and pred_hr > 0 and gt_hr > 0:
            m.pred_hr = pred_hr
            m.log_hr_abs_err = abs(math.log(pred_hr) - math.log(gt_hr))
            m.hr_rel_err_pct = 100.0 * abs(pred_hr - gt_hr) / gt_hr

    return m


def aggregate_benchmark_metrics(rows: list[FigureEvalMetrics]) -> dict[str, Any]:
    """Compute publication-ready aggregate summary metrics across all evaluated figures."""
    n_tot = len(rows)
    n_ok = sum(1 for r in rows if r.error is None)

    def _mean_opt(vals: list[Optional[float]]) -> Optional[float]:
        clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(clean)) if clean else None

    def _median_opt(vals: list[Optional[float]]) -> Optional[float]:
        clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(np.median(clean)) if clean else None

    return {
        "n_figures": n_tot,
        "n_succeeded": n_ok,
        "arm_count_exact_rate": (sum(1 for r in rows if r.arm_count_exact) / n_tot) if n_tot else 0.0,
        "needs_review_rate": (sum(1 for r in rows if r.needs_review) / n_tot) if n_tot else 0.0,
        "mean_x_residual_px": _mean_opt([r.x_residual_px for r in rows]),
        "mean_y_residual_px": _mean_opt([r.y_residual_px for r in rows]),
        "mean_direct_landmark_mae": _mean_opt([r.direct_landmark_mae for r in rows]),
        "median_direct_landmark_mae": _median_opt([r.direct_landmark_mae for r in rows]),
        "mean_ipd_landmark_mae": _mean_opt([r.ipd_landmark_mae for r in rows]),
        "mean_direct_median_ae": _mean_opt([r.direct_median_ae for r in rows]),
        "mean_ipd_median_ae": _mean_opt([r.ipd_median_ae for r in rows]),
        "mean_n_init_exact_frac": _mean_opt([r.n_init_exact_frac for r in rows]),
        "mean_log_hr_abs_err": _mean_opt([r.log_hr_abs_err for r in rows]),
        "mean_hr_rel_err_pct": _mean_opt([r.hr_rel_err_pct for r in rows]),
        "mean_elapsed_s": _mean_opt([r.elapsed_s for r in rows]),
    }


def render_benchmark_markdown(rows: list[FigureEvalMetrics], agg: dict[str, Any]) -> str:
    """Format aggregate + per-figure benchmark metrics as a clean Markdown table."""
    def _fmt(v: Optional[float], spec: str = ".4f", suffix: str = "") -> str:
        return "—" if v is None or not np.isfinite(v) else f"{v:{spec}}{suffix}"

    lines = [
        "# KMDigitize External Validation Report",
        "",
        "## Aggregate Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Figures evaluated | {agg['n_succeeded']} / {agg['n_figures']} |",
        f"| Exact arm-count match rate | {agg['arm_count_exact_rate'] * 100:.1f}% |",
        f"| Auto `needs_review` rate | {agg['needs_review_rate'] * 100:.1f}% |",
        f"| Mean calibration residual (X / Y) | {_fmt(agg['mean_x_residual_px'], '.2f', ' px')} / {_fmt(agg['mean_y_residual_px'], '.2f', ' px')} |",
        f"| Mean Direct Landmark MAE | {_fmt(agg['mean_direct_landmark_mae'], '.4f')} |",
        f"| Mean IPD Landmark MAE | {_fmt(agg['mean_ipd_landmark_mae'], '.4f')} |",
        f"| Mean Direct Median AE | {_fmt(agg['mean_direct_median_ae'], '.2f')} |",
        f"| Mean IPD Median AE | {_fmt(agg['mean_ipd_median_ae'], '.2f')} |",
        f"| Mean |log(HR) error| / Rel. HR error | {_fmt(agg['mean_log_hr_abs_err'], '.4f')} / {_fmt(agg['mean_hr_rel_err_pct'], '.1f', '%')} |",
        f"| Mean runtime per figure | {_fmt(agg['mean_elapsed_s'], '.2f', ' s')} |",
        "",
        "## Per-Figure Breakdown",
        "",
        "| Figure | Arms (Pred/GT) | Calib X/Y (px) | Direct LM MAE | IPD LM MAE | HR (Pred vs GT) | Review? | Time |",
        "| :--- | :---: | :---: | ---: | ---: | :---: | :---: | ---: |",
    ]
    for r in rows:
        hr_cell = (
            f"{r.pred_hr:.2f} vs {r.gt_hr:.2f} ({r.hr_rel_err_pct:.1f}%)"
            if (r.pred_hr is not None and r.gt_hr is not None and r.hr_rel_err_pct is not None)
            else "—"
        )
        lines.append(
            f"| `{r.figure_id}` | {r.pred_n_arms}/{r.gt_n_arms} | "
            f"{_fmt(r.x_residual_px, '.2f')}/{_fmt(r.y_residual_px, '.2f')} | "
            f"{_fmt(r.direct_landmark_mae, '.4f')} | {_fmt(r.ipd_landmark_mae, '.4f')} | "
            f"{hr_cell} | {'Yes' if r.needs_review else 'No'} | {r.elapsed_s:.1f}s |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark(
    manifest_path: Path,
    out_dir: Path,
    weights_dir: Path = Path("weights"),
    pred_dir: Optional[Path] = None,
    pipeline: Optional[KMDigitizePipeline] = None,
) -> tuple[list[FigureEvalMetrics], dict[str, Any]]:
    """Run (or score pre-saved) benchmark figures listed in ``manifest_path`` and write CSV/JSON/MD reports."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    figures: list[dict[str, Any]] = list(manifest.get("figures") or [])
    base_dir = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe: Optional[KMDigitizePipeline] = pipeline
    if pred_dir is None and pipe is None:
        pipe = KMDigitizePipeline(weights_dir=weights_dir)

    rows: list[FigureEvalMetrics] = []
    for spec in figures:
        fid = str(spec.get("id", "fig"))
        img_path = base_dir / str(spec.get("image", ""))
        # Collect all ground-truth landmark timepoints so predictions are evaluated on exact GT landmarks!
        gt_lms = sorted(
            {
                float(k)
                for arm in (spec.get("arms") or [])
                for k in (arm.get("landmarks") or {}).keys()
            }
        )

        if pred_dir is not None:
            sub = pred_dir / fid
            s_path = sub / "summary.json"
            if not s_path.exists():
                rows.append(FigureEvalMetrics(figure_id=fid, source_image=str(spec.get("image", "")), mode="saved_pred", error=f"Missing {s_path}"))
                continue
            summary = json.loads(s_path.read_text(encoding="utf-8"))
            ipd_path = sub / "ipd.csv"
            ipd_df = pd.read_csv(ipd_path) if ipd_path.exists() else None
            rows.append(evaluate_summary_payload(spec, summary, ipd_df=ipd_df, mode="saved_pred"))
            continue

        assert pipe is not None
        t0 = time.perf_counter()
        try:
            crop_raw = spec.get("crop_box_frac")
            crop_tuple = tuple(float(v) for v in crop_raw) if crop_raw else None
            ct_ov = spec.get("curve_type")
            state = pipe.digitize(
                img_path,
                page_index=int(spec.get("page_index", 0)),
                crop_box_frac=crop_tuple,  # type: ignore[arg-type]
                landmark_times=gt_lms or None,
                curve_type_override=ct_ov if ct_ov in ("survival", "cuminc") else None,
            )
            dt = time.perf_counter() - t0
            fig_out = out_dir / "figures" / fid
            export_outputs(state, fig_out)
            summary = json.loads((fig_out / "summary.json").read_text(encoding="utf-8"))
            metrics = evaluate_summary_payload(spec, summary, ipd_df=state.ipd_constrained, mode="auto", elapsed_s=dt)
            if state.arm_results_constrained:
                metrics.ipd_refit_km_mae = float(np.mean([r.km_mae for r in state.arm_results_constrained]))
            rows.append(metrics)
        except Exception as exc:
            rows.append(
                FigureEvalMetrics(
                    figure_id=fid,
                    source_image=str(spec.get("image", "")),
                    mode="auto",
                    elapsed_s=time.perf_counter() - t0,
                    error=str(exc),
                )
            )

    agg = aggregate_benchmark_metrics(rows)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(out_dir / "benchmark_per_figure.csv", index=False)
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps({"aggregate": agg, "figures": [asdict(r) for r in rows]}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "benchmark_report.md").write_text(render_benchmark_markdown(rows, agg), encoding="utf-8")
    return rows, agg


def write_manifest_template(dest: Path) -> None:
    """Write a starter ``ground_truth.json`` template for assembling a blind external validation set."""
    template = {
        "description": "Blind external real-world KM validation manifest (20-30 unseen published figures).",
        "figures": [
            {
                "id": "example_trial_os",
                "image": "example_trial_os.png",
                "page_index": 0,
                "crop_box_frac": None,
                "curve_type": "survival",
                "n_arms": 2,
                "published_hr": 0.68,
                "ref_arm_label": "Placebo",
                "arms": [
                    {
                        "label": "Active Drug",
                        "n": 240,
                        "median": 24.5,
                        "landmarks": {"12": 0.78, "24": 0.51},
                    },
                    {
                        "label": "Placebo",
                        "n": 238,
                        "median": 17.2,
                        "landmarks": {"12": 0.64, "24": 0.36},
                    },
                ],
            }
        ],
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(template, indent=2), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kmdigitize-eval",
        description="Evaluate KMDigitize (auto or saved HITL exports) against a ground-truth KM validation manifest.",
    )
    parser.add_argument("manifest", nargs="?", type=Path, help="Path to ground_truth.json manifest")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval_benchmark"), help="Report output directory")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="ONNX weights directory")
    parser.add_argument(
        "--pred-dir",
        type=Path,
        default=None,
        help="Optional directory of saved HITL figure exports (<pred_dir>/<figure_id>/summary.json) to score without re-running ML",
    )
    parser.add_argument("--init-template", type=Path, default=None, help="Write a starter ground_truth.json template and exit")
    args = parser.parse_args(argv)

    if args.init_template is not None:
        write_manifest_template(args.init_template)
        print(f"Wrote external validation template -> {args.init_template}")
        return

    if args.manifest is None or not args.manifest.exists():
        raise SystemExit("Provide an existing ground_truth.json manifest (or pass --init-template path.json).")

    rows, agg = run_benchmark(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        weights_dir=args.weights_dir,
        pred_dir=args.pred_dir,
    )
    print(render_benchmark_markdown(rows, agg))
    print(f"Saved CSV/JSON/Markdown reports -> {args.out_dir}")


if __name__ == "__main__":
    main()
