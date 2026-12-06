"""Regression tests for Sprint C expanded synthetic dataset archetypes and Stage 1/3 pipeline compatibility."""

from __future__ import annotations

import tarfile
from pathlib import Path

import numpy as np

from kmdigitize.data_gen.py_generator.render_km import generate_python_sample
from kmdigitize.data_gen.py_generator.styles import SPRINT_C_ARCHETYPES
from kmdigitize.data_gen.sharding import ShardedSampleIndex, write_sample_to_tar
from kmdigitize.ml.stage1_layout.dataset import export_yolo_dataset
from kmdigitize.ml.stage3_curves.dataset import KMCurveDataset
from kmdigitize.schema import validate_sample_bundle


def test_all_six_sprint_c_archetypes_validate_cleanly(tmp_path: Path) -> None:
    """Every Sprint C archetype renders valid bundles, exact tick/panel geometry, and non-empty arm masks."""
    for idx, arch in enumerate(SPRINT_C_ARCHETYPES):
        rng = np.random.default_rng(1000 + idx)
        sid = f"sc_{arch}"
        img, meta, arm_masks, censor_kps, nuis = generate_python_sample(
            sample_id=sid,
            rng=rng,
            out_dir=tmp_path,
            hard_case=True,
            try_pdf_roundtrip=False,
            profile="sprint_c",
            force_archetype=arch,
        )
        errs = validate_sample_bundle(tmp_path / sid)
        assert errs == [], f"Validation errors for {arch}: {errs}"
        assert img.size == (meta.image_width, meta.image_height)
        assert arm_masks.shape == (len(meta.arms), meta.image_height, meta.image_width)
        assert nuis.shape == (meta.image_height, meta.image_width)
        assert f"sprint_c_{arch}" in meta.difficulty_tags
        for k in range(len(meta.arms)):
            assert int(arm_masks[k].sum()) > 20, f"Arm {k} mask unexpectedly empty in {arch}"


def test_sprint_c_archetype_specific_properties() -> None:
    """Verify each Sprint C archetype exercises its targeted real-world failure mode cleanly."""
    # 1. Spineless ggplot2 / BMJ
    rng = np.random.default_rng(2001)
    _, meta_sp, _, _, _ = generate_python_sample(
        "sc_sp", rng, hard_case=True, try_pdf_roundtrip=False, profile="sprint_c", force_archetype="spineless_ggplot"
    )
    assert any(t.startswith("spineless_") for t in meta_sp.difficulty_tags)
    assert len(meta_sp.x_ticks) >= 2 and len(meta_sp.y_ticks) >= 2

    # 2. Heavy translucent / hatched CI ribbons populate nuisance_mask
    rng = np.random.default_rng(2002)
    _, meta_ci, arm_ci, _, nuis_ci = generate_python_sample(
        "sc_ci", rng, hard_case=True, try_pdf_roundtrip=False, profile="sprint_c", force_archetype="heavy_hatched_ci"
    )
    assert meta_ci.has_ci is True
    assert meta_ci.ci_style in ("ribbon_heavy", "ribbon_hatched", "ribbon_outlined", "step_tight")
    assert int(nuis_ci.sum()) > 100
    assert int(arm_ci.sum()) > 50

    # 3. Vintage 1990s monochrome scan
    rng = np.random.default_rng(2003)
    _, meta_v, _, _, _ = generate_python_sample(
        "sc_vin", rng, hard_case=True, try_pdf_roundtrip=False, profile="sprint_c", force_archetype="vintage_scan"
    )
    assert "vintage_1990s_scan" in meta_v.difficulty_tags
    assert meta_v.degradation.jpeg_quality is not None and meta_v.degradation.jpeg_quality <= 64

    # 4. In-panel negative distractors land in nuisance_mask + inset_boxes (not arm_masks)
    saw_table_or_banner = False
    for s in range(6):
        rng = np.random.default_rng(2100 + s)
        _, meta_d, arm_d, _, nuis_d = generate_python_sample(
            f"sc_d_{s}", rng, hard_case=True, try_pdf_roundtrip=False, profile="sprint_c", force_archetype="in_panel_distractors"
        )
        if ("in_panel_summary_table" in meta_d.difficulty_tags) or ("colored_top_banner" in meta_d.difficulty_tags):
            saw_table_or_banner = True
            assert int(nuis_d.sum()) > 200, "In-panel distractor must populate nuisance_mask"
            assert len(meta_d.layout.inset_boxes) >= 1
            # Verify arm_masks remain lean 1D-curve strokes (not filled table rectangles!)
            panel = meta_d.layout.plot_panel
            panel_area = max(1.0, panel.width * panel.height)
            for k in range(len(meta_d.arms)):
                assert float(arm_d[k].sum()) / panel_area < 0.08
    assert saw_table_or_banner

    # 5. Hard risk tables: dense sub-tick RT and space-grouped EHR mega-cohorts
    saw_dense = False
    saw_space_ehr = False
    for s in range(14):
        rng = np.random.default_rng(2200 + s)
        _, meta_rt, _, _, _ = generate_python_sample(
            f"sc_rt_{s}", rng, hard_case=True, try_pdf_roundtrip=False, profile="sprint_c", force_archetype="hard_risk_table"
        )
        assert meta_rt.risk_table.present is True
        assert meta_rt.layout.risk_table_box is not None
        if len(meta_rt.risk_table.timepoints) > len(meta_rt.x_ticks):
            saw_dense = True
        if any(" " in txt for row in meta_rt.risk_table.rows for txt in row.cell_texts):
            saw_space_ehr = True
        if saw_dense and saw_space_ehr:
            break
    assert saw_dense, "Expected dense sub-tick risk table among hard_risk_table samples"
    assert saw_space_ehr, "Expected space-grouped EHR counts among hard_risk_table samples"

    # 6. Nelson-Aalen Cumulative Hazard (H(t) > 1.0) & Stata leading-dot Y-ticks
    saw_cumhaz = False
    saw_stata_dot = False
    for s in range(12):
        rng = np.random.default_rng(2300 + s)
        _, meta_ch, _, _, _ = generate_python_sample(
            f"sc_ch_{s}", rng, hard_case=True, try_pdf_roundtrip=False, profile="sprint_c", force_archetype="cumhaz_stata"
        )
        if "cumhaz_gt1" in meta_ch.difficulty_tags:
            saw_cumhaz = True
            assert meta_ch.curve_type == "cuminc"
            assert meta_ch.y_limits[1] > 1.05
            assert any(t.value > 1.0 for t in meta_ch.y_ticks)
        if "stata_leading_dot_y" in meta_ch.difficulty_tags:
            saw_stata_dot = True
            assert any(t.label.startswith(".") for t in meta_ch.y_ticks)
        if saw_cumhaz and saw_stata_dot:
            break
    assert saw_cumhaz, "Expected Nelson-Aalen cumulative hazard (y_max > 1.0) among cumhaz_stata samples"
    assert saw_stata_dot, "Expected Stata leading-dot Y-ticks among cumhaz_stata samples"


def test_sprint_c_tar_shard_stage1_and_stage3_loaders(tmp_path: Path) -> None:
    """Sprint C .tar shards integrate cleanly into Stage 1 YOLO export and Stage 3 KMCurveDataset."""
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True)
    shard_tar = shard_dir / "sprint_c_test.tar"

    with tarfile.open(shard_tar, "w") as tf:
        for i, arch in enumerate(SPRINT_C_ARCHETYPES):
            rng = np.random.default_rng(3000 + i)
            sid = f"sc_{i:04d}_{arch}"
            img, meta, arm_masks, censor_kps, nuis = generate_python_sample(
                sample_id=sid,
                rng=rng,
                out_dir=None,
                hard_case=True,
                try_pdf_roundtrip=False,
                profile="sprint_c",
                force_archetype=arch,
            )
            write_sample_to_tar(tf, sid, img, meta, arm_masks, censor_kps, nuis)

    # Stage 1 YOLO export
    yolo_out = tmp_path / "yolo"
    yaml_path = export_yolo_dataset(shard_dir, yolo_out, val_fraction=0.2, seed=42)
    assert yaml_path.exists()
    lbl_files = list((yolo_out / "labels").rglob("*.txt"))
    assert len(lbl_files) == len(SPRINT_C_ARCHETYPES)
    for lf in lbl_files:
        lines = [ln.strip() for ln in lf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 5
        for ln in lines:
            parts = ln.split()
            assert len(parts) == 5
            cid = int(parts[0])
            vals = [float(v) for v in parts[1:]]
            assert 0 <= cid <= 8
            assert all(0.0 <= v <= 1.0 for v in vals)

    # Stage 3 KMCurveDataset across all 3 eval modes
    idx = ShardedSampleIndex(shard_dir)
    assert len(idx) == len(SPRINT_C_ARCHETYPES)
    for mode in ("swatch_only", "seed_only", "pass1"):
        ds = KMCurveDataset(idx, img_width=256, img_height=128, is_train=False, eval_mode=mode)  # type: ignore[arg-type]
        item = ds[0]
        assert item["panel_input"].shape == (4, 128, 256)
        assert item["arm_mask"].shape == (1, 128, 256)
        assert item["nuisance_mask"].shape == (1, 128, 256)
        assert item["y_col"].shape == (256,)
        assert np.isfinite(item["panel_input"]).all()
    idx.close()
