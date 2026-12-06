"""Modularized digitization pipeline stages for KMDigitize."""

from __future__ import annotations

from kmdigitize.stages.arm_matching import match_arms_to_risk_table
from kmdigitize.stages.export import export_outputs, render_qc_overlay
from kmdigitize.stages.stage2_axes_rt import read_risk_table_cells, run_stage2
from kmdigitize.stages.stage3_curves import decode_stage3_output, run_stage3
from kmdigitize.stages.stage4_ipd import recompute_summaries_only, refresh_needs_review, run_stage4
from kmdigitize.stages.state import (
    ArmMatchInfo,
    DigitizationState,
    DirectCurveSummary,
    ExtractedArm,
    compute_direct_curve_summary,
    extract_n_from_label,
)

__all__ = [
    "ArmMatchInfo",
    "DigitizationState",
    "DirectCurveSummary",
    "ExtractedArm",
    "compute_direct_curve_summary",
    "decode_stage3_output",
    "export_outputs",
    "extract_n_from_label",
    "match_arms_to_risk_table",
    "read_risk_table_cells",
    "recompute_summaries_only",
    "refresh_needs_review",
    "render_qc_overlay",
    "run_stage2",
    "run_stage3",
    "run_stage4",
]
