"""Evaluation, Oracle stage-decomposition, and uncertainty calibration harnesses."""

from kmdigitize.ml.eval.oracle_benchmark import (
    CasePrediction,
    OracleCase,
    StageModeReport,
    UncertaintyCalibrationReport,
    evaluate_oracle_decomposition,
    evaluate_uncertainty_calibration,
)

__all__ = [
    "CasePrediction",
    "OracleCase",
    "StageModeReport",
    "UncertaintyCalibrationReport",
    "evaluate_oracle_decomposition",
    "evaluate_uncertainty_calibration",
]
