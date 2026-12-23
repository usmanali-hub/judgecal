"""judgecal: calibrate LLM-judge scores against human scores.

Agreement metrics (Cohen's kappa, quadratic-weighted kappa, Spearman,
bias, ECE, length/position bias), calibration methods fitted on a train
split and read held out (identity baseline, linear, PAVA isotonic,
pass/fail threshold tuning), and a seeded synthetic dataset with
simulated judges for demonstration. Stdlib only; no real LLM calls.
"""

from .calibrate import (
    IdentityCalibrator,
    IsotonicCalibrator,
    LinearCalibrator,
    pass_fail_metrics,
    pava,
    tune_threshold,
)
from .data import JUDGES, generate_dataset, judge_records, stratified_split
from .metrics import (
    adjacent_agreement,
    bias,
    calibration_bins,
    cohen_kappa,
    confusion_matrix,
    exact_agreement,
    expected_calibration_error,
    length_bias,
    mae,
    pearson,
    per_class_prf,
    position_bias,
    rmse,
    spearman,
    weighted_kappa,
)
from .report import calibration_experiment, evaluate, load_records, render_markdown

__version__ = "0.1.0"

__all__ = [
    "IdentityCalibrator", "IsotonicCalibrator", "LinearCalibrator",
    "pass_fail_metrics", "pava", "tune_threshold",
    "JUDGES", "generate_dataset", "judge_records", "stratified_split",
    "adjacent_agreement", "bias", "calibration_bins", "cohen_kappa",
    "confusion_matrix", "exact_agreement", "expected_calibration_error",
    "length_bias", "mae", "pearson", "per_class_prf", "position_bias",
    "rmse", "spearman", "weighted_kappa",
    "calibration_experiment", "evaluate", "load_records", "render_markdown",
]
