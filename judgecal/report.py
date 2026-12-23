"""Evaluate judge records and render reports.

A record is a dict with required numeric ``human`` and ``judge`` scores
and optional ``confidence`` (0-1), ``length``, and ``position``.
Optional checks (ECE, length bias, position bias) appear only when
every record carries the field they need.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from . import metrics as m
from .calibrate import (
    IdentityCalibrator,
    IsotonicCalibrator,
    LinearCalibrator,
    pass_fail_metrics,
    tune_threshold,
)
from .data import stratified_split


def _columns(records: Sequence[dict]) -> tuple[list, list]:
    if not records:
        raise ValueError("no records to evaluate")
    for i, rec in enumerate(records):
        if "human" not in rec or "judge" not in rec:
            raise ValueError(f"record {i} missing 'human' or 'judge': {rec!r}")
    return [r["human"] for r in records], [r["judge"] for r in records]


def evaluate(records: Sequence[dict], labels: Sequence | None = None) -> dict:
    """Full agreement report for one judge against human scores."""
    human, judge = _columns(records)
    labs, matrix = m.confusion_matrix(human, judge, labels)
    report = {
        "n": len(records),
        "labels": labs,
        "human_mean": m.mean(human),
        "judge_mean": m.mean(judge),
        "bias": m.bias(human, judge),
        "mae": m.mae(human, judge),
        "rmse": m.rmse(human, judge),
        "exact_agreement": m.exact_agreement(human, judge),
        "adjacent_agreement": m.adjacent_agreement(human, judge),
        "cohen_kappa": m.cohen_kappa(human, judge, labs),
        "quadratic_weighted_kappa": m.weighted_kappa(human, judge, labs),
        "spearman": m.spearman(human, judge),
        "pearson": m.pearson(human, judge),
        "confusion_matrix": matrix,
        "per_class": {
            str(k): v for k, v in m.per_class_prf(human, judge, labs).items()
        },
        "human_distribution": {str(k): v for k, v in m.score_distribution(human).items()},
        "judge_distribution": {str(k): v for k, v in m.score_distribution(judge).items()},
    }
    if all(r.get("confidence") is not None for r in records):
        correct = [h == j for h, j in zip(human, judge)]
        confidence = [float(r["confidence"]) for r in records]
        report["confidence"] = {
            "mean_confidence": m.mean(confidence),
            "exact_match_rate": m.mean([1.0 if c else 0.0 for c in correct]),
            "ece_10_bins": m.expected_calibration_error(correct, confidence, 10),
            "bins": m.calibration_bins(correct, confidence, 10),
        }
    if all(r.get("length") is not None for r in records):
        report["length_bias"] = m.length_bias(
            human, judge, [float(r["length"]) for r in records]
        )
    if all(r.get("position") is not None for r in records):
        pb = m.position_bias(human, judge, [r["position"] for r in records])
        report["position_bias"] = {
            "by_position": {str(k): v for k, v in pb["by_position"].items()},
            "max_bias_gap": pb["max_bias_gap"],
        }
    return report


def _rounded_metrics(human: Sequence, scores: Sequence[float], lo: float, hi: float) -> dict:
    """Metrics for continuous calibrated scores: error/correlation on the
    continuous values; kappa and agreement on values rounded and clipped
    to the observed human label range, so before/after stays comparable."""
    rounded = [max(lo, min(hi, round(s))) for s in scores]
    return {
        "bias": m.bias(human, scores),
        "mae": m.mae(human, scores),
        "rmse": m.rmse(human, scores),
        "spearman": m.spearman(human, scores),
        "exact_agreement_rounded": m.exact_agreement(human, rounded),
        "cohen_kappa_rounded": m.cohen_kappa(human, rounded),
        "quadratic_weighted_kappa_rounded": m.weighted_kappa(human, rounded),
    }


def calibration_experiment(
    records: Sequence[dict],
    test_fraction: float = 0.5,
    seed: int = 20261223,
    pass_at: float = 4.0,
) -> dict:
    """Fit identity/linear/isotonic calibrators and a pass/fail threshold
    on the train split; report all of them on the held-out test split.
    Identity (raw) is the before picture every method must beat."""
    human_all, _ = _columns(records)
    train, test = stratified_split(records, test_fraction, seed)
    train_j = [r["judge"] for r in train]
    train_h = [r["human"] for r in train]
    test_j = [r["judge"] for r in test]
    test_h = [r["human"] for r in test]
    lo, hi = min(human_all), max(human_all)
    methods = {}
    for calibrator in (IdentityCalibrator(), LinearCalibrator(), IsotonicCalibrator()):
        calibrator.fit(train_j, train_h)
        entry = _rounded_metrics(test_h, calibrator.predict_many(test_j), lo, hi)
        if isinstance(calibrator, LinearCalibrator):
            entry["fitted"] = {"intercept": calibrator.intercept, "slope": calibrator.slope}
        if isinstance(calibrator, IsotonicCalibrator):
            entry["fitted"] = {
                "judge_score": calibrator.xs,
                "mapped_to": calibrator.ys,
            }
        methods[calibrator.name] = entry
    tuned = tune_threshold(train_j, train_h, pass_at)
    return {
        "n_train": len(train),
        "n_test": len(test),
        "pass_at": pass_at,
        "methods_held_out": methods,
        "threshold": {
            "tuned_on_train": tuned,
            "held_out_tuned": pass_fail_metrics(test_h, test_j, pass_at, tuned["threshold"]),
            "held_out_default": pass_fail_metrics(test_h, test_j, pass_at, pass_at),
        },
    }


def load_records(path: str | Path) -> list[dict]:
    """Load CSV or JSONL with human,judge[,confidence,length,position].
    Numeric fields are parsed as float, then int-valued scores are kept
    as int so kappa labels read as 1..5, not 1.0..5.0."""
    path = Path(path)
    suffix = path.suffix.lower()
    rows: list[dict] = []
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    elif suffix in (".jsonl", ".ndjson"):
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        raise ValueError(f"unsupported file type {suffix!r}; use .csv or .jsonl")
    if not rows:
        raise ValueError(f"no records in {path}")
    records = []
    for i, row in enumerate(rows):
        rec: dict = {"id": i}
        for field in ("human", "judge", "confidence", "length"):
            value = row.get(field)
            if value is None or value == "":
                if field in ("human", "judge"):
                    raise ValueError(f"row {i} missing required field {field!r}")
                continue
            number = float(value)
            rec[field] = int(number) if field in ("human", "judge") and number.is_integer() else number
        if row.get("position") not in (None, ""):
            pos = row["position"]
            try:
                pos = int(float(pos))
            except (TypeError, ValueError):
                pass
            rec["position"] = pos
        records.append(rec)
    return records


def _fmt(x) -> str:
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def render_markdown(report: dict, title: str = "Judge calibration report") -> str:
    lines = [
        f"# {title}",
        "",
        f"Items: {report['n']}  |  labels: {report['labels']}",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in (
        "human_mean", "judge_mean", "bias", "mae", "rmse",
        "exact_agreement", "adjacent_agreement", "cohen_kappa",
        "quadratic_weighted_kappa", "spearman", "pearson",
    ):
        lines.append(f"| {key} | {_fmt(report[key])} |")
    lines += ["", "Confusion matrix (rows = human, columns = judge):", ""]
    header = "| human \\ judge | " + " | ".join(str(l) for l in report["labels"]) + " |"
    lines += [header, "|" + "---|" * (len(report["labels"]) + 1)]
    for lab, row in zip(report["labels"], report["confusion_matrix"]):
        lines.append(f"| {lab} | " + " | ".join(str(c) for c in row) + " |")
    lines += [
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for lab, v in report["per_class"].items():
        lines.append(
            f"| {lab} | {v['precision']:.4f} | {v['recall']:.4f} | "
            f"{v['f1']:.4f} | {v['support']} |"
        )
    if "confidence" in report:
        c = report["confidence"]
        lines += [
            "",
            f"Confidence: mean {_fmt(c['mean_confidence'])}, exact-match rate "
            f"{_fmt(c['exact_match_rate'])}, ECE (10 bins) {_fmt(c['ece_10_bins'])}.",
        ]
    if "length_bias" in report:
        lb = report["length_bias"]
        lines += [
            "",
            f"Length bias: corr(length, judge-human) {_fmt(lb['corr_length_error'])}, "
            f"corr(length, judge) {_fmt(lb['corr_length_score'])}, "
            f"corr(length, human) {_fmt(lb['corr_length_human'])}.",
        ]
    if "position_bias" in report:
        pb = report["position_bias"]
        parts = ", ".join(
            f"position {k}: bias {_fmt(v['mean_bias'])} (n={v['n']})"
            for k, v in pb["by_position"].items()
        )
        lines += ["", f"Position bias: {parts}; max gap {_fmt(pb['max_bias_gap'])}."]
    if "calibration" in report:
        cal = report["calibration"]
        lines += [
            "",
            f"## Calibration, held out (train {cal['n_train']}, test {cal['n_test']})",
            "",
            "| Method | Bias | MAE | RMSE | Spearman | Exact (rounded) | Kappa (rounded) | QWK (rounded) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, v in cal["methods_held_out"].items():
            lines.append(
                f"| {name} | {v['bias']:.4f} | {v['mae']:.4f} | {v['rmse']:.4f} | "
                f"{v['spearman']:.4f} | {v['exact_agreement_rounded']:.4f} | "
                f"{v['cohen_kappa_rounded']:.4f} | "
                f"{v['quadratic_weighted_kappa_rounded']:.4f} |"
            )
        t = cal["threshold"]
        lines += [
            "",
            f"Pass/fail (pass = human >= {_fmt(cal['pass_at'])}): tuned threshold "
            f"{_fmt(t['tuned_on_train']['threshold'])} on train; held-out F1 "
            f"{t['held_out_tuned']['f1']:.4f} tuned vs "
            f"{t['held_out_default']['f1']:.4f} at the default threshold.",
        ]
    lines.append("")
    return "\n".join(lines)
