"""Agreement and error metrics for judge scores vs human scores.

Stdlib only. Scores are usually ordinal integers (e.g. 1-5), but most
functions accept any finite numbers. Conventions, stated once:

- ``bias`` is mean(judge - human): positive means the judge is lenient.
- A correlation with a constant input (zero variance) returns 0.0 rather
  than NaN, so reports stay JSON-serializable. That is a reporting
  convention, not a claim that the true correlation is zero.
- Kappa with a single observed class returns 1.0 when agreement is
  perfect and 0.0 otherwise (the chance-agreement denominator is 0).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Hashable, Sequence

Number = float | int


def _check_pair(human: Sequence[Number], judge: Sequence[Number]) -> int:
    if len(human) != len(judge):
        raise ValueError(f"length mismatch: {len(human)} human vs {len(judge)} judge")
    if len(human) == 0:
        raise ValueError("empty input: need at least one scored item")
    for v in list(human) + list(judge):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"scores must be finite numbers, got {v!r}")
    return len(human)


def mean(values: Sequence[Number]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return sum(values) / len(values)


def bias(human: Sequence[Number], judge: Sequence[Number]) -> float:
    """Mean signed error, judge - human. Positive = lenient judge."""
    _check_pair(human, judge)
    return mean([j - h for h, j in zip(human, judge)])


def mae(human: Sequence[Number], judge: Sequence[Number]) -> float:
    _check_pair(human, judge)
    return mean([abs(j - h) for h, j in zip(human, judge)])


def rmse(human: Sequence[Number], judge: Sequence[Number]) -> float:
    _check_pair(human, judge)
    return math.sqrt(mean([(j - h) ** 2 for h, j in zip(human, judge)]))


def exact_agreement(human: Sequence[Number], judge: Sequence[Number]) -> float:
    n = _check_pair(human, judge)
    return sum(1 for h, j in zip(human, judge) if h == j) / n


def adjacent_agreement(
    human: Sequence[Number], judge: Sequence[Number], tolerance: float = 1.0
) -> float:
    """Fraction with |judge - human| <= tolerance (default: within one point)."""
    n = _check_pair(human, judge)
    return sum(1 for h, j in zip(human, judge) if abs(j - h) <= tolerance) / n


def pearson(x: Sequence[Number], y: Sequence[Number]) -> float:
    n = _check_pair(x, y)
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def ranks(values: Sequence[Number]) -> list[float]:
    """Average (fractional) ranks, 1-based; ties share their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1  # mean of ranks i+1 .. j+1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(x: Sequence[Number], y: Sequence[Number]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    _check_pair(x, y)
    return pearson(ranks(x), ranks(y))


def confusion_matrix(
    human: Sequence[Hashable],
    judge: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
) -> tuple[list, list[list[int]]]:
    """Return (labels, matrix) where matrix[i][j] counts human=labels[i],
    judge=labels[j]. Labels default to the sorted union of observed values."""
    if len(human) != len(judge):
        raise ValueError(f"length mismatch: {len(human)} human vs {len(judge)} judge")
    if not human:
        raise ValueError("empty input: need at least one scored item")
    labs = list(labels) if labels is not None else sorted(set(human) | set(judge))
    index = {lab: i for i, lab in enumerate(labs)}
    matrix = [[0] * len(labs) for _ in labs]
    for h, j in zip(human, judge):
        if h not in index or j not in index:
            raise ValueError(f"value outside labels {labs}: human={h!r} judge={j!r}")
        matrix[index[h]][index[j]] += 1
    return labs, matrix


def cohen_kappa(
    human: Sequence[Hashable],
    judge: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
) -> float:
    """Unweighted Cohen's kappa: agreement corrected for chance agreement
    implied by the two marginal distributions."""
    labs, m = confusion_matrix(human, judge, labels)
    n = sum(sum(row) for row in m)
    po = sum(m[i][i] for i in range(len(labs))) / n
    row = [sum(m[i]) / n for i in range(len(labs))]
    col = [sum(m[i][j] for i in range(len(labs))) / n for j in range(len(labs))]
    pe = sum(r * c for r, c in zip(row, col))
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def weighted_kappa(
    human: Sequence[Hashable],
    judge: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
) -> float:
    """Quadratic-weighted Cohen's kappa for ordinal labels.

    Agreement weight between label positions i and j is
    1 - ((i - j) / (k - 1))^2, so a one-point miss on a 1-5 scale keeps
    15/16 of full credit and a 1-vs-5 miss keeps none. Weights use label
    positions, so labels should be equally spaced (true for 1-5 scores).
    """
    labs, m = confusion_matrix(human, judge, labels)
    k = len(labs)
    if k == 1:
        return 1.0
    n = sum(sum(row) for row in m)
    row = [sum(m[i]) / n for i in range(k)]
    col = [sum(m[i][j] for i in range(k)) / n for j in range(k)]
    po = pe = 0.0
    for i in range(k):
        for j in range(k):
            w = 1 - ((i - j) / (k - 1)) ** 2
            po += w * m[i][j] / n
            pe += w * row[i] * col[j]
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def per_class_prf(
    human: Sequence[Hashable],
    judge: Sequence[Hashable],
    labels: Sequence[Hashable] | None = None,
) -> dict:
    """Per-class precision / recall / F1 / support, treating the judge
    score as the prediction and the human score as ground truth.
    Zero-division yields 0.0."""
    labs, m = confusion_matrix(human, judge, labels)
    out = {}
    for i, lab in enumerate(labs):
        tp = m[i][i]
        fp = sum(m[r][i] for r in range(len(labs))) - tp
        fn = sum(m[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[lab] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(m[i]),
            "predicted": tp + fp,
        }
    return out


def calibration_bins(
    correct: Sequence[bool], confidence: Sequence[float], n_bins: int = 10
) -> list[dict]:
    """Equal-width confidence bins over [0, 1]. Each bin reports count,
    mean confidence, and empirical accuracy (None when empty)."""
    if len(correct) != len(confidence):
        raise ValueError("length mismatch between correct and confidence")
    if not correct:
        raise ValueError("empty input")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    bins = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [
            i
            for i, c in enumerate(confidence)
            if lo <= c < hi or (b == n_bins - 1 and c == 1.0)
        ]
        for c in confidence:
            if not (0.0 <= c <= 1.0):
                raise ValueError(f"confidence outside [0, 1]: {c!r}")
        bins.append(
            {
                "lo": lo,
                "hi": hi,
                "count": len(idx),
                "mean_confidence": mean([confidence[i] for i in idx]) if idx else None,
                "accuracy": mean([1.0 if correct[i] else 0.0 for i in idx]) if idx else None,
            }
        )
    return bins


def expected_calibration_error(
    correct: Sequence[bool], confidence: Sequence[float], n_bins: int = 10
) -> float:
    """ECE: count-weighted mean |accuracy - mean confidence| over bins."""
    bins = calibration_bins(correct, confidence, n_bins)
    n = len(correct)
    return sum(
        b["count"] / n * abs(b["accuracy"] - b["mean_confidence"])
        for b in bins
        if b["count"]
    )


def length_bias(
    human: Sequence[Number], judge: Sequence[Number], length: Sequence[Number]
) -> dict:
    """Does the judge reward length? Correlates length with the signed
    error (judge - human) and with the raw judge score. The error
    correlation is the bias signal; the score correlation alone could
    just mean longer answers really are better."""
    _check_pair(human, judge)
    if len(length) != len(human):
        raise ValueError("length mismatch between scores and length")
    errors = [j - h for h, j in zip(human, judge)]
    return {
        "corr_length_error": pearson(length, errors),
        "corr_length_score": pearson(length, judge),
        "corr_length_human": pearson(length, human),
    }


def position_bias(
    human: Sequence[Number], judge: Sequence[Number], position: Sequence[Hashable]
) -> dict:
    """Mean signed error grouped by presentation position (e.g. first vs
    second answer in a pairwise setup), plus the largest gap between
    groups. Groups with no items do not appear."""
    _check_pair(human, judge)
    if len(position) != len(human):
        raise ValueError("length mismatch between scores and position")
    groups: dict[Hashable, list[float]] = {}
    for h, j, p in zip(human, judge, position):
        groups.setdefault(p, []).append(j - h)
    by_position = {
        p: {"n": len(errs), "mean_bias": mean(errs), "mae": mean([abs(e) for e in errs])}
        for p, errs in sorted(groups.items(), key=lambda kv: str(kv[0]))
    }
    biases = [v["mean_bias"] for v in by_position.values()]
    return {
        "by_position": by_position,
        "max_bias_gap": (max(biases) - min(biases)) if len(biases) > 1 else 0.0,
    }


def score_distribution(values: Sequence[Hashable]) -> dict:
    counts = Counter(values)
    return {k: counts[k] for k in sorted(counts, key=str)}
