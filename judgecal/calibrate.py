"""Calibration methods: map raw judge scores toward human scores.

Every calibrator is fitted on a training split only (``fit(judge, human)``)
and then applied to held-out scores (``predict`` / ``predict_many``).
Fitting and evaluating on the same items would flatter every method,
isotonic regression most of all, so the report layer enforces a split.

- ``IdentityCalibrator``: raw scores, the uncalibrated baseline.
- ``LinearCalibrator``: least-squares human ~ a + b * judge. Fixes a
  constant leniency offset and range compression; assumes the fix is a
  straight line.
- ``IsotonicCalibrator``: monotone non-decreasing step/linear mapping
  fitted with the pool-adjacent-violators algorithm (PAVA), implemented
  here. More flexible, easier to overfit on small training sets.
- ``tune_threshold``: pick a pass/fail cut on the judge score that
  maximises F1 against human pass/fail on the training split.
"""

from __future__ import annotations

from typing import Sequence

from .metrics import mean


def _check_fit(judge: Sequence[float], human: Sequence[float]) -> None:
    if len(judge) != len(human):
        raise ValueError(f"length mismatch: {len(judge)} judge vs {len(human)} human")
    if not judge:
        raise ValueError("cannot fit on empty data")


class IdentityCalibrator:
    name = "identity (raw)"

    def fit(self, judge: Sequence[float], human: Sequence[float]) -> "IdentityCalibrator":
        _check_fit(judge, human)
        return self

    def predict(self, score: float) -> float:
        return float(score)

    def predict_many(self, scores: Sequence[float]) -> list[float]:
        return [self.predict(s) for s in scores]


class LinearCalibrator:
    name = "linear"

    def __init__(self) -> None:
        self.intercept: float | None = None
        self.slope: float | None = None

    def fit(self, judge: Sequence[float], human: Sequence[float]) -> "LinearCalibrator":
        _check_fit(judge, human)
        mx, my = mean(judge), mean(human)
        sxx = sum((x - mx) ** 2 for x in judge)
        if sxx == 0:
            # Judge never varies: best constant prediction is the human mean.
            self.slope = 0.0
            self.intercept = my
        else:
            self.slope = sum((x - mx) * (y - my) for x, y in zip(judge, human)) / sxx
            self.intercept = my - self.slope * mx
        return self

    def predict(self, score: float) -> float:
        if self.intercept is None or self.slope is None:
            raise RuntimeError("LinearCalibrator.predict called before fit")
        return self.intercept + self.slope * score

    def predict_many(self, scores: Sequence[float]) -> list[float]:
        return [self.predict(s) for s in scores]


def pava(values: Sequence[float], weights: Sequence[float] | None = None) -> list[float]:
    """Pool-adjacent-violators algorithm: the weighted least-squares
    non-decreasing sequence closest to ``values``.

    Example: pava([1, 3, 2, 4]) == [1, 2.5, 2.5, 4] because 3 > 2
    violates monotonicity, so the pair is pooled to its mean.
    """
    if not values:
        raise ValueError("pava of empty sequence")
    w = list(weights) if weights is not None else [1.0] * len(values)
    if len(w) != len(values):
        raise ValueError("length mismatch between values and weights")
    if any(x <= 0 for x in w):
        raise ValueError("weights must be positive")
    # Each block: [weighted sum, total weight, count]
    blocks: list[list[float]] = []
    for v, wi in zip(values, w):
        blocks.append([v * wi, wi, 1])
        while len(blocks) >= 2:
            prev, cur = blocks[-2], blocks[-1]
            if prev[0] / prev[1] <= cur[0] / cur[1]:
                break
            blocks[-2:] = [[prev[0] + cur[0], prev[1] + cur[1], prev[2] + cur[2]]]
    out: list[float] = []
    for total, weight, count in blocks:
        out.extend([total / weight] * int(count))
    return out


class IsotonicCalibrator:
    """Monotone mapping fitted by PAVA on per-score human means.

    Judge scores are grouped (weighted by count), group means are made
    non-decreasing with PAVA, and prediction linearly interpolates
    between fitted points, clamping outside the fitted range. The
    interpolation keeps the mapping monotone while avoiding a pure
    step function for scores between observed values.
    """

    name = "isotonic (PAVA)"

    def __init__(self) -> None:
        self.xs: list[float] = []
        self.ys: list[float] = []

    def fit(self, judge: Sequence[float], human: Sequence[float]) -> "IsotonicCalibrator":
        _check_fit(judge, human)
        groups: dict[float, list[float]] = {}
        for x, y in zip(judge, human):
            groups.setdefault(float(x), []).append(float(y))
        self.xs = sorted(groups)
        means = [mean(groups[x]) for x in self.xs]
        weights = [float(len(groups[x])) for x in self.xs]
        self.ys = pava(means, weights)
        return self

    def predict(self, score: float) -> float:
        if not self.xs:
            raise RuntimeError("IsotonicCalibrator.predict called before fit")
        x = float(score)
        if x <= self.xs[0]:
            return self.ys[0]
        if x >= self.xs[-1]:
            return self.ys[-1]
        for i in range(1, len(self.xs)):
            if x <= self.xs[i]:
                x0, x1, y0, y1 = self.xs[i - 1], self.xs[i], self.ys[i - 1], self.ys[i]
                if x1 == x0:
                    return y1
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return self.ys[-1]  # unreachable given the clamps above

    def predict_many(self, scores: Sequence[float]) -> list[float]:
        return [self.predict(s) for s in scores]


def pass_fail_metrics(
    human: Sequence[float], judge: Sequence[float], pass_at: float, threshold: float
) -> dict:
    """Pass = human >= pass_at; predicted pass = judge >= threshold."""
    _check_fit(judge, human)
    tp = fp = fn = tn = 0
    for h, j in zip(human, judge):
        actual, predicted = h >= pass_at, j >= threshold
        if actual and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "pass_at": pass_at,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / (tp + fp + fn + tn),
    }


def tune_threshold(
    judge: Sequence[float], human: Sequence[float], pass_at: float = 4.0
) -> dict:
    """Choose the judge-score threshold maximising pass/fail F1 on the
    given (training) data. Candidates are midpoints between distinct
    judge scores, plus one below the minimum and one above the maximum
    (predict-all-pass / predict-none-pass). Ties break toward the
    threshold closest to ``pass_at``, the naive default."""
    _check_fit(judge, human)
    distinct = sorted(set(float(j) for j in judge))
    candidates = [distinct[0] - 0.5]
    candidates += [(a + b) / 2 for a, b in zip(distinct, distinct[1:])]
    candidates.append(distinct[-1] + 0.5)
    best = None
    for t in candidates:
        m = pass_fail_metrics(human, judge, pass_at, t)
        key = (m["f1"], -abs(t - pass_at))
        if best is None or key > best[0]:
            best = (key, m)
    return best[1]
