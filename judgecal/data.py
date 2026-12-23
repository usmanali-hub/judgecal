"""Seeded synthetic dataset with simulated judges. No real LLM calls.

Generating process (all parameters below, nothing hidden):

- Each item has a latent quality ~ Normal(3.0, 1.0), clipped to [1, 5].
- Human score = round(clip(latent + Normal(0, 0.45))). Humans are noisy
  raters of the latent quality, not oracles.
- Answer length (tokens) ~ log-normal, median 220, independent of
  quality by construction, so any length/error correlation a judge
  shows is that judge's bias, not a quality confound.
- Presentation position is a fair coin (0 = shown first, 1 = second),
  also independent of quality.
- Simulated judges, each rounding a noisy continuous score to 1-5:
  - ``well_calibrated``: latent + Normal(0, 0.55).
  - ``lenient``: 3.6 + 0.55 * (latent - 3) + Normal(0, 0.50) — a
    positive offset with a compressed range, the classic lenient judge.
  - ``verbose_biased``: latent + 0.9 * z(log length) + Normal(0, 0.50).
  - ``random``: uniform integer 1-5, the no-skill baseline.
- Confidence is simulated, not elicited: for the three signal judges it
  rises with score extremity, 0.62 + 0.14 * |score - 3| / 2 plus small
  noise, clipped to [0.5, 0.98]; the random judge reports uniform
  confidence in [0.5, 0.95]. Real judge confidence behaves worse and
  differently; ECE numbers here only exercise the machinery.

Everything is deterministic given the seed (``random.Random(seed)``).
"""

from __future__ import annotations

import math
import random
from typing import Sequence

JUDGES = ("well_calibrated", "lenient", "verbose_biased", "random")
DEFAULT_SEED = 20261223
DEFAULT_N = 600


def _clip_round(x: float, lo: int = 1, hi: int = 5) -> int:
    return max(lo, min(hi, round(x)))


def generate_dataset(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> list[dict]:
    """Return n items: {id, human, length, position, judges: {name:
    {score, confidence}}}."""
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = random.Random(seed)
    items = []
    for i in range(n):
        latent = max(1.0, min(5.0, rng.gauss(3.0, 1.0)))
        human = _clip_round(latent + rng.gauss(0, 0.45))
        log_length = rng.gauss(math.log(220), 0.55)
        length = max(20, round(math.exp(log_length)))
        z_length = (log_length - math.log(220)) / 0.55
        position = rng.randint(0, 1)
        raw = {
            "well_calibrated": latent + rng.gauss(0, 0.55),
            "lenient": 3.6 + 0.55 * (latent - 3.0) + rng.gauss(0, 0.50),
            "verbose_biased": latent + 0.9 * z_length + rng.gauss(0, 0.50),
        }
        judges = {}
        for name, value in raw.items():
            score = _clip_round(value)
            confidence = 0.62 + 0.14 * abs(score - 3) / 2 + rng.gauss(0, 0.04)
            judges[name] = {
                "score": score,
                "confidence": max(0.5, min(0.98, confidence)),
            }
        judges["random"] = {
            "score": rng.randint(1, 5),
            "confidence": rng.uniform(0.5, 0.95),
        }
        items.append(
            {
                "id": i,
                "human": human,
                "length": length,
                "position": position,
                "judges": judges,
            }
        )
    return items


def judge_records(items: Sequence[dict], judge: str) -> list[dict]:
    """Flatten items into per-judge records for the report layer:
    {id, human, judge, confidence, length, position}."""
    if judge not in JUDGES:
        raise ValueError(f"unknown judge {judge!r}; expected one of {JUDGES}")
    return [
        {
            "id": item["id"],
            "human": item["human"],
            "judge": item["judges"][judge]["score"],
            "confidence": item["judges"][judge]["confidence"],
            "length": item["length"],
            "position": item["position"],
        }
        for item in items
    ]


def stratified_split(
    records: Sequence[dict],
    test_fraction: float = 0.5,
    seed: int = DEFAULT_SEED,
    key: str = "human",
) -> tuple[list[dict], list[dict]]:
    """Deterministic split stratified on ``key`` (human score), so train
    and test carry similar label mixes. Returns (train, test) with
    disjoint record ids when records have ids. Calibration must be
    fitted on train and read on test; nothing here leaks test labels
    into fitting because the split happens before any fitting."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    if len(records) < 2:
        raise ValueError("need at least 2 records to split")
    rng = random.Random(seed)
    groups: dict = {}
    for rec in records:
        groups.setdefault(rec[key], []).append(rec)
    train, test = [], []
    for label in sorted(groups, key=str):
        group = list(groups[label])
        rng.shuffle(group)
        n_test = round(len(group) * test_fraction)
        if len(group) > 1:
            n_test = max(1, min(len(group) - 1, n_test))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
