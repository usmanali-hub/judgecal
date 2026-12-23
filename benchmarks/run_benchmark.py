"""Benchmark: four simulated judges on the seeded synthetic dataset.

Writes benchmarks/results.json and prints the tables the README quotes.
All data is synthetic and all judges are simulated (see judgecal/data.py
for the generating process); no real LLM is called. The random judge is
the no-skill baseline and raw (identity) scores are the uncalibrated
baseline for every calibration number.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from judgecal.data import DEFAULT_N, DEFAULT_SEED, JUDGES, generate_dataset, judge_records
from judgecal.report import calibration_experiment, evaluate


def _round(obj):
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v) for v in obj]
    return obj


def main() -> int:
    items = generate_dataset(n=DEFAULT_N, seed=DEFAULT_SEED)
    results = {
        "synthetic": True,
        "note": (
            "Seeded synthetic items, simulated judges, no real LLM calls. "
            "Baselines: random judge (no skill) and identity/raw scores "
            "(uncalibrated). Calibration fitted on train half, read on "
            "held-out test half."
        ),
        "n_items": DEFAULT_N,
        "seed": DEFAULT_SEED,
        "judges": {},
    }
    for name in JUDGES:
        records = judge_records(items, name)
        # Latency: full evaluate() over all records, 20 repeats after warmup.
        evaluate(records)
        start = time.process_time()
        repeats = 20
        for _ in range(repeats):
            evaluate(records)
        elapsed = time.process_time() - start
        entry = evaluate(records)
        entry["calibration"] = calibration_experiment(records)
        entry["latency"] = {
            "evaluate_ms_per_item": elapsed / repeats / len(records) * 1000,
            "repeats": repeats,
            "items_per_evaluate": len(records),
        }
        results["judges"][name] = _round(entry)

    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"Synthetic n={DEFAULT_N}, seed={DEFAULT_SEED} (simulated judges, no LLM calls)")
    print()
    print("| Judge | Bias | MAE | Exact | Adjacent | Kappa | QWK | Spearman | ECE | corr(len,err) | ms/item |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in JUDGES:
        e = results["judges"][name]
        print(
            f"| {name} | {e['bias']:.4f} | {e['mae']:.4f} | {e['exact_agreement']:.4f} | "
            f"{e['adjacent_agreement']:.4f} | {e['cohen_kappa']:.4f} | "
            f"{e['quadratic_weighted_kappa']:.4f} | {e['spearman']:.4f} | "
            f"{e['confidence']['ece_10_bins']:.4f} | "
            f"{e['length_bias']['corr_length_error']:.4f} | "
            f"{e['latency']['evaluate_ms_per_item']:.4f} |"
        )
    print()
    first_cal = results["judges"][JUDGES[0]]["calibration"]
    print(
        f"Calibration held out (train {first_cal['n_train']} / test {first_cal['n_test']}): "
        "MAE and rounded kappa, raw vs linear vs isotonic"
    )
    print()
    print("| Judge | Raw MAE | Linear MAE | Isotonic MAE | Raw kappa | Linear kappa | Isotonic kappa | Pass F1 default | Pass F1 tuned |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in JUDGES:
        cal = results["judges"][name]["calibration"]
        meth = cal["methods_held_out"]
        raw, lin, iso = meth["identity (raw)"], meth["linear"], meth["isotonic (PAVA)"]
        thr = cal["threshold"]
        print(
            f"| {name} | {raw['mae']:.4f} | {lin['mae']:.4f} | {iso['mae']:.4f} | "
            f"{raw['cohen_kappa_rounded']:.4f} | {lin['cohen_kappa_rounded']:.4f} | "
            f"{iso['cohen_kappa_rounded']:.4f} | {thr['held_out_default']['f1']:.4f} | "
            f"{thr['held_out_tuned']['f1']:.4f} |"
        )
    print()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
