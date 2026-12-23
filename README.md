# judgecal

LLM judge calibrated against human scores — agreement metrics, bias checks, and held-out calibration (linear, PAVA isotonic, threshold tuning), stdlib-only Python.

Point it at paired human/judge scores and it reports how much the judge actually agrees with humans (Cohen's kappa, quadratic-weighted kappa, Spearman, MAE, bias, confusion matrix, per-class precision/recall/F1), whether its confidence means anything (calibration bins, ECE), whether it rewards length or presentation position, and whether a calibration mapping fitted on a training split improves held-out scores over the raw baseline. The demo data is seeded synthetic with simulated judges; no real LLM is called anywhere in this repo.

## Results

Dataset: 600 synthetic items, seed 20261223, generating process in `judgecal/data.py`. Latent quality ~ Normal(3.0, 1.0) clipped to [1, 5]; human score is the latent quality plus Normal(0, 0.45) noise, rounded (human mean 2.955, distribution 1:47, 2:164, 3:204, 4:139, 5:46). Answer length is log-normal (median 220 tokens) and presentation position is a fair coin, both independent of quality by construction, so any length/position signal is judge bias, not a confound. Four simulated judges: `well_calibrated` (latent + Normal(0, 0.55)), `lenient` (offset +0.6 with range compressed by 0.55x), `verbose_biased` (latent + 0.9 per standard deviation of log length), and `random` (uniform 1-5, the no-skill baseline). Confidence is simulated too (rises with score extremity; uniform for the random judge). Full output in `benchmarks/results.json`; latency is CPU time for a full `evaluate()` per item, 20 repeats after warmup, on the build machine.

| Judge | Bias | MAE | Exact | Adjacent | Kappa | QWK | Spearman | ECE | corr(len,err) | ms/item |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| well_calibrated | 0.0167 | 0.5433 | 0.4900 | 0.9667 | 0.3180 | 0.7356 | 0.7301 | 0.1865 | -0.0214 | 0.0103 |
| lenient | 0.6167 | 0.8267 | 0.3483 | 0.8367 | 0.1222 | 0.4388 | 0.5587 | 0.3218 | 0.0172 | 0.0103 |
| verbose_biased | 0.0917 | 0.7783 | 0.3883 | 0.8483 | 0.2081 | 0.5749 | 0.5877 | 0.2984 | 0.6542 | 0.0102 |
| random | 0.0767 | 1.4700 | 0.1867 | 0.5483 | -0.0166 | -0.0342 | -0.0486 | 0.5414 | -0.0256 | 0.0104 |

Reading the table honestly: the well-calibrated judge looks mediocre on unweighted kappa (0.3180) while agreeing exactly 0.4900 of the time and within one point 0.9667 of the time, with quadratic-weighted kappa 0.7356 and Spearman 0.7301. That gap is the kappa prevalence effect on a concentrated ordinal scale (most human scores are 2-4), and it is why this toolkit reports all four numbers side by side instead of one. The lenient judge's +0.6167 bias is invisible to Spearman-style rank checks alone and obvious in the bias column; the verbose judge's bias looks small (+0.0917) but corr(length, judge-human) = 0.6542 exposes it, against -0.0214 and 0.0172 for the two judges with no length term. Position bias is near zero for the three signal judges (max gap between positions 0.0072) and 0.2159 for the random judge, which is sampling noise, not a position effect. Confidence is overconfident everywhere in this simulation: the well-calibrated judge reports mean confidence 0.6765 against an exact-match rate of 0.4900 (ECE 0.1865), and the random judge reports 0.7280 against 0.1867 (ECE 0.5414).

Calibration, fitted on a stratified train split (299 items) and read on the held-out test split (301 items). Raw (identity) is the uncalibrated baseline in every row. MAE/RMSE/bias are on continuous calibrated scores; kappa is on scores rounded and clipped to 1-5.

| Judge | Raw MAE | Linear MAE | Isotonic MAE | Raw kappa | Linear kappa | Isotonic kappa | Pass F1 default | Pass F1 tuned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| well_calibrated | 0.5349 | 0.5745 | 0.5765 | 0.3238 | 0.2967 | 0.2967 | 0.7216 | 0.7216 |
| lenient | 0.8738 | 0.7445 | 0.7426 | 0.0926 | 0.0991 | 0.0991 | 0.6000 | 0.6000 |
| verbose_biased | 0.7907 | 0.6672 | 0.6845 | 0.1965 | 0.2168 | 0.1587 | 0.6351 | 0.6351 |
| random | 1.3987 | 0.8456 | 0.8301 | 0.0107 | 0.0000 | 0.0000 | 0.3474 | 0.4721 |

Three results worth stating plainly. First, calibration helps where there is systematic error to remove: the lenient judge's held-out bias falls from 0.6744 to 0.0878 (linear) / 0.0877 (isotonic) and MAE from 0.8738 to 0.7445 / 0.7426; the verbose judge's MAE falls from 0.7907 to 0.6672 / 0.6845, though a score-only mapping cannot remove length bias itself, it only shrinks its effect. Second, calibration makes the already-good judge slightly worse on MAE (0.5349 raw vs 0.5745 linear, 0.5765 isotonic) and on rounded kappa (0.3238 vs 0.2967), while improving RMSE (0.7712 raw vs 0.7173 / 0.7149): the fitted mapping shrinks scores toward the conditional mean (linear slope 0.7042), which is the right move for squared error and the wrong one if you need the judge's extremes preserved. Rounded quadratic-weighted kappa drops after calibration for every signal judge (lenient 0.4129 raw to 0.2834 calibrated) for the same shrinkage reason. Third, the random judge's MAE "improves" from 1.3987 to 0.8301 under isotonic calibration because the fitted mapping is the constant 2.9565 for every score — predicting the human mean beats guessing, and kappa correctly stays 0.0000. MAE alone would call that a win; kappa says there is still no judge there.

Pass/fail threshold tuning (pass = human >= 4) gains nothing on the three signal judges: judge scores are integers, so the tuned cut 3.5 classifies identically to the default threshold 4.0, and held-out F1 is unchanged (0.7216, 0.6000, 0.6351). On the random judge, tuning picks predict-everything-passes, lifting F1 from 0.3474 to 0.4721 while accuracy falls from 0.5382 to 0.3090 — F1 tuning on a no-skill judge games the metric. Both are reported because a calibration toolkit that only shows wins is marketing.

## What it does

- **Agreement metrics** (`judgecal/metrics.py`) — bias (mean judge-human), MAE, RMSE, exact and adjacent (±1) agreement, Pearson, Spearman with average ranks for ties, Cohen's kappa, quadratic-weighted kappa, confusion matrix (rows human, columns judge), per-class precision/recall/F1/support.
- **Confidence calibration** — 10 equal-width bins over [0, 1] with count, mean confidence, and empirical exact-match accuracy per bin, plus expected calibration error (ECE).
- **Bias checks** — length bias as corr(length, judge-human) alongside corr(length, judge) and corr(length, human) so a real quality-length relationship is not mistaken for bias; position bias as mean signed error per presentation position with the largest gap.
- **Calibration methods** (`judgecal/calibrate.py`) — identity (raw baseline), least-squares linear mapping, isotonic regression via a hand-written pool-adjacent-violators algorithm (PAVA, weighted, grouped by judge score, linearly interpolated, clamped at the ends), and pass/fail threshold tuning by training F1 with ties broken toward the naive default.
- **Held-out experiment** (`calibration_experiment`) — stratified split on human score, fit on train only, report every method on test, with fitted parameters (linear intercept/slope, isotonic mapping) included so the mapping itself can be inspected.
- **Synthetic demo data** (`judgecal/data.py`) — the seeded generator described above, with the four simulated judges; deterministic given the seed.
- **CLI** — `demo` runs the four-judge synthetic benchmark; `evaluate` reads a CSV/JSONL of `human,judge[,confidence,length,position]` and emits a markdown or JSON report, optionally with the calibration experiment.

## Failure modes

Named plainly, in rough order of how much they limit real-world use:

1. **Synthetic data, simulated judges.** Every number above comes from a known generating process with Gaussian noise. Real LLM judges have structured errors (rubric misreading, self-preference, format sensitivity) that no offset or monotone mapping fixes, and real human labels carry rater disagreement this simulation only approximates with one noise term. The toolkit's metrics transfer; these specific numbers do not.
2. **Kappa prevalence paradox.** Unweighted kappa punishes concentrated label distributions: the good judge above scores 0.3180 despite 0.9667 adjacent agreement. Comparing kappa across datasets with different label mixes, or quoting it without exact/adjacent agreement and QWK, misleads.
3. **Calibration shrinks extremes.** Linear and isotonic mappings predict conditional means, so calibrated scores rarely reach 1 or 5. That improves RMSE and usually MAE when bias exists, but it lowers rounded QWK here and hurts a judge that was already calibrated. If downstream logic thresholds at the extremes, check the rounded metrics, not just MAE.
4. **Isotonic overfits small training sets.** With few training items per judge score, group means are noisy and PAVA faithfully preserves that noise in a monotone shape. The held-out split exposes it, but the fix is more labelled data or the linear mapping, not a cleverer fit. Here isotonic and linear are within 0.018 MAE of each other on every judge; the extra flexibility bought almost nothing because the true distortions are near-linear.
5. **Ordinal scores treated as interval.** MAE, RMSE, Pearson, linear calibration, and quadratic weights all assume the 1-to-2 gap equals the 4-to-5 gap. For rubric scores that is an approximation; Spearman and unweighted kappa do not assume it, which is one more reason to read several metrics together.
6. **ECE depends on binning and on the correctness definition.** ECE here is exact-match accuracy vs confidence in 10 equal-width bins; sparse bins and a different correctness rule (within-one-point) give different values. The bins are reported alongside so the number can be audited.
7. **Threshold F1 can be gamed.** On a weak judge, F1-optimal thresholds degenerate to predict-all-pass (random judge above: F1 0.4721, accuracy 0.3090). Read precision/recall/accuracy next to F1 before adopting a tuned threshold.
8. **Length/position checks are correlational.** corr(length, error) flags association, not causation; in real data length often correlates with genuine quality, which is why corr(length, human) is reported beside it. Position bias needs position recorded at judging time; it cannot be recovered afterwards.

## Design decisions

- **Stdlib only, Python 3.12.** No dependencies for the library; pytest is the only dev dependency. A full evaluation runs at about 0.0103 ms per item above, so the toolkit is never the bottleneck next to judge inference or human labelling.
- **Baselines next to every headline.** The random judge anchors agreement metrics and raw (identity) scores anchor calibration. The two most instructive rows in the results (calibration hurting the good judge, MAE rewarding the random judge) only show up because the baselines are there.
- **Fit on train, read on test, always.** `calibration_experiment` owns the split so callers cannot accidentally fit and evaluate on the same items; the split is stratified on human score and deterministic given the seed, with disjoint ids checked in tests.
- **PAVA implemented, not imported.** Isotonic regression is ~20 lines; writing it keeps the repo dependency-free and makes the monotone-mapping behaviour (grouping, weighting, clamping, interpolation) explicit and testable against known cases.
- **Conventions stated, not hidden.** Bias is judge minus human; zero-variance correlations return 0.0 instead of NaN so reports stay JSON-serializable; single-class kappa returns 1.0 on perfect agreement; calibrated kappa is computed on rounded/clipped scores. Each is documented where it is defined.
- **Optional fields, optional sections.** Confidence, length, and position checks appear only when every record carries the field, so a bare `human,judge` file still produces a complete core report.

## How to run

From the repo root, Python 3.12:

```bash
python3 benchmarks/run_benchmark.py   # prints the tables above, writes benchmarks/results.json
python3 -m pip install pytest        # only test dependency
python3 -m pytest -q                 # 55 tests
python3 -m judgecal demo             # four simulated judges, markdown report
python3 -m judgecal demo --format json
python3 -m judgecal evaluate examples/sample.csv --calibrate
python3 -m judgecal evaluate examples/sample.jsonl --format json
```

`examples/sample.csv` holds 30 records from the simulated lenient judge and `examples/sample.jsonl` 10 from the well-calibrated judge, both drawn from the seeded demo data; `examples/sample_report.md` is the CLI output for the CSV. Your own file needs `human` and `judge` columns; `confidence`, `length`, and `position` are optional.

Library use:

```python
from judgecal import evaluate, calibration_experiment, generate_dataset, judge_records

items = generate_dataset()                      # seeded synthetic demo data
records = judge_records(items, "lenient")       # or your own human/judge records
report = evaluate(records)
print(report["bias"], report["cohen_kappa"], report["quadratic_weighted_kappa"])

experiment = calibration_experiment(records)    # fit on train, read held out
for name, entry in experiment["methods_held_out"].items():
    print(name, entry["mae"], entry["cohen_kappa_rounded"])
```

## License

MIT. See `LICENSE`.
