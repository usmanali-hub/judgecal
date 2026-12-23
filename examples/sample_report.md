# Judge calibration: examples/sample.csv

Items: 30  |  labels: [1, 2, 3, 4, 5]

| Metric | Value |
|---|---:|
| human_mean | 2.6667 |
| judge_mean | 3.3333 |
| bias | 0.6667 |
| mae | 0.6667 |
| rmse | 0.9661 |
| exact_agreement | 0.4667 |
| adjacent_agreement | 0.8667 |
| cohen_kappa | 0.2441 |
| quadratic_weighted_kappa | 0.4684 |
| spearman | 0.6764 |
| pearson | 0.6345 |

Confusion matrix (rows = human, columns = judge):

| human \ judge | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | 0 | 1 | 2 | 0 | 0 |
| 2 | 0 | 3 | 5 | 1 | 0 |
| 3 | 0 | 0 | 6 | 6 | 1 |
| 4 | 0 | 0 | 0 | 5 | 0 |
| 5 | 0 | 0 | 0 | 0 | 0 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 1 | 0.0000 | 0.0000 | 0.0000 | 3 |
| 2 | 0.7500 | 0.3333 | 0.4615 | 9 |
| 3 | 0.4615 | 0.4615 | 0.4615 | 13 |
| 4 | 0.4167 | 1.0000 | 0.5882 | 5 |
| 5 | 0.0000 | 0.0000 | 0.0000 | 0 |

Confidence: mean 0.6585, exact-match rate 0.4667, ECE (10 bins) 0.1918.

Length bias: corr(length, judge-human) -0.1793, corr(length, judge) 0.1162, corr(length, human) 0.2439.

Position bias: position 0: bias 0.5000 (n=14), position 1: bias 0.8125 (n=16); max gap 0.3125.

## Calibration, held out (train 16, test 14)

| Method | Bias | MAE | RMSE | Spearman | Exact (rounded) | Kappa (rounded) | QWK (rounded) |
|---|---:|---:|---:|---:|---:|---:|---:|
| identity (raw) | 0.6429 | 0.6429 | 0.8864 | 0.7563 | 0.4286 | 0.1765 | 0.5333 |
| linear | 0.0494 | 0.5409 | 0.6717 | 0.7563 | 0.5000 | 0.2462 | 0.5421 |
| isotonic (PAVA) | 0.0417 | 0.5417 | 0.6413 | 0.7563 | 0.5000 | 0.2462 | 0.5421 |

Pass/fail (pass = human >= 4.0000): tuned threshold 3.5000 on train; held-out F1 0.5714 tuned vs 0.5714 at the default threshold.
