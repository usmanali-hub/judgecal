import pytest

from judgecal.calibrate import (
    IdentityCalibrator,
    IsotonicCalibrator,
    LinearCalibrator,
    pass_fail_metrics,
    pava,
    tune_threshold,
)


def test_identity_is_raw():
    cal = IdentityCalibrator().fit([1, 2], [3, 4])
    assert cal.predict_many([1, 5]) == [1.0, 5.0]


def test_linear_recovers_known_line():
    judge = [1, 2, 3, 4, 5]
    human = [1 + 2 * j for j in judge]
    cal = LinearCalibrator().fit(judge, human)
    assert cal.slope == pytest.approx(2.0)
    assert cal.intercept == pytest.approx(1.0)
    assert cal.predict(3) == pytest.approx(7.0)


def test_linear_fixes_lenient_offset():
    # Judge is exactly human + 1: calibration should subtract it back.
    cal = LinearCalibrator().fit([2, 3, 4, 5], [1, 2, 3, 4])
    assert cal.predict_many([2, 5]) == pytest.approx([1.0, 4.0])


def test_linear_constant_judge_predicts_human_mean():
    cal = LinearCalibrator().fit([4, 4, 4], [1, 2, 3])
    assert cal.slope == 0.0
    assert cal.predict(4) == pytest.approx(2.0)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LinearCalibrator().predict(3)
    with pytest.raises(RuntimeError):
        IsotonicCalibrator().predict(3)


def test_pava_known_case():
    assert pava([1, 3, 2, 4]) == [1.0, 2.5, 2.5, 4.0]


def test_pava_already_monotone_unchanged():
    assert pava([1, 2, 2, 5]) == [1.0, 2.0, 2.0, 5.0]


def test_pava_fully_decreasing_pools_to_mean():
    assert pava([3, 2, 1]) == [2.0, 2.0, 2.0]


def test_pava_weighted():
    assert pava([3, 1], weights=[1, 3]) == [1.5, 1.5]
    with pytest.raises(ValueError):
        pava([])
    with pytest.raises(ValueError):
        pava([1, 2], weights=[1, 0])


def test_isotonic_fitted_values_and_clamping():
    cal = IsotonicCalibrator().fit([1, 2, 3, 4], [1, 3, 2, 4])
    assert cal.xs == [1.0, 2.0, 3.0, 4.0]
    assert cal.ys == [1.0, 2.5, 2.5, 4.0]
    assert cal.predict(0) == 1.0  # clamp below range
    assert cal.predict(99) == 4.0  # clamp above range
    assert cal.predict(2.5) == pytest.approx(2.5)


def test_isotonic_groups_repeated_scores_by_weight():
    # Judge 5 given twice with human 2 and 4 -> group mean 3.
    cal = IsotonicCalibrator().fit([1, 5, 5], [1, 2, 4])
    assert cal.xs == [1.0, 5.0]
    assert cal.ys == [1.0, 3.0]


def test_isotonic_prediction_is_monotone_on_grid():
    judge = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    human = [2, 1, 3, 2, 2, 3, 5, 3, 4, 5]  # noisy, locally non-monotone
    cal = IsotonicCalibrator().fit(judge, human)
    preds = [cal.predict(x / 10) for x in range(0, 61)]
    assert all(b >= a for a, b in zip(preds, preds[1:]))


def test_fit_rejects_empty_and_mismatched():
    with pytest.raises(ValueError):
        LinearCalibrator().fit([], [])
    with pytest.raises(ValueError):
        IsotonicCalibrator().fit([1, 2], [1])


def test_pass_fail_metrics_counts():
    human = [5, 4, 2, 1]
    judge = [5, 3, 4, 1]  # pass_at=4, threshold=4: tp, fn, fp, tn
    m = pass_fail_metrics(human, judge, pass_at=4, threshold=4)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["f1"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.5)


def test_tune_threshold_finds_separating_cut():
    # Lenient judge: humans pass at >=4, judge scores are human + 1,
    # so the F1-optimal threshold is above the naive default of 4.
    human = [1, 2, 3, 4, 5] * 4
    judge = [min(5, h + 1) for h in human]
    tuned = tune_threshold(judge, human, pass_at=4)
    assert tuned["f1"] == pytest.approx(1.0)
    assert tuned["threshold"] > 4


def test_tune_threshold_tie_breaks_toward_default():
    # Judge already perfect: any threshold in (3, 4] gives F1 1;
    # the candidate closest to pass_at=4 is 3.5.
    human = [1, 2, 3, 4, 5]
    tuned = tune_threshold(human, human, pass_at=4)
    assert tuned["threshold"] == pytest.approx(3.5)
    assert tuned["f1"] == pytest.approx(1.0)
