import math

import pytest

from judgecal.metrics import (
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
    ranks,
    rmse,
    spearman,
    weighted_kappa,
)


def test_bias_sign_and_value():
    assert bias([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)  # lenient
    assert bias([3, 3], [1, 2]) == pytest.approx(-1.5)  # strict


def test_mae_rmse_known():
    assert mae([1, 2, 3], [1, 4, 3]) == pytest.approx(2 / 3)
    assert rmse([1, 2, 3], [1, 4, 3]) == pytest.approx(math.sqrt(4 / 3))
    assert rmse([1, 5], [5, 1]) == pytest.approx(4.0)


def test_exact_and_adjacent_agreement():
    human, judge = [1, 2, 3, 4, 5], [1, 3, 3, 2, 5]
    assert exact_agreement(human, judge) == pytest.approx(0.6)
    assert adjacent_agreement(human, judge) == pytest.approx(0.8)


def test_pearson_perfect_negative_and_constant():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert pearson([2, 2, 2], [1, 2, 3]) == 0.0  # documented convention


def test_ranks_average_ties():
    assert ranks([10, 20, 20, 40]) == [1.0, 2.5, 2.5, 4.0]
    assert ranks([5, 5, 5]) == [2.0, 2.0, 2.0]


def test_spearman_known_and_ties():
    assert spearman([1, 2, 3], [1, 3, 2]) == pytest.approx(0.5)
    assert spearman([1, 2, 2, 3], [4, 5, 5, 9]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_confusion_matrix_orientation():
    labels, matrix = confusion_matrix([1, 1, 2], [1, 2, 2])
    assert labels == [1, 2]
    assert matrix == [[1, 1], [0, 1]]  # rows human, cols judge


def test_confusion_matrix_explicit_labels_and_outside_value():
    labels, matrix = confusion_matrix([1, 3], [1, 3], labels=[1, 2, 3])
    assert matrix[1] == [0, 0, 0]
    with pytest.raises(ValueError):
        confusion_matrix([1, 9], [1, 9], labels=[1, 2, 3])


def test_kappa_perfect():
    assert cohen_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_kappa_chance_is_zero():
    # 50% observed agreement, 50% expected from marginals.
    assert cohen_kappa([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)


def test_kappa_known_value():
    # po = 0.75; marginals human (.5,.5), judge (.25,.75) -> pe = 0.5.
    assert cohen_kappa([1, 1, 2, 2], [1, 2, 2, 2]) == pytest.approx(0.5)


def test_kappa_single_class():
    assert cohen_kappa([3, 3, 3], [3, 3, 3]) == 1.0
    assert weighted_kappa([3, 3], [3, 3]) == 1.0


def test_kappa_worse_than_chance_is_negative():
    assert cohen_kappa([1, 1, 2, 2], [2, 2, 1, 1]) == pytest.approx(-1.0)


def test_weighted_kappa_equals_unweighted_for_two_labels():
    human, judge = [1, 1, 2, 2, 1, 2], [1, 2, 2, 2, 1, 1]
    assert weighted_kappa(human, judge) == pytest.approx(cohen_kappa(human, judge))


def test_weighted_kappa_forgives_one_point_misses():
    human = [1, 2, 3, 4, 5] * 4
    judge = [2, 2, 3, 4, 4] * 4  # only one-point misses
    assert weighted_kappa(human, judge, labels=[1, 2, 3, 4, 5]) > cohen_kappa(human, judge)
    assert weighted_kappa(human, human) == pytest.approx(1.0)


def test_per_class_prf_known():
    prf = per_class_prf([1, 1, 2, 2], [1, 2, 2, 2])
    assert prf[1]["precision"] == pytest.approx(1.0)
    assert prf[1]["recall"] == pytest.approx(0.5)
    assert prf[2]["precision"] == pytest.approx(2 / 3)
    assert prf[2]["recall"] == pytest.approx(1.0)
    assert prf[2]["support"] == 2


def test_per_class_prf_never_predicted_is_zero_not_nan():
    prf = per_class_prf([1, 2], [1, 1], labels=[1, 2, 3])
    assert prf[3] == {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                      "support": 0, "predicted": 0}


def test_ece_perfectly_calibrated_and_overconfident():
    assert expected_calibration_error(
        [True, True, False, False], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)
    # Both in the 0.9-1.0 bin: accuracy 0.5 vs confidence 0.9.
    assert expected_calibration_error([True, False], [0.9, 0.9]) == pytest.approx(0.4)


def test_calibration_bins_empty_and_confidence_one():
    bins = calibration_bins([True], [1.0], n_bins=10)
    assert bins[-1]["count"] == 1 and bins[-1]["accuracy"] == 1.0
    assert bins[0]["count"] == 0 and bins[0]["accuracy"] is None
    with pytest.raises(ValueError):
        calibration_bins([True], [1.5])


def test_length_bias_detects_constructed_bias():
    human = [3] * 6
    length = [50, 100, 150, 200, 250, 300]
    judge = [1, 2, 3, 3, 4, 5]  # score rises with length, quality flat
    out = length_bias(human, judge, length)
    assert out["corr_length_error"] > 0.9
    assert out["corr_length_human"] == 0.0


def test_position_bias_groups_and_gap():
    out = position_bias([3, 3, 3, 3], [4, 4, 2, 3], [0, 0, 1, 1])
    assert out["by_position"][0]["mean_bias"] == pytest.approx(1.0)
    assert out["by_position"][1]["mean_bias"] == pytest.approx(-0.5)
    assert out["max_bias_gap"] == pytest.approx(1.5)


def test_empty_and_mismatched_inputs_raise():
    with pytest.raises(ValueError):
        mae([], [])
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        pearson([1, float("nan")], [1, 2])
