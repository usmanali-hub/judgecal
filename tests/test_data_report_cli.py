import json

import pytest

from judgecal.cli import main
from judgecal.data import JUDGES, generate_dataset, judge_records, stratified_split
from judgecal.report import calibration_experiment, evaluate, load_records, render_markdown


def test_dataset_deterministic_and_seed_sensitive():
    a = generate_dataset(n=50, seed=7)
    b = generate_dataset(n=50, seed=7)
    c = generate_dataset(n=50, seed=8)
    assert a == b
    assert a != c


def test_dataset_ranges_and_judges():
    items = generate_dataset(n=200, seed=1)
    for item in items:
        assert 1 <= item["human"] <= 5
        assert item["length"] >= 20
        assert item["position"] in (0, 1)
        assert set(item["judges"]) == set(JUDGES)
        for verdict in item["judges"].values():
            assert 1 <= verdict["score"] <= 5
            assert 0.5 <= verdict["confidence"] <= 0.98


def test_simulated_judges_behave_as_named():
    items = generate_dataset()  # default n=600, default seed
    reports = {name: evaluate(judge_records(items, name)) for name in JUDGES}
    # Lenient judge: positive bias, worse kappa than the well-calibrated one.
    assert reports["lenient"]["bias"] > 0.3
    assert reports["well_calibrated"]["cohen_kappa"] > reports["lenient"]["cohen_kappa"]
    # Verbose judge: error tracks length; the well-calibrated one does not.
    assert reports["verbose_biased"]["length_bias"]["corr_length_error"] > 0.4
    assert abs(reports["well_calibrated"]["length_bias"]["corr_length_error"]) < 0.15
    # Random judge: kappa near chance.
    assert abs(reports["random"]["cohen_kappa"]) < 0.15
    assert reports["well_calibrated"]["spearman"] > 0.7


def test_judge_records_unknown_judge():
    with pytest.raises(ValueError):
        judge_records(generate_dataset(n=5), "gpt-whatever")


def test_split_deterministic_disjoint_and_complete():
    records = judge_records(generate_dataset(n=200, seed=3), "lenient")
    train1, test1 = stratified_split(records, seed=11)
    train2, test2 = stratified_split(records, seed=11)
    assert [r["id"] for r in train1] == [r["id"] for r in train2]
    assert [r["id"] for r in test1] == [r["id"] for r in test2]
    train_ids = {r["id"] for r in train1}
    test_ids = {r["id"] for r in test1}
    assert train_ids.isdisjoint(test_ids)  # no leakage between splits
    assert train_ids | test_ids == {r["id"] for r in records}
    assert abs(len(train1) - len(test1)) <= 5


def test_split_stratifies_human_labels():
    records = judge_records(generate_dataset(n=600), "well_calibrated")
    train, test = stratified_split(records)
    for label in (1, 2, 3, 4, 5):
        total = sum(1 for r in records if r["human"] == label)
        in_test = sum(1 for r in test if r["human"] == label)
        assert abs(in_test - total / 2) <= 1


def test_evaluate_structure_and_optional_sections():
    records = [
        {"human": 5, "judge": 5, "confidence": 0.9, "length": 100, "position": 0},
        {"human": 1, "judge": 2, "confidence": 0.6, "length": 300, "position": 1},
        {"human": 3, "judge": 3, "confidence": 0.8, "length": 200, "position": 0},
    ]
    report = evaluate(records)
    assert report["n"] == 3
    assert "confidence" in report and "length_bias" in report
    assert "position_bias" in report
    bare = evaluate([{"human": 1, "judge": 1}, {"human": 2, "judge": 3}])
    assert "confidence" not in bare and "length_bias" not in bare


def test_evaluate_single_class_and_empty():
    report = evaluate([{"human": 3, "judge": 3}] * 4)
    assert report["cohen_kappa"] == 1.0
    assert report["exact_agreement"] == 1.0
    with pytest.raises(ValueError):
        evaluate([])
    with pytest.raises(ValueError):
        evaluate([{"human": 3}])


def test_calibration_experiment_held_out_improves_lenient():
    records = judge_records(generate_dataset(), "lenient")
    exp = calibration_experiment(records)
    assert exp["n_train"] + exp["n_test"] == 600
    methods = exp["methods_held_out"]
    raw = methods["identity (raw)"]
    assert methods["linear"]["mae"] < raw["mae"]
    assert methods["isotonic (PAVA)"]["mae"] < raw["mae"]
    assert abs(methods["linear"]["bias"]) < abs(raw["bias"])
    # Fitted isotonic mapping is non-decreasing.
    mapped = methods["isotonic (PAVA)"]["fitted"]["mapped_to"]
    assert all(b >= a for a, b in zip(mapped, mapped[1:]))
    # Threshold tuning cannot beat the default here: judge scores are
    # integers, so the tuned cut 3.5 and the default 4.0 classify every
    # item identically. Assert that honest no-gain result, not a win.
    thr = exp["threshold"]
    assert thr["tuned_on_train"]["threshold"] == pytest.approx(3.5)
    assert thr["held_out_tuned"]["f1"] == pytest.approx(thr["held_out_default"]["f1"])


def test_calibration_does_not_help_random_judge_much():
    records = judge_records(generate_dataset(), "random")
    methods = calibration_experiment(records)["methods_held_out"]
    # No signal to calibrate: kappa stays near chance either way.
    for entry in methods.values():
        assert abs(entry["cohen_kappa_rounded"]) < 0.2


def test_load_records_csv_and_jsonl(tmp_path):
    csv_path = tmp_path / "scores.csv"
    csv_path.write_text(
        "human,judge,confidence,length,position\n5,4,0.9,120,0\n1,2,0.6,300,1\n",
        encoding="utf-8",
    )
    records = load_records(csv_path)
    assert records[0]["human"] == 5 and isinstance(records[0]["human"], int)
    assert records[1]["length"] == 300.0
    jsonl_path = tmp_path / "scores.jsonl"
    jsonl_path.write_text('{"human": 3, "judge": 3}\n{"human": 2, "judge": 4}\n',
                          encoding="utf-8")
    assert load_records(jsonl_path)[1]["judge"] == 4
    with pytest.raises(ValueError):
        load_records(tmp_path / "scores.txt")


def test_load_records_missing_required_field(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("human,confidence\n3,0.9\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_records(path)


def test_render_markdown_contains_headline_numbers():
    records = judge_records(generate_dataset(n=60, seed=5), "well_calibrated")
    report = evaluate(records)
    report["calibration"] = calibration_experiment(records)
    text = render_markdown(report)
    assert "cohen_kappa" in text
    assert f"{report['cohen_kappa']:.4f}" in text
    assert "isotonic (PAVA)" in text


def test_cli_demo_json(capsys):
    assert main(["demo", "--n", "60", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] is True
    assert set(payload["judges"]) == set(JUDGES)
    assert "calibration" in payload["judges"]["lenient"]


def test_cli_demo_markdown(capsys):
    assert main(["demo", "--n", "40"]) == 0
    out = capsys.readouterr().out
    assert "well_calibrated" in out and "random" in out


def test_cli_evaluate_csv_with_calibrate(tmp_path, capsys):
    path = tmp_path / "scores.csv"
    rows = ["human,judge,confidence,length"]
    for i in range(40):
        human = 1 + i % 5
        rows.append(f"{human},{min(5, human + 1)},0.8,{100 + i}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert main(["evaluate", str(path), "--calibrate", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n"] == 40
    assert "calibration" in payload


def test_cli_evaluate_missing_file_returns_2(tmp_path, capsys):
    assert main(["evaluate", str(tmp_path / "nope.csv")]) == 2
    assert "error" in capsys.readouterr().err
