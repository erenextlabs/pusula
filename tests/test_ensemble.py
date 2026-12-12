import json

import pytest

from pusula.ensemble import main
from pusula.jsonl import read_examples

CHOICE = {"type": "choice", "instructions": "Seç", "criteria": {"z": "Birinci", "a": "İkinci"}}
NOUL = {"type": "noul", "instructions": "Doğru mu?", "criteria": {"true": "Evet", "false": "Hayır"}}


def _row(row_id="r1"):
    return {"id": row_id, "state": "Bir mesaj", "questions": {"q1": CHOICE}, "labels": {"final": {"q1": "z"}}}


def _pred(probs, row_id="r1", name="q1"):
    return {"id": row_id, "name": name, "probs": probs, "label": 0}


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _merge_args(tmp_path, rows, a, b=(), weights="a=1", mix="q1"):
    data = _write(tmp_path / "built.jsonl", rows)
    a_path = _write(tmp_path / "a.jsonl", a)
    b_path = _write(tmp_path / "b.jsonl", b)
    return ["merge", "--data", data, "--pred", f"a={a_path}", "--pred", f"b={b_path}",
            "--weights", weights, "--mix", mix, "--out", str(tmp_path / "train.jsonl"),
            "--stats", str(tmp_path / "stats.json")]


def test_build_adds_missing_questions_to_seeded_rows(tmp_path):
    rows = [_row(str(i)) for i in range(8)]
    specs = [dict(_row("spec1"), questions={"q1": NOUL, "q2": CHOICE}),
             dict(_row("spec2"), questions={"q2": NOUL, "q3": NOUL})]
    # Spec rows can have questions without labels.
    for spec in specs:
        spec.pop("labels")
    spec_path = _write(tmp_path / "spec.jsonl", specs)
    out = tmp_path / "built.jsonl"

    def build(order, seed):
        data = _write(tmp_path / "input.jsonl", order)
        main(["build", "--data", data, "--spec", spec_path, "--add", "q1,q2,q3",
              "--extra", "3", "--seed", str(seed), "--out", str(out)])
        result = _read(out)
        assert [row["id"] for row in result] == [row["id"] for row in order]
        return {row["id"]: row for row in result}

    built = build(rows, 7)
    assert built == build(rows[::-1], 7)
    assert built != build(rows, 8)
    selected = [row for row in built.values() if "meta" in row]
    assert len(selected) == 3
    for row in rows:
        result = built[row["id"]]
        if "meta" in result:
            assert result["questions"] == {"q1": CHOICE, "q2": CHOICE, "q3": NOUL}
            assert result["labels"]["final"] == {"q1": "z", "q2": "z", "q3": "false"}
            assert result["meta"] == {"ensemble_placeholder": ["q2", "q3"]}
        else:
            assert result == row


def test_merge_mean_override_option_order_and_stats(tmp_path):
    first = _row()
    first["questions"].update(q2=NOUL, keep=CHOICE)
    first["labels"]["final"].update(q2="false", keep="a")
    first["labels"]["gold"] = {"q1": "z"}
    first["teacher"] = {"keep": [0.2, 0.8]}
    first["meta"] = {"ensemble_placeholder": ["q2"], "source": "seed"}
    second = _row("r2")
    a = [_pred([0.3, 0.7]), _pred([0.5, 0.5], "r2")]
    b = [_pred([0.9, 0.1]), _pred([0.5, 0.5], "r2"), _pred([0.1, 0.9], name="q2")]
    args = _merge_args(tmp_path, [first, second], a, b, "a=4,b=1", "q1,q2,empty")
    main(args + ["--override", "q2:b=3"])

    path = tmp_path / "train.jsonl"
    got, tie = _read(path)
    assert got["labels"] == {"final": {"q1": "a", "q2": "true", "keep": "a"}, "gold": {"q1": "z"}}
    assert got["teacher"]["q1"] == pytest.approx([0.42, 0.58])
    assert got["teacher"]["q2"] == [0.1, 0.9]
    assert got["teacher"]["keep"] == first["teacher"]["keep"]
    assert got["questions"] == first["questions"]
    assert got["meta"] == {"source": "seed"}
    assert tie["labels"]["final"]["q1"] == "z"
    assert read_examples(path)[0].questions["q1"].option_keys() == ["z", "a"]
    report = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert report == {
        "questions": {
            "q1": {"pairs": 2, "placeholder_pairs": 0, "label_changes": 1, "new_label_shares": {"a": 0.5, "z": 0.5}},
            "q2": {"pairs": 1, "placeholder_pairs": 1, "label_changes": 0, "new_label_shares": {"true": 1.0}},
            "empty": {"pairs": 0, "placeholder_pairs": 0, "label_changes": 0, "new_label_shares": {}},
        },
        "totals": {"pairs": 3, "placeholder_pairs": 1, "label_changes": 1},
    }


def test_merge_ignores_zero_weights_and_accepts_probability_sum_bounds(tmp_path):
    rows = [_row(), _row("r2")]
    preds = [_pred([0.49, 0.5]), _pred([0.5, 0.51], "r2")]
    main(_merge_args(tmp_path, rows, preds, weights="a=2,b=0"))
    first, second = _read(tmp_path / "train.jsonl")
    assert first["teacher"]["q1"] == [0.49, 0.5]
    assert second["teacher"]["q1"] == [0.5, 0.51]


@pytest.mark.parametrize(("preds", "error"), [
    ([], "missing prediction"),
    ([_pred([1.0])], "expected 2 probabilities"),
    ([_pred([float("nan"), 0.0])], "invalid probabilities"),
    ([_pred([0.0, float("inf")])], "invalid probabilities"),
    ([_pred([-0.01, 1.01])], "invalid probabilities"),
    ([_pred([0.5, 0.48])], "invalid probabilities"),
    ([_pred([0.5, 0.52])], "invalid probabilities"),
    ([_pred([0.5, 0.5])] * 2, "duplicate prediction"),
])
def test_merge_rejects_bad_predictions(tmp_path, capsys, preds, error):
    _assert_error(capsys, _merge_args(tmp_path, [_row()], preds), error)
    assert not (tmp_path / "train.jsonl").exists()
    assert not (tmp_path / "stats.json").exists()


@pytest.mark.parametrize("error", ["duplicate row id", "placeholder requires --mix", "unknown model"])
def test_merge_rejects_invalid_data_or_default_weights(tmp_path, capsys, error):
    row = _row()
    if error.startswith("placeholder"):
        row["meta"] = {"ensemble_placeholder": ["q1"]}
    rows = [row, row] if error == "duplicate row id" else [row]
    mix = "q2" if error.startswith("placeholder") else "q1"
    weights = "a=1,unknown=0" if error == "unknown model" else "a=1"
    _assert_error(capsys, _merge_args(tmp_path, rows, [_pred([0.5, 0.5])], weights=weights, mix=mix), error)


def test_merge_rejects_an_unknown_override_model(tmp_path, capsys):
    args = _merge_args(tmp_path, [_row()], [_pred([0.5, 0.5])])
    _assert_error(capsys, args + ["--override", "q1:unknown=1"], "unknown model")


@pytest.mark.parametrize(("mix", "context"), [("q1", ": id 'r1', question 'q1'"), ("q2", "")])
def test_merge_reports_an_unknown_default_model_with_all_questions_overridden(tmp_path, capsys, mix, context):
    args = _merge_args(tmp_path, [_row(), _row("r2")], [], weights="unknown=1", mix=mix)
    with pytest.raises(SystemExit) as exc:
        main(args + ["--override", f"{mix}:a=1"])
    assert exc.value.code != 0
    assert capsys.readouterr().err.rstrip().endswith(f"error: unknown model 'unknown'{context}")


def _assert_error(capsys, args, error):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code != 0
    message = capsys.readouterr().err
    assert error in message
    assert "'r1'" in message and "'q1'" in message
