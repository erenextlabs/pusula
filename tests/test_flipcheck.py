"""Paired eval comparisons from either prediction exporter, without loading a model."""
import json

import pytest

from pusula.flipcheck import main, mcnemar_p


def _row(fmt, example_id, question, correct):
    keys = ["teknik", "iade"]
    label = 1
    best = label if correct else 0
    if fmt == "d3train":
        # d3train stores the answer before rounding probabilities, which can create ties.
        return {"item": 0, "id": example_id, "q": question, "gold": keys[label], "pred": keys[best],
                "keys": keys, "conf": 0.5, "p": [0.5, 0.5]}
    return {"id": example_id, "name": question, "probs": [0.1, 0.9] if correct else [0.9, 0.1], "label": label}


def _set(tmp_path, name, cand, ref):
    paths = [tmp_path / f"{name}-{side}.jsonl" for side in ("cand", "ref")]
    for path, rows in zip(paths, (cand, ref)):
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return ["--set", name, *map(str, paths)]


@pytest.mark.parametrize("cand_fmt", ["d3train", "calibrate"])
@pytest.mark.parametrize("ref_fmt", ["d3train", "calibrate"])
def test_formats(tmp_path, capsys, cand_fmt, ref_fmt):
    outcomes = [(True, False), (False, True), (True, True), (False, False)]
    cand = [_row(cand_fmt, f"ex{i}", "route", c) for i, (c, _) in enumerate(outcomes)]
    ref = [_row(ref_fmt, f"ex{i}", "route", r) for i, (_, r) in enumerate(outcomes)]
    out = tmp_path / "report.json"
    main([*_set(tmp_path, "gold", cand, ref[::-1]), "--json", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    stats = {"n": 4, "ref_correct": 2, "cand_correct": 2, "wins": 1, "losses": 1, "mcnemar_p": 1.0}
    assert report["sets"]["gold"]["questions"] == {"route": stats}
    assert report["sets"]["gold"]["total"] == stats
    assert report["pooled"]["total"] == stats
    stdout = capsys.readouterr().out
    assert "| gold | route | 4 | 2 | 2 | 1 | 1 | 1 |" in stdout
    assert "| **Pooled** | **Total** | 4 | 2 | 2 | 1 | 1 | 1 |" in stdout


def test_pooling(tmp_path):
    def rows(n, cand_correct):
        cand = [_row("d3train", f"ex{i}", "route", cand_correct) for i in range(n)]
        ref = [_row("calibrate", f"ex{i}", "route", not cand_correct) for i in range(n)]
        # The same ID can occur for multiple questions and in multiple sets.
        cand.append(_row("calibrate", "ex0", "duygu", True))
        ref.append(_row("d3train", "ex0", "duygu", True))
        return cand, ref

    out = tmp_path / "report.json"
    main([*_set(tmp_path, "gold", *rows(29, True)), *_set(tmp_path, "bench", *rows(14, False)), "--json", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    pooled = report["pooled"]
    assert report["sets"]["gold"]["total"] == {
        "n": 30, "ref_correct": 1, "cand_correct": 30, "wins": 29, "losses": 0, "mcnemar_p": 2 / 2**29,
    }
    assert report["sets"]["bench"]["total"] == {
        "n": 15, "ref_correct": 15, "cand_correct": 1, "wins": 0, "losses": 14, "mcnemar_p": 2 / 2**14,
    }
    p = pytest.approx(0.03153949735315109)
    assert pooled["questions"]["route"] == {
        "n": 43, "ref_correct": 14, "cand_correct": 29, "wins": 29, "losses": 14, "mcnemar_p": p,
    }
    assert pooled["questions"]["duygu"] == {
        "n": 2, "ref_correct": 2, "cand_correct": 2, "wins": 0, "losses": 0, "mcnemar_p": 1.0,
    }
    assert pooled["total"] == {
        "n": 45, "ref_correct": 16, "cand_correct": 31, "wins": 29, "losses": 14, "mcnemar_p": p,
    }


def test_mcnemar_exact_p():
    assert mcnemar_p(29, 14) == mcnemar_p(14, 29) == pytest.approx(0.03153949735315109)
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 2) == 1.0
    assert mcnemar_p(5, 0) == 2 / 32


@pytest.mark.parametrize("reverse", [False, True])
def test_label_gold_mismatch(tmp_path, capsys, reverse):
    a = _row("d3train", "ex9", "route", True)
    b = {**_row("calibrate", "ex9", "route", True), "label": 0}
    cand, ref = (b, a) if reverse else (a, b)
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        main([*_set(tmp_path, "gold", [cand], [ref]), "--json", str(out), "--allow-missing"])
    assert exc.value.code != 0
    stderr = capsys.readouterr().err
    assert "label/gold mismatch" in stderr
    assert "id 'ex9', question 'route'" in stderr
    assert not out.exists()


@pytest.mark.parametrize("fmt, changes, error", [
    ("d3train", {"gold": "teknik"}, "gold mismatch"),
    ("d3train", {"keys": ["iade", "teknik"]}, "option keys mismatch"),
    ("calibrate", {"label": 0}, "label mismatch"),
    ("calibrate", {"probs": [0.1, 0.8, 0.1]}, "probability count mismatch"),
])
def test_same_format_mismatch(tmp_path, capsys, fmt, changes, error):
    cand = _row(fmt, "ex9", "route", True)
    ref = {**cand, **changes}
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        main([*_set(tmp_path, "gold", [cand], [ref]), "--json", str(out), "--allow-missing"])
    assert exc.value.code != 0
    stderr = capsys.readouterr().err
    assert error in stderr
    assert "id 'ex9', question 'route'" in stderr
    assert not out.exists()


@pytest.mark.parametrize("allow_missing", [False, True])
def test_missing(tmp_path, capsys, allow_missing):
    shared = _row("calibrate", "shared", "route", True)
    cand = [shared, _row("d3train", "cand-only", "route", True)]
    ref = [shared, _row("calibrate", "ref-only", "route", True), _row("calibrate", "ref-only", "duygu", True)]
    out = tmp_path / "report.json"
    args = [*_set(tmp_path, "gold", cand, ref), "--json", str(out)]
    if not allow_missing:
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code != 0
        assert "missing in reference, id 'cand-only', question 'route'" in capsys.readouterr().err
        assert not out.exists()
        return
    main([*args, "--allow-missing"])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["sets"]["gold"]["missing"] == {"candidate_only": 1, "reference_only": 2}
    assert report["sets"]["gold"]["total"]["n"] == 1
    assert report["pooled"]["total"]["n"] == 1


def test_questions(tmp_path):
    cand = [_row("d3train", "ex0", q, True) for q in ("route", "duygu", "aciliyet")]
    ref = [_row("calibrate", "ex0", q, False) for q in ("route", "duygu")]
    out = tmp_path / "report.json"
    main([*_set(tmp_path, "gold", cand, ref), "--json", str(out), "--questions", "duygu, route"])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["sets"]["gold"]["questions"]) == {"route", "duygu"}
    assert report["sets"]["gold"]["missing"] == {"candidate_only": 0, "reference_only": 0}
    assert report["pooled"]["total"]["wins"] == 2
    assert set(report["pooled"]["questions"]) == {"route", "duygu"}
