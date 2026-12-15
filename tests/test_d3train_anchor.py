"""Precomputed drift guard for Decision 3.0 training."""
import hashlib
import json
import math
import random
from types import SimpleNamespace

import pytest
import torch
from test_d3model import FakeDecider

from pusula import d3model
from pusula import d3train as T
from pusula.schema import Example, Question


@pytest.fixture
def job(tmp_path, choice_q, monkeypatch):
    ex = Example(id="m1", state="Mesaj", questions={"route": choice_q, "edit": Question(type="noul", instructions="?")},
                 labels={"final": {"route": "iade", "edit": "true"}}, teacher={"route": [0.2, 0.7, 0.1]})
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text(ex.model_dump_json() + "\n")
    preds = tmp_path / "preds.jsonl"
    row = {"id": ex.id, "q": "route", "keys": ["teknik", "iade", "fatura"], "p": [0.0, 0.3, 0.7]}
    preds.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(T, "TokenizerDecider", lambda _: FakeDecider())
    return ex, preds, ["--d3", "unused", "--data", str(tmp_path), "--seed", "2"]


def test_key_mapping_into_shown_order_and_weights(job):
    ex, preds, _ = job
    a = SimpleNamespace(anchor_preds=str(preds), anchor_weight=2, anchor_free="edit", anchor_free_weight=0.5)
    meta, rows = T.load_anchor(a)
    rows[ex.id, "edit"] = (["true", "false"], [0.4, 0.6])
    anchors, _ = T.anchor_targets(T.select_pairs([ex], "final", None), meta, rows)
    route, edit = T.build_items([ex], FakeDecider(), "final", random.Random(2), anchors=anchors)
    assert route.ref[2] == ["fatura", "teknik", "iade"]
    assert route.anchor == ([0.7, 0.0, 0.3], 2.0)
    assert edit.anchor == ([0.6, 0.4], 0.5)


def test_anchor_kl_uses_own_options_and_question_weights():
    a = T.Item("route", "choice", [], 0, 2, anchor=([0.75, 0.25], 2.0))
    b = T.Item("edit", "choice", [], 0, 2, anchor=([1.0, 0.0], 0.5))
    c = T.Item("free", "choice", [], 0, 3)
    same = torch.tensor([[math.log(0.75), math.log(0.25), 100.0], [0.0, -torch.inf, 100.0], [0.0, 0.0, 0.0]])
    assert T.anchor_loss(same, [a, b, c])[0].item() == pytest.approx(0.0, abs=1e-7)
    logits = torch.zeros_like(same, requires_grad=True)
    loss, kl, count = T.anchor_loss(logits, [a, b, c])
    ka = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
    kb = math.log(2)
    assert loss.item() == pytest.approx((2 * ka + 0.5 * kb) / 3)
    assert count == 2 and kl.item() == pytest.approx(ka + kb)
    loss.backward()
    assert not logits.grad[:, 2].any() and not logits.grad[2].any()


@pytest.mark.parametrize(("extra", "message"), [
    (["--anchor-weight=-1"], "sonlu ve negatif olmayan"),
    (["--anchor-free-weight=-1"], "sonlu ve negatif olmayan"),
    (["--anchor-weight=nan"], "sonlu ve negatif olmayan"),
    (["--anchor-free-weight=inf"], "sonlu ve negatif olmayan"),
    (["--anchor-weight=1"], "--anchor-preds gerekli"),
    (["--anchor-free-weight=1"], "--anchor-preds gerekli"),
    (["--anchor-preds", "missing.jsonl"], "dosya okunamadı"),
    (["--anchor-preds", ""], "dosya okunamadı"),
])
def test_bad_flags_stop_on_cpu(job, tmp_path, extra, message):
    _, _, args = job
    for cmd in (["train", "--out", str(tmp_path / "out")], ["check"]):
        with pytest.raises(SystemExit, match=message):
            T.main([*cmd, *args, *extra])


@pytest.mark.parametrize(("update", "message"), [
    ({"id": "other"}, "tahmin yok"),
    ({"keys": ["iade", "iade", "teknik"]}, "anahtarları uyuşmuyor"),
    ({"p": [0, float("nan"), 1]}, "olasılıklar"),
    ({"p": [0, float("inf"), 1]}, "olasılıklar"),
    ({"p": [-0.1, 0.3, 0.8]}, "olasılıklar"),
    ({"p": [0, 0.3, 0.69]}, "olasılıklar"),
    ({"p": [0.3, 0.7]}, "olasılıklar"),
])
def test_invalid_required_row_stops_on_cpu(job, tmp_path, update, message):
    _, preds, args = job
    preds.write_text(json.dumps({**json.loads(preds.read_text()), **update}) + "\n")
    for cmd in (["train", "--out", str(tmp_path / "out")], ["check"]):
        with pytest.raises(SystemExit, match=f"m1/route.*{message}"):
            T.main([*cmd, *args, "--anchor-preds", str(preds), "--anchor-weight=1", "--anchor-free=edit"])


def test_check_coverage_and_free_weight(job, capsys):
    _, preds, args = job
    args = ["check", *args, "--anchor-preds", str(preds), "--anchor-free=edit"]
    for weight in (0, 1):
        T.main([*args, f"--anchor-weight={weight}"])
        report = json.loads(capsys.readouterr().out)
        assert report["anchor_coverage"] == {"selected": 2, "matched": 1, "required": weight}
    with pytest.raises(SystemExit, match="m1/edit.*tahmin yok"):
        T.main([*args, "--anchor-free-weight=0.5"])


def test_train_loss_metadata_and_resume(job, tmp_path, monkeypatch):
    ex, preds, common = job

    class Decider(FakeDecider):
        device = "cpu"

        def __init__(self):
            self.backbone = torch.nn.Identity()
            self.readout = torch.nn.Parameter(torch.tensor([0.0, 1.0, 2.0]))

        def logits(self, ids, counts):
            k = max(counts)
            valid = torch.arange(k)[None] < torch.tensor(counts)[:, None]
            return self.readout[:k].expand(len(ids), k).masked_fill(~valid, -1e4)

        def save_adapter(self, path, meta):
            path.mkdir()
            (path / "pusula_d3.json").write_text(json.dumps(meta))

    monkeypatch.setattr(T, "_dist", lambda: (0, 1, "cpu"))
    monkeypatch.setattr(d3model.D3Decider, "load", lambda *a, **k: Decider())
    args = ["train", *common, "--log-every=1", "--distill-alpha=0.6"]
    batch = T.build_items([ex], Decider(), "final", random.Random(2))
    logits = Decider().logits([it.ids for it in batch], [it.count for it in batch])
    ce = T.smoothed_ce(logits, torch.tensor([it.label for it in batch]), [it.count for it in batch], 0.05)
    plain = tmp_path / "plain"
    T.main([*args, "--out", str(plain)])
    log = json.loads((plain / "train_log.jsonl").read_text().splitlines()[0])
    assert log["loss"] == (0.6 * ce + 0.4 * T.distill_kl(logits, batch)).item()
    assert "anchor_kl" not in log and "anchor" not in json.loads((plain / "DONE").read_text())

    out = tmp_path / "guard"
    args += ["--out", str(out), "--keep-dir", str(out / "keep")]
    guard = ["--anchor-preds", str(preds), "--anchor-weight=2", "--anchor-free=edit"]
    T.main([*args, *guard])
    guarded = json.loads((out / "train_log.jsonl").read_text().splitlines()[0])
    assert guarded["anchor_kl"] > 0
    assert guarded["loss"] == pytest.approx(log["loss"] + guarded["anchor_kl"])
    expected = {"preds": str(preds), "sha256": hashlib.sha256(preds.read_bytes()).hexdigest(),
                "free": "edit", "weight": 2.0, "free_weight": 0.0}
    for path in ("DONE", "last/trainer_state.json", "last/pusula_d3.json",
                 "best/pusula_d3.json", "keep/adim_00001/pusula_d3.json"):
        assert json.loads((out / path).read_text())["anchor"] == expected

    monkeypatch.setattr(d3model.D3Decider, "load", lambda *a, **k: pytest.fail("d3 loaded on mismatch"))
    for flags in ([], [*guard, "--anchor-weight=3"], [*guard, "--anchor-free=edit,other"]):
        with pytest.raises(SystemExit, match="kayıtla uyuşmuyor"):
            T.main([*args, *flags])
    preds.write_text(preds.read_text() + "\n")
    with pytest.raises(SystemExit, match="SHA256"):
        T.main([*args, *guard])


@pytest.mark.parametrize("p", [[0.059, 0.94], [0.064, 0.937]])
def test_boundary_sums_within_tolerance_pass(job, p):
    ex, preds, _ = job
    a = SimpleNamespace(anchor_preds=str(preds), anchor_weight=1, anchor_free="edit", anchor_free_weight=1)
    meta, rows = T.load_anchor(a)
    rows[ex.id, "edit"] = (["true", "false"], p)
    anchors, _ = T.anchor_targets(T.select_pairs([ex], "final", None), meta, rows)
    assert sum(anchors[ex.id, "edit"][0].values()) == pytest.approx(1.0)


def test_short_run_logs_final_partial_interval(job, tmp_path, monkeypatch):
    _, preds, common = job

    fake = FakeDecider()
    fake.device = "cpu"
    fake.backbone = torch.nn.Identity()
    fake.readout = torch.nn.Parameter(torch.tensor([0.0, 1.0, 2.0]))
    fake.logits = lambda ids, counts: fake.readout[:max(counts)].expand(len(ids), max(counts)).masked_fill(
        ~(torch.arange(max(counts))[None] < torch.tensor(counts)[:, None]), -1e4)

    def save_adapter(path, meta):
        path.mkdir()
        (path / "pusula_d3.json").write_text(json.dumps(meta))

    fake.save_adapter = save_adapter
    monkeypatch.setattr(T, "_dist", lambda: (0, 1, "cpu"))
    monkeypatch.setattr(d3model.D3Decider, "load", lambda *a, **k: fake)
    out = tmp_path / "short"
    T.main(["train", *common, "--out", str(out), "--anchor-preds", str(preds), "--anchor-weight=1",
            "--anchor-free=edit"])  # default --log-every 10, far more than this run's steps
    rows = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    steps = json.loads((out / "DONE").read_text())["steps"]
    train_rows = [r for r in rows if "loss" in r]
    assert train_rows and train_rows[-1]["step"] == steps
    assert train_rows[-1]["anchor_kl"] > 0 and math.isfinite(train_rows[-1]["loss"])


def test_exempt_pairs_need_no_prediction_and_are_saved(job, tmp_path, capsys):
    ex, preds, args = job
    ex2 = ex.model_copy(update={"id": "m2", "meta": {"kaynak": "kisa_gen"}})
    data = tmp_path / "train.jsonl"
    data.write_text(ex.model_dump_json() + "\n" + ex2.model_dump_json() + "\n")
    check = ["check", *args, "--anchor-preds", str(preds), "--anchor-weight=1", "--anchor-free=edit"]
    with pytest.raises(SystemExit, match="m2/route.*tahmin yok"):
        T.main(check)
    T.main([*check, "--anchor-exempt", "kisa_gen:route"])
    report = json.loads(capsys.readouterr().out)
    assert report["anchor_coverage"] == {"selected": 4, "matched": 1, "required": 1, "exempt": 1}
    a = SimpleNamespace(anchor_preds=str(preds), anchor_weight=1, anchor_free="edit", anchor_free_weight=0,
                        anchor_exempt="kisa_gen:route, eski:edit")
    meta, rows = T.load_anchor(a)
    assert meta["anchor"]["exempt"] == "eski:edit,kisa_gen:route"
    anchors, _ = T.anchor_targets(T.select_pairs([ex, ex2], "final", None), meta, rows)
    assert ("m2", "route") not in anchors and ("m1", "route") in anchors
    plain = SimpleNamespace(anchor_preds=str(preds), anchor_weight=1, anchor_free="edit", anchor_free_weight=0)
    assert "exempt" not in T.load_anchor(plain)[0]["anchor"]   # older runs' settings unchanged


@pytest.mark.parametrize(("spec", "message"), [("kisa_gen", "tanınmadı"), (":hakaret", "tanınmadı"), ("a:", "tanınmadı")])
def test_bad_exempt_stops(job, tmp_path, spec, message):
    _, preds, args = job
    with pytest.raises(SystemExit, match=message):
        T.main(["check", *args, "--anchor-preds", str(preds), "--anchor-weight=1", "--anchor-exempt", spec])
    with pytest.raises(SystemExit, match="--anchor-preds gerekli"):
        T.main(["check", *args, "--anchor-exempt", "kisa_gen:route"])


def test_min_source_guard_stops_before_d3(job, tmp_path, monkeypatch, capsys):
    ex, _, args = job
    ex2 = ex.model_copy(update={"id": "m2", "meta": {"kaynak": "kisa_gen"}})
    (tmp_path / "train.jsonl").write_text(ex.model_dump_json() + "\n" + ex2.model_dump_json() + "\n")
    T.main(["check", *args, "--min-source", "kisa_gen=2"])
    assert json.loads(capsys.readouterr().out)["source_pairs"] == {"kisa_gen": 2}
    with pytest.raises(SystemExit):
        T.main(["check", *args, "--min-source", "kisa_gen=3,gizli_gen=1"])
    assert "gizli_gen: 0 çift" in capsys.readouterr().out
    monkeypatch.setattr(T, "_dist", lambda: (0, 1, "cpu"))
    monkeypatch.setattr(d3model.D3Decider, "load", lambda *a, **k: pytest.fail("d3 loaded without the source"))
    with pytest.raises(SystemExit, match="eğitim kaynağı eksik: gizli_gen: 0 çift, en az 1"):
        T.main(["train", *args, "--out", str(tmp_path / "o"), "--min-source", "gizli_gen=1"])
    for bad in ("kisa_gen", "kisa_gen=0", "kisa_gen=x", "=3"):
        with pytest.raises(SystemExit, match="tanınmadı"):
            T.main(["check", *args, "--min-source", bad])


def test_exempt_shared_key_and_distill_and_duplicate_source_stop(job, tmp_path):
    ex, preds, args = job
    twin = ex.model_copy(update={"meta": {"kaynak": "kisa_gen"}})   # same id, other source
    a = SimpleNamespace(anchor_preds=str(preds), anchor_weight=1, anchor_free="edit", anchor_free_weight=0,
                        anchor_exempt="kisa_gen:route")
    meta, rows = T.load_anchor(a)
    with pytest.raises(SystemExit, match="aynı kimliği"):
        T.anchor_targets(T.select_pairs([ex, twin], "final", None), meta, rows)
    with pytest.raises(SystemExit, match="distill-alpha"):
        T.main(["train", *args, "--out", str(tmp_path / "o"), "--anchor-preds", str(preds), "--anchor-weight=1",
                "--anchor-exempt", "kisa_gen:route", "--distill-alpha=0.5"])
    with pytest.raises(SystemExit, match="iki kez"):
        T.main(["check", *args, "--min-source", "kisa_gen=5,kisa_gen=1"])
