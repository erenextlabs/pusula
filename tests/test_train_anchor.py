"""Drift guard (--anchor): KL to a frozen copy of the starting model keeps the questions outside --anchor-free in place."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pusula import train as T  # noqa: E402
from pusula.model import PusulaModel  # noqa: E402


def rows(*names):
    return [(SimpleNamespace(name=n), None, 0, None) for n in names]


def test_anchor_loss_weights_and_padding():
    s = torch.tensor([[2.0, 0.0, T.NEG], [0.0, 1.0, 0.0]])
    same = T.anchor_loss(s, s.clone(), rows("a", "b"), 1.0, frozenset(), 0.0)
    assert float(same[0]) == pytest.approx(0.0, abs=1e-6)          # identical answers: no penalty, padding adds nothing
    t = torch.tensor([[0.0, 2.0, T.NEG], [0.0, 1.0, 0.0]])
    full, kl = T.anchor_loss(s, t, rows("a", "b"), 1.0, frozenset(), 0.0)
    assert float(full) > 0 and kl > 0
    freed, _ = T.anchor_loss(s, t, rows("a", "b"), 1.0, frozenset({"a"}), 0.0)
    assert float(freed) == pytest.approx(0.0, abs=1e-6)            # the only differing row is a free question with weight 0
    half, _ = T.anchor_loss(s, t, rows("a", "b"), 1.0, frozenset({"a"}), 0.5)
    assert float(half) == pytest.approx(float(full) * 0.5, rel=1e-5)
    none, kl0 = T.anchor_loss(s, t, rows("a", "b"), 0.0, frozenset(), 0.0)
    assert float(none) == 0.0 and kl0 == 0.0


def test_anchor_loss_exempt_sources():
    batch = rows("a", "a", "b", "b", "a")
    for (item, _, _, _), source in zip(batch, ("insan", "teacher", "insan", "rules")):
        item.source = source
    s = torch.tensor([[2.0, 0.0], [1.0, 0.0], [3.0, 0.0], [4.0, 0.0], [0.5, 0.0]], requires_grad=True)
    t = s.detach().flip(-1)
    free = frozenset({"a"})
    exempt = frozenset({("insan", "a"), ("rules", "*")})
    loss, kl = T.anchor_loss(s, t, batch, 2.0, free, 0.5, exempt)
    kept = [1, 2, 4]
    expected, expected_kl = T.anchor_loss(s[kept], t[kept], [batch[i] for i in kept], 2.0, free, 0.5)
    assert loss.item() == pytest.approx(expected.item() * len(kept) / len(batch))
    assert kl == expected_kl
    loss.backward()
    assert torch.count_nonzero(s.grad[[0, 3]]) == 0


@pytest.fixture
def pilot(tmp_path, tiny_engine, example, choice_q, tokenizer, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)
    initial = tmp_path / "initial"
    tiny_engine.model.meta["base_model"] = "tiny"
    tiny_engine.model.save(initial, tokenizer, 128)
    example.questions = {"q": choice_q}
    example.labels = {"final": {"q": choice_q.option_keys()[1]}}   # a label the start model does not prefer: training moves it
    example.meta["kaynak"] = "insan"
    data = "\n".join(example.model_dump_json() for _ in range(4)) + "\n"
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text(data)
    return initial, ["--data", str(tmp_path), "--init", str(initial), "--epochs", "2", "--max-length", "128", "--lr", "5e-3",
                     "--head-lr", "5e-3", "--token-budget", "1", "--max-train-options", "2", "--log-every", "2"]


def drift(a_dir, b_dir):
    a, _, _ = PusulaModel.load(a_dir)
    b, _, _ = PusulaModel.load(b_dir)
    return sum(float((x - b.state_dict()[k]).abs().sum()) for k, x in a.state_dict().items() if x.dtype.is_floating_point)


def test_anchor_reduces_drift_and_logs(pilot, tmp_path):
    initial, args = pilot
    T.main([*args, "--out", str(tmp_path / "plain")])
    T.main([*args, "--out", str(tmp_path / "guard"), "--anchor", str(initial), "--anchor-weight", "50"])
    T.main([*args, "--out", str(tmp_path / "freed"), "--anchor", str(initial), "--anchor-weight", "50", "--anchor-free", "q"])
    d_plain, d_guard = drift(initial, tmp_path / "plain/best"), drift(initial, tmp_path / "guard/best")
    assert d_guard < d_plain
    assert drift(initial, tmp_path / "freed/best") == pytest.approx(d_plain, rel=1e-4)   # q is free with weight 0: same as no guard
    logs = [json.loads(x) for x in (tmp_path / "guard/train_log.jsonl").read_text().splitlines()]
    assert any("anchor_kl" in r for r in logs if "step" in r)
    assert not any("anchor_kl" in r for r in (json.loads(x) for x in (tmp_path / "plain/train_log.jsonl").read_text().splitlines()))


def test_anchor_exempt_run_matches_free_run(pilot, tmp_path, capsys):
    initial, args = pilot
    free, exempt = tmp_path / "free", tmp_path / "exempt"
    guarded = [*args, "--anchor", str(initial), "--anchor-weight", "50", "--anchor-free", "q"]
    T.main([*guarded, "--out", str(free)])
    T.main([*guarded, "--out", str(exempt), "--anchor-free-weight", "20", "--anchor-exempt", "insan:*"])
    assert drift(free / "best", exempt / "best") == 0.0
    setting, *logs = (exempt / "train_log.jsonl").read_text().splitlines()
    assert json.loads(setting)["anchor_exempt"] == "insan:*"
    assert logs == (free / "train_log.jsonl").read_text().splitlines()
    assert "Anchor exemption insan:*: 4 training items" in capsys.readouterr().out


def test_anchor_exempt_resume_matches_full(pilot, tmp_path):
    initial, args = pilot
    train = tmp_path / "train.jsonl"
    examples = [json.loads(line) for line in train.read_text().splitlines()]
    for i in (1, 3):   # seed 7 trains example 3 first: the interrupted run must carry a pending KL total (Codex review, minor)
        examples[i]["meta"]["kaynak"] = "teacher"
    train.write_text("".join(json.dumps(ex) + "\n" for ex in examples))
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    guarded = [*args, "--anchor", str(initial), "--anchor-weight", "50", "--anchor-exempt", "insan:q", "--save-every", "2"]
    T.main([*guarded, "--out", str(full)])
    T.main([*guarded, "--out", str(resumed), "--max-steps", "1"])
    saved = torch.load(resumed / "ckpt" / "trainer.pt", map_location="cpu", weights_only=False)
    assert saved["anchor_running"] > 0 and saved["anchor_exempt"] == "insan:q"
    T.main([*guarded, "--out", str(resumed), "--resume"])
    assert (full / "train_log.jsonl").read_bytes() == (resumed / "train_log.jsonl").read_bytes()
    assert drift(full / "best", resumed / "best") == 0.0


def test_anchor_exempt_resume_rejects_changed_spec(pilot, tmp_path):
    initial, args = pilot
    out = tmp_path / "resumed"
    guarded = [*args, "--out", str(out), "--anchor", str(initial), "--anchor-weight", "50", "--save-every", "2"]
    T.main([*guarded, "--anchor-exempt", "insan:q", "--max-steps", "1"])
    log = out / "train_log.jsonl"
    before = log.read_bytes()
    with pytest.raises(SystemExit, match="--anchor-exempt"):
        T.main([*guarded, "--anchor-exempt", "insan:*", "--resume"])
    assert log.read_bytes() == before


@pytest.mark.parametrize("extra", [["--anchor-weight", "1"], ["--anchor-free-weight", "0.3"],
                                   ["--anchor", "INIT", "--anchor-weight", "-1"], ["--anchor", "INIT", "--anchor-weight", "nan"],
                                   ["--anchor", "/yok/klasor", "--anchor-weight", "1"]])
def test_anchor_bad_settings_stop(pilot, tmp_path, extra):
    initial, args = pilot
    extra = [str(initial) if x == "INIT" else x for x in extra]
    with pytest.raises(SystemExit):
        T.main([*args, "--out", str(tmp_path / "bad"), *extra])
    assert not (tmp_path / "bad" / "best").exists()


@pytest.mark.parametrize("spec", ["insan", "insan:", ":q", "insan:q:extra", "insan:q,", "teacher:*", "insan:q,insan:typo"])
def test_anchor_exempt_bad_pairs_stop(pilot, tmp_path, spec):
    initial, args = pilot
    out = tmp_path / "bad"
    with pytest.raises(SystemExit, match="--anchor-exempt"):
        T.main([*args, "--out", str(out), "--anchor", str(initial), "--anchor-weight", "1", "--anchor-exempt", spec])
    assert not (out / "best").exists()


@pytest.mark.parametrize("has_anchor", [False, True])
def test_anchor_exempt_needs_active_guard(pilot, tmp_path, has_anchor):
    initial, args = pilot
    out = tmp_path / "bad"
    extra = ["--anchor", str(initial)] if has_anchor else []
    with pytest.raises(SystemExit, match="--anchor-exempt"):
        T.main([*args, "--out", str(out), "--anchor-exempt", "insan:q", *extra])
    assert not (out / "best").exists()
