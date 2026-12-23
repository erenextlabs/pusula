import json

import pytest

from pusula.annotate import (
    Ledger,
    agreement,
    cost,
    disputed,
    parse_json,
    system_prompt,
    user_prompt,
    validate,
)
from pusula.schema import Example, Question
from pusula.taxonomy import load_taxonomy


def _example(extra=None):
    tax = load_taxonomy()
    p = next(tax.intent_paths())
    qs = tax.questions_for(p)
    if extra:
        qs["ozel"] = extra
    return Example(id="x1", state="Kartımdan bilgim dışında para çekildi", questions=qs), p


def test_cost_counts_cache_and_batch():
    u = {"input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000, "cache_creation_input_tokens": 0,
         "output_tokens": 1_000_000}
    assert cost("claude-opus-5-6", u) == 4.0 + 0.2 + 20.0
    assert cost("claude-opus-5-5", u) == 4.0 + 0.2 + 20.0
    assert cost("claude-opus-5-5", u, batch=True) == (4.0 + 0.2 + 20.0) / 2
    assert cost("claude-sonnet-5-6", {"cache_creation_input_tokens": 1_000_000}, ttl="1h") == 4.0
    assert cost("claude-sonnet-5-5", {"cache_creation_input_tokens": 1_000_000}, ttl="1h") == 4.0


def test_system_prompt_lists_taxonomy_and_policy():
    tax = load_taxonomy()
    s = system_prompt(tax)
    assert all(d in s for d in tax.domains)
    assert "insana_devret" in s and "Yakın" in s and "etiketleme politikası" in s.lower()


def test_user_prompt_shows_extras_but_never_labels():
    ex, _ = _example(Question(type="noul", instructions="İade istiyor mu?"))
    u = user_prompt(ex)
    assert ex.state in u and "ozel" in u and "İade istiyor mu?" in u


def test_parse_and_validate():
    ex, p = _example(Question(type="choice", instructions="Hangi ekip?", criteria={"kart": "Kart", "fraud": "Fraud"}))
    out = parse_json('düşündüm...\n{"alan": "%s", "alt_alan": "%s", "niyet": "%s", "aciliyet": 3, "eylem_gerekli": true,'
                     ' "insana_devret": "true", "guvenlik": "guvenli", "duygu": "endiseli", "kisisel_veri": false,'
                     ' "mesaj_turu": "talep", "eksik_bilgi": false, "hakaret": "yok", "dolandiricilik": true,'
                     ' "can_guvenligi": "yok", "yasal_risk": false, "ayrilma_riski": "hayir", "satis_firsati": false,'
                     ' "ozel": "fraud", "confidence": "high", "drop": false, "note": ""}' % (p.domain, p.subdomain, p.intent))
    labels, errors = validate(load_taxonomy(), ex, out)
    assert errors == []
    assert labels["aciliyet"] == "3" and labels["eylem_gerekli"] == "true" and labels["kisisel_veri"] == "false"
    assert labels["ozel"] == "fraud"
    out["niyet"] = "yok_boyle_bir_niyet"
    out["ozel"] = "baska"
    labels, errors = validate(load_taxonomy(), ex, out)
    assert "niyet" not in labels and "ozel" not in labels and len(errors) == 2
    assert parse_json("json yok") is None


def test_disputed_routing_is_one_decision():
    a = {"alan": "x", "alt_alan": "y", "niyet": "z", "aciliyet": "1"}
    assert disputed(a, dict(a)) == []
    assert disputed(a, {**a, "niyet": "w"}) == ["alan", "alt_alan", "niyet"]
    assert disputed(a, {**a, "aciliyet": "2"}) == ["aciliyet"]


def test_agreement_and_ledger(tmp_path):
    ra = {"1": {"labels": {"q": "a"}}, "2": {"labels": {"q": "b"}}}
    rb = {"1": {"labels": {"q": "a"}}, "2": {"labels": {"q": "a"}}, "3": {"labels": {"q": "a"}}}
    assert agreement(ra, rb) == {"q": (1, 2)}
    led = Ledger(tmp_path / "spend.jsonl", cap=1.0)
    led.add({"cost": 0.6})
    other = Ledger(tmp_path / "spend.jsonl", cap=1.0)
    assert other.total == 0.6
    # two runs that share the file see each other's costs at once and never hold the same money
    key, usd = other.hold(lambda left: left * 0.75, {})
    assert usd == pytest.approx(0.3) and led.hold(lambda left: left, {})[1] == pytest.approx(0.1)
    assert led.hold(lambda left: left if left > 1e-9 else 0.0, {}) == ("", 0.0)
    # the real cost takes the place of its hold once, whoever books it
    assert led.settle(key, {"cost": 0.2}) and other.settle(key, {"cost": 0.2}) and other.total == pytest.approx(0.9)
    assert not led.settle("another ledger's hold", {"cost": 0.1}) and led.total == pytest.approx(1.0)
    with (tmp_path / "spend.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"cost": 5, "id"')                                      # a crash cut this line short
    led.add({"cost": 0.25})
    assert led.total == pytest.approx(1.25) == Ledger(tmp_path / "spend.jsonl", cap=1.0).total


@pytest.mark.parametrize("row", ['{"settles": "h"}', '{"settles": "h", "cost": NaN}', '{"cost": "0.1"}', '{"cost": -1}'])
def test_a_row_without_a_readable_cost_stops_the_run(tmp_path, row):
    (tmp_path / "spend.jsonl").write_text('{"hold": "h", "cost": 0.8}\n' + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bedeli okunamıyor"):
        Ledger(tmp_path / "spend.jsonl", cap=1.0)


def test_a_hold_is_on_the_disk_before_the_call_is_sent(tmp_path, monkeypatch):
    import os

    led, synced = Ledger(tmp_path / "spend.jsonl", cap=1.0), []
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(os.fstat(fd).st_size))
    led.hold(lambda left: 0.5, {})
    assert synced == [(tmp_path / "spend.jsonl").stat().st_size]


def test_processes_that_run_at_the_same_time_never_pass_the_cap(tmp_path):
    import subprocess
    import sys

    pytest.importorskip("fcntl")
    code = """
import sys, time
from pathlib import Path
from pusula.annotate import Ledger
folder, me = Path(sys.argv[1]), sys.argv[2]
ledger = Ledger(folder / "spend.jsonl", cap=1.0)
def amount(left):
    time.sleep(0.02)                       # the other processes come in here when the file has no lock
    return 0.1 if left > 0.099 else 0.0
(folder / f"ready{me}").touch()
while len(list(folder.glob("ready*"))) < 4:
    time.sleep(0.005)
while ledger.hold(amount, {})[0]:
    pass
"""
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(i)]) for i in range(4)]
    assert [p.wait(timeout=60) for p in procs] == [0] * 4
    assert Ledger(tmp_path / "spend.jsonl", cap=1.0).total == pytest.approx(1.0)


def test_check_questions_sizes():
    from pusula.annotate import check_questions

    def q(tip, n):
        return {"talimat": "Soru?", "tip": tip, "secenekler": [{"anahtar": f"s{i}", "aciklama": "x"} for i in range(n)]}

    ex, _ = _example()
    good = {"sorular": [q("noul", 0), q("choice", 4), q("choice", 12)]}
    labels, errors = check_questions(ex, good)
    assert errors == [] and set(labels) == {"adhoc_1", "adhoc_2", "adhoc_3"}
    labels, errors = check_questions(ex, {"sorular": [q("noul", 0), q("choice", 4), q("choice", 5)]})
    assert labels == {} and errors


def test_validate_extras_and_specs():
    from pusula.annotate import _jaccard, _shingles, message_specs, validate_extras

    ex, _ = _example(Question(type="noul", instructions="İade istiyor mu?"))
    assert validate_extras(ex, {"ozel": True}) == ({"ozel": "true"}, [])
    assert validate_extras(ex, {})[1] == ["ozel=None"]
    s1, s2 = message_specs(50, seed=3), message_specs(50, seed=3)
    assert s1 == s2 and len({s["path"] for s in s1}) > 20
    assert _jaccard(_shingles("kargom gelmedi hala"), _shingles("kargom gelmedi hala")) == 1.0


def _args(tmp_path, **kw):
    from argparse import Namespace

    return Namespace(**{"inp": str(tmp_path / "in.jsonl"), "a": str(tmp_path / "a.jsonl"), "b": str(tmp_path / "b.jsonl"),
                        "out": str(tmp_path / "out.jsonl"), "ledger": str(tmp_path / "ledger.jsonl"), "cap": 10.0, "seed": 1,
                        "model": "claude-opus-5-6", "effort": "high", "workers": 1, **kw})


def _two_annotators(tmp_path, change, drop=(False, False)):
    """One message labeled by two annotators; ``change`` holds the second one's other answers."""
    from pusula.jsonl import write_examples

    tax = load_taxonomy()
    p = next(iter(tax.intent_paths()))
    labels = {**p.as_labels(), **{n: q.option_keys()[0] for n, q in tax.universal.items()}}
    write_examples(tmp_path / "in.jsonl", [Example(id="m1", state="Kartım kayıp.", questions={})])
    for side, lab, d in (("a", labels, drop[0]), ("b", {**labels, **change}, drop[1])):
        (tmp_path / f"{side}.jsonl").write_text(json.dumps({"id": "m1", "labels": lab, "errors": [], "drop": d}) + "\n",
                                                encoding="utf-8")
    return labels


def _adjudicate(tmp_path, monkeypatch, replies):
    """Runs the adjudicator with these replies; returns its row and the prompts it was sent."""
    from pusula import annotate

    prompts = []

    def call(client, params):
        prompts.append(params["messages"][0]["content"])
        return json.dumps(replies[min(len(prompts), len(replies)) - 1]), {"output_tokens": 10}, "end_turn"

    monkeypatch.setattr(annotate, "make_client", lambda: None)
    monkeypatch.setattr(annotate, "_call", call)
    annotate.adjudicate(_args(tmp_path))
    return json.loads((tmp_path / "out.jsonl").read_text(encoding="utf-8")), prompts


def test_a_question_the_adjudicator_skips_is_asked_again(tmp_path, monkeypatch):
    q = load_taxonomy().universal["guvenlik"].option_keys()
    _two_annotators(tmp_path, {"guvenlik": q[1]})
    row, prompts = _adjudicate(tmp_path, monkeypatch, [{"note": ""}, {"guvenlik": q[2]}])
    assert len(prompts) == 2 and row["labels"]["guvenlik"] == q[2] and row["errors"] == []


def test_a_question_that_stays_unanswered_never_gets_the_first_annotators_answer(tmp_path, monkeypatch):
    _two_annotators(tmp_path, {"guvenlik": load_taxonomy().universal["guvenlik"].option_keys()[1]})
    row, prompts = _adjudicate(tmp_path, monkeypatch, [{"note": ""}])
    assert len(prompts) == 3 and "guvenlik" not in row["labels"] and row["errors"] == ["guvenlik=None"]


def test_drop_by_both_is_final_and_drop_by_one_goes_to_the_adjudicator(tmp_path, monkeypatch):
    change = {"guvenlik": load_taxonomy().universal["guvenlik"].option_keys()[1]}
    _two_annotators(tmp_path, change, drop=(True, True))
    row, prompts = _adjudicate(tmp_path, monkeypatch, [{}])
    assert row["drop"] is True and prompts == []
    (tmp_path / "out.jsonl").unlink()
    _two_annotators(tmp_path, {}, drop=(False, True))
    row, prompts = _adjudicate(tmp_path, monkeypatch, [{"note": ""}, {"drop": True}])
    assert len(prompts) == 2 and "- drop:" in prompts[0] and row["drop"] is True and row["errors"] == []


class _Batches:
    """Stand-in for client.messages.batches: every request succeeds and uses ``output`` tokens."""

    def __init__(self, reply, output):
        self.sent, self.reply, self.output, self.error, self.missing = [], reply, output, None, 0

    def create(self, requests):
        from types import SimpleNamespace

        if self.error:
            raise self.error
        self.sent.append([r["custom_id"] for r in requests])
        return SimpleNamespace(id=f"b{len(self.sent)}")

    def retrieve(self, batch_id):
        from types import SimpleNamespace as S

        n = len(self.sent[int(batch_id[1:]) - 1]) + self.missing
        return S(processing_status="ended", request_counts=S(succeeded=n, errored=0, canceled=0, expired=0))

    def results(self, batch_id):
        from types import SimpleNamespace as S

        for i in self.sent[int(batch_id[1:]) - 1]:
            msg = S(content=[S(type="text", text=self.reply)], usage=S(output_tokens=self.output))
            yield S(custom_id=i, result=S(type="succeeded", message=msg))


def _batch(tmp_path, monkeypatch, cap, output, n=5, error=None, batches=None):
    from types import SimpleNamespace

    from pusula import annotate

    batches = batches or _Batches(json.dumps(_two_annotators(tmp_path, {})), output)
    batches.error = error
    client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    client.with_options = lambda max_retries: client
    monkeypatch.setattr(annotate, "make_client", lambda: client)
    jobs = [(Example(id=f"m{i}", state="Kartım kayıp.", questions={}), "Mesaj") for i in range(n)]
    ledger = annotate.Ledger(tmp_path / "ledger.jsonl", cap)
    done = annotate.run_batch(jobs, "claude-opus-5-6", "Kurallar", str(tmp_path / "out.jsonl"), ledger, "high", "label", poll=0)
    return batches.sent, done, annotate.Ledger(tmp_path / "ledger.jsonl", cap).total


def test_a_batch_never_costs_more_than_the_cap(tmp_path, monkeypatch):
    # one request costs at most 16,000 output tokens at half price: 0.16 USD and a little input
    sent, done, total = _batch(tmp_path, monkeypatch, cap=0.4, output=16000)
    assert sent == [["m0", "m1"]] and done == 2 and 0.31 < total < 0.4


def test_batches_go_on_while_the_real_cost_leaves_room(tmp_path, monkeypatch):
    sent, done, total = _batch(tmp_path, monkeypatch, cap=0.4, output=1000)
    assert [i for b in sent for i in b] == [f"m{i}" for i in range(5)] and len(sent) > 1 and done == 5
    assert abs(total - 5 * 0.01) < 1e-6                                  # the held amounts are released
    assert not (tmp_path / "out.jsonl.batch").exists()


def test_nothing_is_sent_when_the_cap_is_reached(tmp_path, monkeypatch):
    sent, done, total = _batch(tmp_path, monkeypatch, cap=0.1, output=1000)
    assert sent == [] and done == 0 and total == 0


def test_a_cut_batch_is_charged_once_and_in_full(tmp_path, monkeypatch):
    batches = _Batches(json.dumps(_two_annotators(tmp_path, {})), 1000)
    batches.sent = [["m0", "m1", "x9"]]                                  # x9: a message of another sample
    state = tmp_path / "out.jsonl.batch"
    key, _ = Ledger(tmp_path / "ledger.jsonl", 0.6).hold(lambda left: 0.3, {})

    def run(n, hold=key):
        state.write_text(json.dumps({"id": "b1", "hold": hold, "model": "claude-opus-5-6"}))
        return _batch(tmp_path, monkeypatch, cap=0.6, output=1000, n=n, batches=batches)

    batches.missing = 1                                                  # the connection closed before the last result
    with pytest.raises(RuntimeError, match="4 sonuçtan 3"):
        run(2)
    assert state.exists() and Ledger(tmp_path / "ledger.jsonl", 0.6).total == pytest.approx(0.3)
    batches.missing = 0
    sent, done, total = run(2)
    assert done == 2 and len(sent) == 1 and total == pytest.approx(0.03) and not state.exists()
    assert run(0)[2] == pytest.approx(0.03)                              # cut before the state file was deleted
    assert run(0, hold="of another ledger")[2] == pytest.approx(0.06)    # its cost is added, no hold is given back


def test_one_output_file_has_one_batch_run(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    with (tmp_path / "out.jsonl").open("ab") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="başka bir çalıştırma"):
            _batch(tmp_path, monkeypatch, cap=0.9, output=1000)


REFUSED = type("BadRequestError", (Exception,), {"status_code": 400})()


def test_the_hold_of_a_batch_goes_back_only_when_it_was_refused(tmp_path, monkeypatch):
    for error, held in ((REFUSED, False), (TimeoutError(), True)):
        with pytest.raises(type(error)):
            _batch(tmp_path, monkeypatch, cap=0.4, output=1000, error=error)
        assert (Ledger(tmp_path / "ledger.jsonl", 0.4).total > 0.1) is held


def _requests(tmp_path, monkeypatch, cap, call, n=12, workers=4):
    """Runs ``n`` realtime requests; returns the number of rows written and the ledger total."""
    from pusula import annotate

    monkeypatch.setattr(annotate, "make_client", lambda: None)
    monkeypatch.setattr(annotate, "_call", call)
    jobs = [(Example(id=f"m{i}", state="Kartım kayıp.", questions={}), "Mesaj") for i in range(n)]
    ledger = Ledger(tmp_path / "ledger.jsonl", cap)
    done = annotate.run_requests(jobs, "claude-opus-5-6", "Kurallar", str(tmp_path / "out.jsonl"), ledger, "high", workers,
                                 "label", check=lambda ex, out: ({}, []))
    return done, Ledger(tmp_path / "ledger.jsonl", cap).total


def test_parallel_requests_never_pass_the_cap_together(tmp_path, monkeypatch):
    import time

    def call(client, params):
        time.sleep(0.02)
        return reply, {"output_tokens": 16000}, "end_turn"               # 0.32 USD, the most a request can cost

    reply = '{"note": ""}'
    done, total = _requests(tmp_path, monkeypatch, 1.0, call)
    assert done == 3 and total == pytest.approx(0.96)
    reply = "no JSON"                                                    # the first message takes the money that is left
    done, total = _requests(tmp_path, monkeypatch, 1.7, call)
    assert done == 1 and total == pytest.approx(1.6)                     # its paid reply is written, although it is bad


def test_a_request_without_an_answer_keeps_its_hold_and_stops_the_run(tmp_path, monkeypatch):
    calls = []

    def call(client, params, error):
        calls.append(1)
        raise error

    done, total = _requests(tmp_path, monkeypatch, 9.0, lambda c, p: call(c, p, TimeoutError()))
    assert done == 0 and len(calls) == 1 and 0.32 < total < 0.33
    done, total = _requests(tmp_path, monkeypatch, 9.0, lambda c, p: call(c, p, REFUSED))
    assert done == 0 and len(calls) == 13 and total < 0.33               # refused ones cost nothing, the others go on


def test_an_unclear_drop_is_neither_true_nor_false():
    from pusula.annotate import _drop

    assert [_drop({"drop": v}) for v in (True, "false", None, "belki")] == [True, False, False, None]
