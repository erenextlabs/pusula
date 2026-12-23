import unicodedata

import pytest

torch = pytest.importorskip("torch")

from pusula import curate  # noqa: E402


def _unit(n, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n, d, generator=g), dim=-1)


def test_dedup_drops_near_duplicates(example):
    emb = _unit(4)
    emb[2] = emb[0]  # exact duplicate of the first
    keep = curate.dedup([example] * 4, emb, threshold=0.95)
    assert keep == [0, 1, 3]


def test_char_ngram_dedup_keeps_same_style_different_messages(example):
    texts = ["merhaba siparisim 3 gundur kargoda gorunmuyor ne zaman gelir",
             "merhaba siparisim 3 gündür kargoda görünmüyor, ne zaman gelir?",
             "merhaba yurt disinda oldugum icin imar durumu sorgusunu yapamiyorum"]
    keep = curate.dedup([example] * 3, curate.char_ngram_vectors(texts), threshold=0.9)
    assert keep == [0, 2]  # the punctuation/diacritics variant is a copy, the other message is not


def test_a_copy_lower_cased_elsewhere_is_found():
    text = "İADE İSTİYORUM, İLGİLENİN"
    assert "\u0307" in text.lower() and curate.near_copies([text.lower(), "kargom gelmedi"], [text], 0.99) == [True, False]


def test_hard_question_mixes_other_subdomains(monkeypatch, example, tax):
    n_intents = len(list(tax.intent_paths()))
    monkeypatch.setattr(curate, "embed", lambda texts, **k: _unit(len(texts), seed=len(texts)))
    ex = example.model_copy(deep=True)
    ex.labels["final"] = dict(ex.labels["generator"])
    added = curate.add_hard_question([ex], _unit(1, seed=99), k=5)
    assert added == 1 and n_intents > 6
    q = ex.questions[curate.HARD_QUESTION]
    true = ex.labels["final"]["niyet"]
    assert true in q.criteria and len(q.criteria) == 6
    own_sub = tax.domains[ex.labels["final"]["alan"]].subdomains[ex.labels["final"]["alt_alan"]].intents
    assert [k for k in q.criteria if k in own_sub] == [true]
    assert ex.labels["final"][curate.HARD_QUESTION] == true


def _final(tax, example, path):
    ex = example.model_copy(deep=True)
    ex.labels["final"] = path.as_labels()
    return ex


def test_derived_questions_describe_the_intent_of_the_right_domain(monkeypatch, example, tax):
    import random

    from pusula import distill

    monkeypatch.setattr(curate, "embed", lambda texts, **k: _unit(len(texts), seed=len(texts)))
    paths = [p for p in tax.intent_paths() if (p.subdomain, p.intent) == ("geri_bildirim", "sikayet")]
    assert len(paths) > 1
    for p in paths:
        want = tax.domains[p.domain].subdomains[p.subdomain].intents[p.intent]
        ex = _final(tax, example, p)
        assert curate.add_hard_question([ex], _unit(1, seed=99), k=5) == 1
        assert distill.add_wide_intent(ex, random.Random(1))
        for name in (curate.HARD_QUESTION, distill.WIDE_QUESTION):
            assert ex.questions[name].criteria["sikayet"] == want
    ex = _final(tax, example, paths[0])
    del ex.labels["final"]["alan"]                                   # an uncertain route gets no derived question
    assert curate.add_hard_question([ex], _unit(1, seed=99), k=5) == 0 and not distill.add_wide_intent(ex, random.Random(1))


def test_near_copies_finds_copies_across_batches():
    refs = [f"{i} numaralı mağazanız bugün neden kapalı acaba" for i in range(5)] + ["Kargom üç gündür gelmedi, neredeyse ağlayacağım"]
    texts = ["Faturam çok yüksek geldi", "kargom uc gundur gelmedi neredeyse aglayacagim!"]
    assert curate.near_copies(texts, refs, 0.9, batch=2) == [False, True]
    assert curate.near_copies(texts, [], 0.9) == [False, False]
    assert curate.near_copies(["İADE İSTİYORUM", "IŞIK YANMIYOR"], ["iade istiyorum", "ışık yanmıyor"], 0.99) == [True, True]
    assert curate.near_copies([unicodedata.normalize("NFD", "İADE İSTİYORUM")], ["iade istiyorum"], 0.99) == [True]


def test_curate_drops_train_copies_of_the_test_split(monkeypatch, tmp_path, example):
    from argparse import Namespace

    from pusula.jsonl import read_examples, write_examples

    monkeypatch.setattr(curate, "embed", lambda texts, **k: _unit(len(texts), seed=len(texts)))
    states = {"train": ["Kargom üç gündür gelmedi, nerede kaldı?", "Faturam bu ay iki kat geldi, inceleyin."],
              "val": ["Şifremi unuttum, giriş yapamıyorum."], "test": ["Kargom üç gündür gelmedi, nerede kaldı"]}
    for split, texts in states.items():
        rows = [example.model_copy(deep=True, update={"id": f"{split}{i}", "state": t}) for i, t in enumerate(texts)]
        for ex in rows:
            ex.labels["final"] = dict(ex.labels["generator"])
        write_examples(tmp_path / "in" / f"{split}.jsonl", rows)
    report = curate.curate(Namespace(data=str(tmp_path / "in"), out=str(tmp_path / "out"), dup=0.9, folds=1, hard_k=3))
    assert [ex.state for ex in read_examples(tmp_path / "out" / "train.jsonl")] == states["train"][1:]
    assert report["train"]["near_val_test"] == 1 and report["test"]["out"] == 1
