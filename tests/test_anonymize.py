import json
import re

from pusula.anonymize import (
    CLOSE,
    OPEN,
    Anonymizer,
    fake_tckn,
    luhn_ok,
    main,
    needs_review,
    ordinary_words,
    tckn_ok,
    unmark,
)


def test_checksums():
    assert tckn_ok("10000000146") and not tckn_ok("12345678901")
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    import random
    assert all(tckn_ok(fake_tckn(random.Random(i))) for i in range(20))


def test_personal_data_is_replaced_with_fakes():
    a = Anonymizer(seed=1)
    text = ("Merhaba, adım Hasan Kara. TC 10000000146, tel 0532 123 45 67, e-posta hasan.kara@gmail.com, "
            "IBAN TR33 0006 1005 1978 6457 8413 26, kart 4111 1111 1111 1111, sipariş no 98765432, plaka 34 ABC 123. "
            "Ayrıca Mehmet Bey aradı. @hasankara yazdı, https://site.com/x bakın.")
    out = a(text)
    for leaked in ["Hasan Kara", "10000000146", "123 45 67", "hasan.kara@gmail.com", "TR33 0006", "4111 1111",
                   "98765432", "34 ABC 123", "@hasankara", "site.com", "Mehmet Bey"]:
        assert leaked not in out, leaked
    assert re.search(r"\b05\d{2} \d{3} \d{2} \d{2}\b", out) and "@ornek.com.tr" in out   # still reads as personal data
    assert {"tckn", "telefon", "eposta", "iban", "kart", "numara", "plaka", "isim", "kullanici_adi", "url"} <= set(a.counts)


def test_ordinary_numbers_and_text_stay():
    a = Anonymizer()
    text = "Kargom 3 gündür gelmedi, 250 TL ödedim, 2026 yılında aldım."
    assert a(text) == text and a.counts == {}


def test_review_flags_capitalized_words():
    assert "Kadıköy" in needs_review("Paketim dün Kadıköy şubesinde kaldı.")
    assert needs_review("Paketim dün şubede kaldı.") == []


def test_cli(tmp_path):
    inp = tmp_path / "raw.jsonl"
    inp.write_text(json.dumps({"text": "Benim adım Ali Veli, numaram 05551234567.", "id": 1}, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    main(["--inp", str(inp), "--out", str(tmp_path / "anon.jsonl"), "--review", str(tmp_path / "r.tsv")])
    row = json.loads((tmp_path / "anon.jsonl").read_text(encoding="utf-8"))
    assert "Ali Veli" not in row["text"] and "05551234567" not in row["text"] and row["id"] == 1


def test_bey_hanim_keeps_preceding_word():
    out = Anonymizer(seed=2)("Ayrıca Mehmet Bey aradı.")
    assert out.startswith("Ayrıca ") and "Mehmet" not in out and out.endswith(" Bey aradı.")


def test_dotted_phone_and_card_are_replaced():
    a = Anonymizer(seed=3)
    out = a("Numaram 0532.123.45.67, kart 4111.1111.1111.1111, ev 0212.345.67.89.")
    assert not any(s in out for s in ("123.45.67", "4111.1111", "345.67.89"))
    assert a.counts["telefon"] == 2 and a.counts["kart"] == 1


def test_review_lists_a_real_name_that_equals_a_fake_one():
    a = Anonymizer(seed=1)
    out = a("Adım Hasan Kara, paketi komşum Mehmet almış.")
    assert "Hasan" not in out and "Mehmet" in out
    assert out == unmark(a.marked) and needs_review(a.marked) == ["Mehmet"]
    fake = f"{OPEN}Ayşe Kaya{CLOSE}"
    assert needs_review(f"Kargoyu {fake} aldı.") == []
    assert needs_review(f"Kargoyu Ayşe aldı, {fake}2 imzaladı.") == ["Ayşe"]
    assert "Turgut" in needs_review(Anonymizer(1)(f"Paketi {OPEN}Turgut{CLOSE} almış."))     # typed by a user


def test_phone_and_iban_in_any_grouping_are_replaced():
    a = Anonymizer(seed=3)
    out = a("beni 0532 12 34 567 ya da +90 532 1 234 567 numarasından arayın, ibanım tr33-0006-1005-1978-6457-8413-26")
    assert not re.search("34 567|234 567|8413", out) and a.counts == {"telefon": 2, "iban": 1}


def test_review_lists_what_the_rules_cannot_replace():
    for text, found in (("adım ali kaya, beni arayın", "adım ali"), ("tc kimlik numaram 100 000 001 46", "100 000 001 46"),
                        ("mail adresim ali.kaya@[192.0.2.1]", "ali.kaya@[192.0.2.1]")):
        a = Anonymizer(seed=0)
        a(text)
        assert needs_review(a.marked, set()) == [found]
    a = Anonymizer(seed=0)
    a("tel 0532 123 45 67, mail ali@site.com, TC 10000000146, kart 4111 1111 1111 1111")
    assert needs_review(a.marked, {"tel"}) == []                             # the fake values themselves are not listed


def test_a_fake_value_is_not_replaced_again():
    for seed in range(50):
        a = Anonymizer(seed)
        assert tckn_ok(re.search(r"\d+", a("TC 10000000146"))[0]) and a.counts == {"tckn": 1}


def test_a_number_next_to_a_card_does_not_hide_it():
    for text in ("kart 4111 1111 1111 1111.2 kere çekildi", "2 kez 4111-1111-1111-1111 çekildi", "3.4111 1111 1111 1111 1 kart",
                 "2026 4111 1111 1111 1111", "12.05.2026 4111 1111 1111 1111 250.75 TL"):
        a = Anonymizer(seed=4)
        assert "1111" not in a(text) and a.counts["kart"] == 1, text
    a = Anonymizer(seed=4)
    assert not re.search("1111|5555", a("4111 1111 1111 1111 5555 5555 5555 4444")) and a.counts["kart"] == 2


def test_a_fake_name_shares_no_word_with_the_real_one():
    for seed in range(300):
        assert not re.search("Fatma|Aydın", Anonymizer(seed)("Ben Fatma Aydın, kargom gelmedi.")), seed


def test_review_lists_names_at_a_sentence_start_and_in_capitals():
    texts = ["Kargom gelmedi.", "benim kargom nerede, müdür Hasan arasın", "hasan kim?", "kargom yok, kargom", "kargom geç geldi"]
    ordinary = ordinary_words(texts)
    assert "kargom" in ordinary and "hasan" not in ordinary
    assert "turgut" not in ordinary_words(["Turgut aradı.", "TURGUT NEREDE", "turgut turgut turgut"])   # one person's habit
    assert needs_review("Kargom yok. Hasan almış.", ordinary) == ["Hasan"]
    assert needs_review("KARGOM YOK, TURGUT ALMIŞ", ordinary | {"yok", "almış"}) == ["TURGUT"]
    assert needs_review("Mehmet almış.") == ["Mehmet"]


def test_cli_lists_a_name_at_the_start_of_a_message(tmp_path):
    inp = tmp_path / "raw.jsonl"
    texts = ["Turgut paketi almış.", "Paketi almış.", "bana paketi verin", "o paketi gönderin"]
    inp.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts), encoding="utf-8")
    main(["--inp", str(inp), "--out", str(tmp_path / "anon.jsonl"), "--review", str(tmp_path / "r.tsv")])
    review = (tmp_path / "r.tsv").read_text(encoding="utf-8").splitlines()[1:]
    assert [line.split("\t")[:2] for line in review] == [["1", "Turgut"]]
