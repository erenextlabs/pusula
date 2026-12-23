"""Local anonymization of real Turkish messages before they are labeled or evaluated.

Personal data is replaced with synthetic values of the same kind (a valid-looking but fake phone number, a fake
T.C. kimlik no with a correct checksum, a fake name...), not with tags: a message that contained personal data still
reads like one, so the `kisisel_veri` question keeps its meaning. No mapping back to the original is stored.
Everything runs on this machine; nothing is sent anywhere.

    python -m pusula.anonymize --inp raw.jsonl --text-field text --out anon.jsonl --review review.tsv

Detected: e-mail, phone, T.C. kimlik no, IBAN, card number (Luhn), licence plate, URL, @handle, long digit runs
(order/customer/student numbers) and names after a cue word ("adım", "ben", "Sayın", "... Bey/Hanım"). Names elsewhere
and street addresses cannot be found reliably by rules: every line where capitalized words, a lower-case name cue
("adım ali"), an @ or ten digits in a row of groups remain is written to the review file for a person to check before
the data leaves this machine. A fake value is left out only where this module put it. The first word of a sentence and a
word in capitals are listed unless the file mostly writes them in lower case.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import AbstractSet, Iterable, Optional

FIRST = ["Ayşe", "Mehmet", "Zeynep", "Mustafa", "Elif", "Ahmet", "Fatma", "Emre", "Selin", "Burak", "Deniz", "Can"]
LAST = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Aydın", "Öztürk", "Arslan", "Doğan", "Kılıç", "Koç"]

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I)
IBAN = re.compile(r"\bTR(?:[\s.-]?\d){24}\b", re.I)
CARD = re.compile(r"\b(?:\d[ .-]?){13,}")          # may hold more than the card: see card_spans
# a mobile number in any grouping, a landline only in the usual one: other numbers start with 2, 3 or 4 too
PHONE = re.compile(r"(?<!\d)(?:\+?90[\s.-]?)?\(?0?5\d{2}\)?(?:[\s.-]?\d){7}(?!\d)"
                   r"|(?<!\d)(?:\+?90[\s.-]?)?\(?0?[234]\d{2}\)?[\s.-]?\d{3}[\s.-]?\d{2}[\s.-]?\d{2}(?!\d)")
TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
PLATE = re.compile(r"\b(0[1-9]|[1-7]\d|8[01])\s?[A-ZÇĞİÖŞÜ]{1,3}\s?\d{2,4}\b")
HANDLE = re.compile(r"(?<![\w@])@[A-Za-z0-9_.]{2,30}\b")
DIGITS = re.compile(r"(?<!\d)(?<!\d[.,])\d{6,}(?!\d|[.,]\d)")  # not inside 1.234.567 or 12,5; trailing punctuation is fine
NAME_CUE = re.compile(r"(?i:\b(?:adım|ismim|benim adım|ben)\s+)([A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)?)"
                      r"|(?i:\bsayın\s+)([A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)?)"
                      r"|\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]+)\s+(?:Bey|Hanım|bey|hanım)\b")

# What may still be personal data after the replacements, for the person who checks: "adım ali" in lower case ("adım" is
# also a step, so it is not replaced), an address in another form, and ten or more digits in groups.
LEFTOVER = re.compile(r"(?i:\b(?:adım|ismim)\s+)[a-zçğıöşü]{2,}|\S*@\S*|\d(?:[\s./()-]{0,2}\d){9,}")


def luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return total % 10 == 0


def tckn_ok(s: str) -> bool:
    d = [int(c) for c in s]
    if len(d) != 11 or d[0] == 0:
        return False
    d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
    return d[9] == d10 and d[10] == sum(d[:10]) % 10


def fake_tckn(rng: random.Random) -> str:
    while True:
        d = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(8)]
        d10 = ((sum(d[0:9:2]) * 7) - sum(d[1:8:2])) % 10
        d.append(d10)
        d.append(sum(d) % 10)
        s = "".join(map(str, d))
        if tckn_ok(s):
            return s


# Private-use characters around a value that replaced personal data: the review skips exactly these places.
OPEN, CLOSE = "\ue000", "\ue001"
INSERTED = re.compile(f"{OPEN}[^{CLOSE}]*{CLOSE}")
FAKE_PARTS = re.compile(f"({INSERTED.pattern})")       # splits a text into fake values and the rest


def unmark(text: str) -> str:
    return text.replace(OPEN, "").replace(CLOSE, "")


def card_spans(raw: str) -> list[tuple[int, int]]:
    """The valid card numbers in a row of digit groups, each a run of whole groups: a number written next to a card is
    not part of it. Where two runs overlap, the longer one counts."""
    groups = [m.span() for m in re.finditer(r"\d+", raw)]
    runs = []
    for i, (s, _) in enumerate(groups):
        if raw[s] == "0":                              # a phone number; no card starts with 0
            continue
        digits = ""
        for a, e in groups[i:]:
            digits += raw[a:e]
            if len(digits) > 19:
                break
            if len(digits) >= 13 and luhn_ok(digits):
                runs.append((s, e))
    spans: list[tuple[int, int]] = []
    for s, e in sorted(runs, key=lambda r: r[0] - r[1]):
        if all(e <= a or s >= b for a, b in spans):
            spans.append((s, e))
    return sorted(spans)


class Anonymizer:
    """Calling it returns the text with fake values; ``marked`` is the same text with each fake value between OPEN and
    CLOSE, for needs_review."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.counts: dict[str, int] = {}
        self.marked = ""

    def _count(self, kind: str) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def _name(self, real: str = "") -> str:
        """A fake name with as many words as ``real`` and none of its words."""
        words = real.split()
        first, last = (self.rng.choice([n for n in names if n not in words]) for names in (FIRST, LAST))
        return f"{first} {last}" if len(words) > 1 else first

    def __call__(self, text: str) -> str:
        r = self.rng
        text = unmark(text)

        def replace(pattern, repl):
            nonlocal text                              # a later pattern never changes a value that is already fake
            text = "".join(p if p.startswith(OPEN) else pattern.sub(repl, p) for p in FAKE_PARTS.split(text))

        def sub(pattern, kind, make, check=None):
            def repl(m):
                raw = m.group(0)
                if check and not check(re.sub(r"\D", "", raw)):
                    return raw
                self._count(kind)
                return OPEN + make(m) + CLOSE
            replace(pattern, repl)

        sub(EMAIL, "eposta", lambda m: f"{self._name().lower()}{r.randint(10, 99)}@ornek.com.tr")
        sub(URL, "url", lambda m: "https://ornek.com.tr/sayfa")
        sub(IBAN, "iban", lambda m: "TR" + "".join(str(r.randint(0, 9)) for _ in range(24)))

        def card(m):
            raw = m.group(0)
            for s, e in reversed(card_spans(raw)):
                self._count("kart")
                raw = raw[:s] + OPEN + "4" + "".join(str(r.randint(0, 9)) for _ in range(15)) + CLOSE + raw[e:]
            return raw
        replace(CARD, card)
        sub(TCKN, "tckn", lambda m: fake_tckn(r), tckn_ok)
        sub(PHONE, "telefon", lambda m: f"05{r.randint(30, 59)} {r.randint(100, 999)} {r.randint(10, 99)} {r.randint(10, 99)}")
        sub(PLATE, "plaka", lambda m: f"{r.randint(1, 81):02d} {''.join(r.choice('ABCDEFGHJKLMNPRSTUVYZ') for _ in range(2))} {r.randint(100, 999)}")
        sub(HANDLE, "kullanici_adi", lambda m: f"@kullanici{r.randint(100, 999)}")
        sub(DIGITS, "numara", lambda m: "".join(str(r.randint(0, 9)) for _ in m.group(0)))

        def name_repl(m):
            self._count("isim")
            name = next(g for g in m.groups() if g)
            return m.group(0).replace(name, OPEN + self._name(name) + CLOSE)
        replace(NAME_CUE, name_repl)
        self.marked = text
        return unmark(text)


CAPITALIZED = re.compile(r"\b(?:[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}|[A-ZÇĞİÖŞÜ]{3,})\b")
SENTENCE_START = re.compile(r"(?:^|[.!?\n]\s)$")


def tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").casefold()


COMMON_NAMES = {tr_lower(w) for w in FIRST + LAST}


def _capitalized(text: str) -> Iterable[tuple[str, bool]]:
    """Every capitalized word of a text, and whether only its place or an all-capitals style may explain the capital."""
    for m in CAPITALIZED.finditer(text):
        word = m.group(0)
        yield word, word.isupper() or bool(SENTENCE_START.search(text[max(0, m.start() - 2):m.start()]))


def ordinary_words(texts: Iterable[str], at_least: int = 3) -> set[str]:
    """Lower-cased words that ``at_least`` of these texts write in lower case, and more texts than write them with a
    capital inside a sentence: a word of the language ("kargom") and not a name, which people mostly capitalize. In a
    small file few words reach that, so more is listed for the person who checks."""
    lower: Counter[str] = Counter()
    capital: Counter[str] = Counter()
    for text in texts:
        lower.update({w for w in re.findall(r"[^\W\d_]{3,}", text) if w == tr_lower(w)})
        capital.update({tr_lower(w) for w, styled in _capitalized(text) if not styled})
    return {w for w, n in lower.items() if n >= at_least and n > capital[w]}


def needs_review(text: str, ordinary: Optional[AbstractSet[str]] = None) -> list[str]:
    """Capitalized words that may be names, places or companies, and other possible personal data (LEFTOVER), that a
    person should check.

    A value between OPEN and CLOSE was put in by this module and is skipped; a real name that equals a fake one is
    listed. The first word of a sentence and a word in capitals are listed when they are a common name or are missing
    from ``ordinary`` (see ``ordinary_words``); without ``ordinary``, only common names are."""
    text = INSERTED.sub(",", text)
    found = {" ".join(m.group(0).split()) for m in LEFTOVER.finditer(text)}
    for word, styled in _capitalized(text):
        key = tr_lower(word)
        if styled and key not in COMMON_NAMES and (ordinary is None or key in ordinary):
            continue
        found.add(word)
    return sorted(found)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inp", required=True, help="JSONL with one message per line")
    p.add_argument("--text-field", default="text")
    p.add_argument("--out", required=True)
    p.add_argument("--review", required=True, help="TSV of lines a person must check (possible names, places)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    anon = Anonymizer(a.seed)
    with open(a.inp, encoding="utf-8") as f:
        ordinary = ordinary_words(json.loads(line)[a.text_field] for line in f if line.strip())
    n = flagged = 0
    with open(a.out, "w", encoding="utf-8") as out, open(a.review, "w", encoding="utf-8") as rev:
        rev.write("satir\tkontrol_edilecek_kelimeler\tmetin\n")
        for i, line in enumerate(open(a.inp, encoding="utf-8"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row[a.text_field] = anon(row[a.text_field])
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            words = needs_review(anon.marked, ordinary)
            if words:
                flagged += 1
                rev.write(f"{i}\t{', '.join(words)}\t{row[a.text_field][:300].replace(chr(9), ' ')}\n")
    print(json.dumps({"mesaj": n, "insan_kontrolu": flagged, "degistirilen": anon.counts}, ensure_ascii=False))
    Path(a.review).touch()


if __name__ == "__main__":
    main()
