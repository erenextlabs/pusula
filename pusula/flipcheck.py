"""Compare paired answers from d3train eval or calibrate predict on one or more eval sets.

    python -m pusula.flipcheck --set gold cand.jsonl ref.jsonl --json flips.json

With --questions, only the selected questions are matched and counted. Each pooled count sums
the corresponding counts across sets. Wins and losses count individual answers that flipped.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial p for the discordant answers."""
    if abs(wins - losses) <= 1:
        return 1.0
    n, k = wins + losses, min(wins, losses)
    # Sum C(n, 0) through C(n, k) using exact integer arithmetic.
    term = tail = 1
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        tail += term
    return 2 * tail / (1 << n)


def _load(path: str, questions: set[str] | None) -> dict[tuple[str, str], dict]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{i}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a prediction object")
            example_id, question = row.get("id"), row.get("q", row.get("name"))
            if not isinstance(example_id, str) or not isinstance(question, str):
                raise ValueError(f"{where}: expected a string id and question (q or name)")
            if questions is not None and question not in questions:
                continue
            key = example_id, question
            where += f", id {example_id!r}, question {question!r}"
            if key in rows:
                raise ValueError(f"{where}: duplicate prediction")
            if "q" in row:
                keys = row.get("keys")
                if (not isinstance(keys, list) or not all(isinstance(k, str) for k in keys)
                        or len(set(keys)) != len(keys) or row.get("gold") not in keys or row.get("pred") not in keys):
                    raise ValueError(f"{where}: expected option keys containing gold and pred")
            else:
                probs, label = row.get("probs"), row.get("label")
                if (not isinstance(probs, list) or type(label) is not int or not 0 <= label < len(probs)
                        or not all(type(p) in (int, float) and -math.inf < p < math.inf for p in probs)):
                    raise ValueError(f"{where}: expected finite probabilities and a valid label index")
            rows[key] = row
    return rows


def _correct(row: dict, other: dict, where: str) -> bool:
    if "q" in row:
        return row["pred"] == row["gold"]
    probs, label = row["probs"], row["label"]
    pred = max(range(len(probs)), key=probs.__getitem__)
    if "q" in other:
        keys, gold = other["keys"], other["gold"]
        if label >= len(keys) or keys[label] != gold:
            raise ValueError(f"{where}: label/gold mismatch (label {label}, keys {keys}, gold {gold!r})")
        if len(probs) != len(keys):
            raise ValueError(f"{where}: {len(probs)} probabilities for {len(keys)} option keys")
        return keys[pred] == gold
    return pred == label


def _compare_set(name: str, cand: dict, ref: dict, allow_missing: bool) -> tuple[dict, dict]:
    cand_only, ref_only = cand.keys() - ref.keys(), ref.keys() - cand.keys()
    if (cand_only or ref_only) and not allow_missing:
        side, missing = ("reference", cand_only) if cand_only else ("candidate", ref_only)
        example_id, question = min(missing)
        raise ValueError(f"set {name!r}: missing in {side}, id {example_id!r}, question {question!r} "
                         f"({len(cand_only)} candidate-only, {len(ref_only)} reference-only)")
    per_question: dict[str, Counter] = defaultdict(Counter)
    for key in cand.keys() & ref.keys():
        example_id, question = key
        c, r = cand[key], ref[key]
        where = f"set {name!r}, id {example_id!r}, question {question!r}"
        if "q" in c and "q" in r:
            if c["gold"] != r["gold"]:
                raise ValueError(f"{where}: gold mismatch (candidate {c['gold']!r}, reference {r['gold']!r})")
            if c["keys"] != r["keys"]:
                raise ValueError(f"{where}: option keys mismatch (candidate {c['keys']}, reference {r['keys']})")
        elif "q" not in c and "q" not in r:
            if c["label"] != r["label"]:
                raise ValueError(f"{where}: label mismatch (candidate {c['label']}, reference {r['label']})")
            if len(c["probs"]) != len(r["probs"]):
                raise ValueError(f"{where}: probability count mismatch "
                                 f"(candidate {len(c['probs'])}, reference {len(r['probs'])})")
        cand_ok, ref_ok = _correct(c, r, where), _correct(r, c, where)
        per_question[question].update(n=1, ref_correct=int(ref_ok), cand_correct=int(cand_ok),
                                     wins=int(cand_ok and not ref_ok), losses=int(ref_ok and not cand_ok))
    return per_question, {"candidate_only": len(cand_only), "reference_only": len(ref_only)}


def _summary(counts: dict[str, Counter]) -> dict:
    def stats(c: Counter) -> dict:
        return {"n": c["n"], "ref_correct": c["ref_correct"], "cand_correct": c["cand_correct"],
                "wins": c["wins"], "losses": c["losses"], "mcnemar_p": mcnemar_p(c["wins"], c["losses"])}

    total = Counter()
    for c in counts.values():
        total.update(c)
    return {"questions": {q: stats(c) for q, c in sorted(counts.items())}, "total": stats(total)}


def compare(sets: list[list[str]], questions: set[str] | None = None, allow_missing: bool = False) -> dict:
    by_set = {}
    pooled: dict[str, Counter] = defaultdict(Counter)
    for name, cand_path, ref_path in sets:
        if name in by_set:
            raise ValueError(f"duplicate set name {name!r}")
        counts, missing = _compare_set(name, _load(cand_path, questions), _load(ref_path, questions), allow_missing)
        by_set[name] = {**_summary(counts), "missing": missing}
        for question, c in counts.items():
            pooled[question].update(c)
    return {"sets": by_set, "pooled": _summary(pooled)}


def _markdown(report: dict) -> str:
    rows = ["| Set | Question | n | Reference correct | Candidate correct | Wins | Losses | McNemar p |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, block in [*report["sets"].items(), ("**Pooled**", report["pooled"])]:
        name = name.replace("|", r"\|")
        for question, s in [*block["questions"].items(), ("**Total**", block["total"])]:
            question = question.replace("|", r"\|")
            rows.append(f"| {name} | {question} | {s['n']} | {s['ref_correct']} | {s['cand_correct']} | "
                        f"{s['wins']} | {s['losses']} | {s['mcnemar_p']:.4g} |")
    return "\n".join(rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", nargs=3, metavar=("NAME", "CAND", "REF"), required=True)
    p.add_argument("--json", type=Path, required=True, help="write the report to this file")
    p.add_argument("--questions", help="compare only these comma-separated question names")
    p.add_argument("--allow-missing", action="store_true", help="skip and count unmatched rows")
    args = p.parse_args(argv)
    questions = None
    if args.questions is not None:
        questions = {q.strip() for q in args.questions.split(",")}
        if "" in questions:
            p.error("--questions requires non-empty question names")
    try:
        report = compare(args.set, questions, args.allow_missing)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(_markdown(report))


if __name__ == "__main__":
    main()
