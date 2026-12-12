r"""Build and merge ensemble distillation targets from saved predictions.

Build prediction inputs with labels.final as their only label source. If any row
has labels.gold, calibrate predict uses labels.gold for every row in the file.

    python -m pusula.ensemble build --data in.jsonl --spec spec.jsonl --add q1,q2 \
        --extra 100 --seed 7 --out built.jsonl
    # Run pusula.calibrate predict on built.jsonl for each model, then merge.
    python -m pusula.ensemble merge --data built.jsonl --pred a=a.jsonl --pred b=b.jsonl \
        --weights a=2,b=1 --override q2:b=1 --mix q1,q2 --out train.jsonl --stats stats.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Iterator

from .schema import Question, argmax_key

PLACEHOLDER = "ensemble_placeholder"
COUNTS = ("pairs", "placeholder_pairs", "label_changes")


def _read_rows(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _data_rows(path: str) -> list[dict]:
    rows = list(_read_rows(path))
    seen = set()
    for row in rows:
        row_id = row["id"]
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id!r}, questions {list(row['questions'])}")
        seen.add(row_id)
    return rows


def _write_rows(out: str, rows: list[dict]) -> None:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(data: str, spec: str, add: list[str], extra: int, seed: int, out: str) -> None:
    rows = _data_rows(data)
    if not 0 <= extra <= len(rows):
        raise ValueError(f"--extra must be between 0 and {len(rows)}")
    specs = {}
    for row in _read_rows(spec):
        for name in add:
            if name in row["questions"]:
                specs.setdefault(name, row["questions"][name])
    for name in add:
        if name not in specs:
            raise ValueError(f"no spec for question {name!r}")
    first_keys = {name: Question(**q).option_keys()[0] for name, q in specs.items()}

    # Sort the sampling population by id, while keeping the input order for output.
    for row in random.Random(seed).sample(sorted(rows, key=lambda row: row["id"]), extra):
        for name in add:
            if name in row["questions"]:
                continue
            row["questions"][name] = specs[name]
            row.setdefault("labels", {}).setdefault("final", {})[name] = first_keys[name]
            row.setdefault("meta", {}).setdefault(PLACEHOLDER, []).append(name)
    _write_rows(out, rows)


def _assignments(items: list[str], separator: str = "=") -> dict[str, str]:
    assignments = {}
    for item in items:
        name, sep, value = item.partition(separator)
        if not sep or not name.strip() or not value.strip() or name.strip() in assignments:
            raise ValueError(f"invalid or repeated assignment {item!r}")
        assignments[name.strip()] = value.strip()
    return assignments


def _load_preds(model: str, path: str) -> dict:
    preds = {}
    for row in _read_rows(path):
        pair = row["id"], row["name"]
        if pair in preds:
            raise ValueError(f"duplicate prediction in model {model!r}: id {pair[0]!r}, question {pair[1]!r}")
        preds[pair] = row.get("probs")
    return preds


def _weights(spec: str, models: dict[str, str], pairs: dict[str, str | None]) -> dict[str, float]:
    weights = {}
    for model, value in _assignments(spec.split(",")).items():
        if model not in models:
            message = f"unknown model {model!r}"
            if pairs:
                name, row_id = next(iter(pairs.items()))
                context = f"id {row_id!r}, " if row_id is not None else ""
                message += f": {context}question {name!r}"
            raise ValueError(message)
        weight = float(value)
        if not math.isfinite(weight):
            raise ValueError(f"weight for model {model!r} must be finite")
        if weight > 0:
            weights[model] = weight
    if not weights:
        return weights
    scale = max(weights.values())
    scaled = {model: weight / scale for model, weight in weights.items()}
    total = math.fsum(scaled.values())
    return {model: weight / total for model, weight in scaled.items()}


def _mean(preds: dict, weights: dict[str, float], pair: tuple[str, str], count: int) -> list[float]:
    row_id, name = pair
    context = f"id {row_id!r}, question {name!r}"
    if not weights:
        raise ValueError(f"no positive model weights for {context}")
    weighted = []
    for model, weight in weights.items():
        if pair not in preds[model]:
            raise ValueError(f"missing prediction for model {model!r}: {context}")
        probs = preds[model][pair]
        if not isinstance(probs, list) or len(probs) != count:
            raise ValueError(f"expected {count} probabilities from model {model!r}: {context}")
        if (not all(type(p) in (int, float) and 0 <= p <= 1.01 for p in probs)
                or not 0.99 <= math.fsum(probs) <= 1.01):
            raise ValueError(f"invalid probabilities from model {model!r}: {context}")
        weighted.append([weight * p for p in probs])
    return [math.fsum(values) for values in zip(*weighted)]


def merge(data: str, pred: list[str], weights: str, override: list[str], mix: list[str],
          out: str, stats: str) -> None:
    """Report shares of the new labels by question and sum the counts across questions."""
    rows = _data_rows(data)
    by_question = {name: Counter() for name in mix}
    first_ids = {}
    for row in rows:
        final = row.get("labels", {}).get("final", {})
        for name in row.get("meta", {}).get(PLACEHOLDER, []):
            if name not in by_question or name not in final:
                raise ValueError(f"placeholder requires --mix and a final label: id {row['id']!r}, question {name!r}")
        for name in final:
            if name in by_question:
                first_ids.setdefault(name, row["id"])

    models = _assignments(pred)
    overrides = _assignments(override, ":")
    default_pairs = {name: row_id for name, row_id in first_ids.items() if name not in overrides}
    default = _weights(weights, models, default_pairs or first_ids)
    by_weight = {name: _weights(spec, models, {name: first_ids.get(name)}) for name, spec in overrides.items()}
    preds = {model: _load_preds(model, path) for model, path in models.items()}
    counts = {name: dict.fromkeys(COUNTS, 0) for name in by_question}
    for row in rows:
        meta = row.get("meta", {})
        placeholders = set(meta.get(PLACEHOLDER, []))
        final = row.get("labels", {}).get("final", {})
        for name, label in final.items():
            if name not in by_question:
                continue
            q = Question(**row["questions"][name])
            probs = _mean(preds, by_weight.get(name, default), (row["id"], name), len(q.option_keys()))
            best = argmax_key(q, probs)
            row.setdefault("teacher", {})[name] = probs
            final[name] = best
            counts[name]["pairs"] += 1
            counts[name]["placeholder_pairs"] += name in placeholders
            counts[name]["label_changes"] += name not in placeholders and label != best
            by_question[name][best] += 1
        meta.pop(PLACEHOLDER, None)

    report = {"questions": {}, "totals": {key: sum(c[key] for c in counts.values()) for key in COUNTS}}
    for name, labels in by_question.items():
        report["questions"][name] = {
            **counts[name], "new_label_shares": {label: n / counts[name]["pairs"] for label, n in labels.items()},
        }
    stats_path = Path(stats)
    if Path(out).resolve() == stats_path.resolve():
        raise ValueError("--out and --stats must be different files")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    _write_rows(out, rows)
    stats_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build")
    a.add_argument("--data", required=True)
    a.add_argument("--spec", required=True)
    a.add_argument("--add", required=True)
    a.add_argument("--extra", type=int, required=True)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("merge")
    b.add_argument("--data", required=True)
    b.add_argument("--pred", action="extend", nargs="+", required=True)
    b.add_argument("--weights", required=True)
    b.add_argument("--override", action="extend", nargs="+", default=[])
    b.add_argument("--mix", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--stats", required=True)
    args = p.parse_args(argv)
    try:
        if args.cmd == "build":
            build(args.data, args.spec, args.add.split(","), args.extra, args.seed, args.out)
        else:
            merge(args.data, args.pred, args.weights, args.override, args.mix.split(","), args.out, args.stats)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
