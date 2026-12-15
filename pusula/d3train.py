"""Turkish fine-tuning of Decision 3.0 (vllm-sr/d3) with LoRA (BF16) or QLoRA (4-bit), and evaluation.

    # train LoRA adapters + the code readout on the consensus Turkish data
    python -m pusula.d3train train --d3 ~/hf/d3 --data runs/full/final --out runs/full/pusula-d3

    # evaluate (base d3 when --adapter is omitted) on any labeled split, e.g. the gold benchmark
    python -m pusula.d3train eval --d3 ~/hf/d3 --adapter runs/full/pusula-d3/best \
        --data runs/full/gold/gold.jsonl --out runs/full/reports/pusula_d3_gold.json

    # CPU gate before a GPU run (tokenizer only): items build, labels are valid, validation is not empty
    python -m pusula.d3train check --d3 ~/hf/d3 --data runs/full/final --eval runs/full/gold/gold.jsonl

Training is resumable: `<out>/last` holds the adapter, readout, optimizer and step, and a restart skips
the micro-batches already done (batch order is fixed by the seed). Choice options are shown in a random
order per sample so the model learns the options, not their positions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .jsonl import read_examples
from .llm import console
from .schema import Example


@dataclass
class Item:
    name: str
    qtype: str
    ids: list[int]
    label: int          # index of the label among the options as shown
    count: int          # number of options
    soft: Optional[list[float]] = None  # teacher distribution in the shown order (knowledge distillation)
    ref: Optional[tuple] = None  # (position among the pairs, example id, option keys as shown): eval --preds
    anchor: Optional[tuple[list[float], float]] = None  # anchor distribution in the shown order, KL weight


BOOST_MAX = 3.0  # class balance: a rare label value gets at most 3 times its natural share (user decision, 21 Oct 2026)
# The value that means "nothing risky" in each safety question. Every other value is a risky label. A training run whose
# risky share falls far below the earlier release's shares loses safety catches: Pusula 2.1 (12 Nov 2026) saw 2.2 %
# risky guvenlik labels where the Pusula 2.0 rounds saw 3.1 % and 9.5 %, and missed 7 risky items 2.0 had caught.
SAFE_VALUE = {"guvenlik": "guvenli", "can_guvenligi": "yok", "dolandiricilik": "false", "hakaret": "yok",
              "kisisel_veri": "false"}


def rare_first(rows: list, label_source: str, rng: random.Random, share: int, boost: float = BOOST_MAX) -> list:
    """One question name's (example, name) pairs, ordered so that the first `share` rows give the rare label values a
    larger share: the values are filled evenly (water-filling), each up to `boost` times its natural share, ties in a
    random order. A share cut from the front keeps more rows of a rare class (e.g. hakaret) without moving the prior far.

    Only for a fixed option set (one question type, the same options in every row: a template). A name whose options
    differ per row, such as the writer's own questions s1-s3 (choice keys almost all unique, mixed with noul and score),
    is shuffled as in v1.0: balancing by answer string would fill its share with one-off choice keys."""
    rows = list(rows)
    kinds = {(p[0].questions[p[1]].type, tuple(p[0].questions[p[1]].option_keys())) for p in rows}
    if len(kinds) > 1:
        rng.shuffle(rows)
        return rows
    return rare_first_by(rows, lambda p: p[0].labels[label_source][p[1]], rng, share, boost)


def rare_first_by(rows: list, label_of, rng: random.Random, share: int, boost: float = BOOST_MAX) -> list:
    """`rare_first` for any rows of one fixed-option question name: `label_of(row)` gives the row's label value. Used by
    the data builders that sample a name's share themselves (12 Nov 2026: the v2.1 builder sampled every name at
    random and the safety questions lost their rare values, see SAFE_VALUE)."""
    rows = list(rows)
    rng.shuffle(rows)
    n = len(rows)
    if share >= n:
        return rows
    by_label = defaultdict(list)
    for p in rows:  # rows are shuffled: each group is a random sample
        by_label[label_of(p)].append(p)
    cap = {k: min(len(g), math.ceil(boost * share * len(g) / n)) for k, g in by_label.items()}
    order = list(by_label)
    rng.shuffle(order)
    order.sort(key=lambda k: cap[k])  # stable: equal caps keep the random order
    quota, left = {}, share
    for i, k in enumerate(order):
        quota[k] = min(cap[k], left // (len(order) - i))
        left -= quota[k]
    for k in order:  # what the floors left over, to values below their cap (the caps add up to at least share)
        add = min(cap[k] - quota[k], left)
        quota[k] += add
        left -= add
    chosen = [p for k in order for p in by_label[k][: quota[k]]]
    rng.shuffle(chosen)
    return chosen + [p for k in order for p in by_label[k][quota[k]:]]


def save_due(step: int, steps_total: int, save_every: int, save_minutes: float, since_save_s: float):
    """Checkpoint now? True on the step schedule (the same on every rank), "clock" when only the clock says so (ranks
    must agree on that first), False otherwise."""
    if step % save_every == 0 or step == steps_total:
        return True
    return "clock" if save_minutes and since_save_s >= save_minutes * 60 else False


def val_due(step: int, steps_total: int, val_every: int) -> bool:
    """Validate at this save? Always when val_every is 0 (every save, the old behaviour); otherwise only on its own step
    schedule and at the last step, so a clock save only writes the checkpoint (12 Nov 2026: a validation at every
    15-minute save kept the other GPUs waiting, and the v2.1 candidate is the last checkpoint, not the best one)."""
    return not val_every or step % val_every == 0 or step == steps_total


def _balance(a) -> bool | frozenset:
    """Class balance: off (--no-class-balance), only in --balance-only names (31 Oct 2026: natural sampling for the
    routing and urgency priors, rare values first where the rare value is the point, e.g. eksik_bilgi true), or all."""
    if a.balance_only:
        return frozenset(n for n in a.balance_only.split(",") if n)
    return not a.no_class_balance


def risky_shares(pairs: list, label_source: str) -> dict:
    """Risky label share of each safety question (SAFE_VALUE) among the chosen (example, name) pairs. A row whose options
    do not hold the safe value (another question under the same name) is not counted."""
    n, risky = defaultdict(int), defaultdict(int)
    for ex, name in pairs:
        if name in SAFE_VALUE and SAFE_VALUE[name] in ex.questions[name].option_keys():
            n[name] += 1
            risky[name] += ex.labels[label_source][name] != SAFE_VALUE[name]
    return {name: {"n": n[name], "risky": risky[name], "pct": round(100 * risky[name] / n[name], 2)} for name in sorted(n)}


def parse_floors(text: str) -> dict[str, float]:
    """--min-risky "guvenlik=6,hakaret=3.5" -> {"guvenlik": 6.0, "hakaret": 3.5} (percent of the name's training items)."""
    floors = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        name, _, pct = part.partition("=")
        try:
            value = float(pct)
            if name not in SAFE_VALUE or not 0 <= value <= 100:  # also rejects nan (every comparison is False)
                raise ValueError(name)
            floors[name] = value
        except ValueError:
            raise SystemExit(f"--min-risky: '{part}' tanınmadı (ad=yüzde; adlar: {', '.join(SAFE_VALUE)})") from None
    return floors


def floor_problems(shares: dict, floors: dict[str, float]) -> list[str]:
    """A named safety question that is missing from the training items, or whose risky share is below its floor."""
    out = []
    for name, pct in sorted(floors.items()):
        got = shares.get(name)
        if got is None:
            out.append(f"{name}: eğitimde yok (riskli pay alt sınırı %{pct:g})")
        elif 100 * got["risky"] < pct * got["n"]:  # counts, not the rounded percent shown
            out.append(f"{name}: riskli pay %{got['pct']:g} ({got['risky']} / {got['n']}), alt sınır %{pct:g}")
    return out


def select_pairs(examples: list[Example], label_source: str, rng: Optional[random.Random], max_prompts: int = 0,
                 weights: Optional[dict[str, float]] = None, class_balance: bool | frozenset = False) -> list:
    """The (example, name) pairs a run trains on, in training order before tokenization (the first use of `rng`:
    the same seed gives the same pairs here and in `build_items`)."""
    pairs = [(ex, name) for ex in examples for name in ex.labels.get(label_source, {})]
    if max_prompts and len(pairs) > max_prompts and rng is not None:
        # balance question names: a share proportional to each name's weight (default 1), leftovers at random;
        # class_balance: inside a fixed-option name the rare label values get a larger share (see rare_first)
        by_name = defaultdict(list)
        for p in pairs:
            by_name[p[1]].append(p)
        w = {name: (weights or {}).get(name, 1.0) for name in by_name}
        total = sum(w.values())
        chosen, rest = [], []
        for name in sorted(by_name):
            rows = by_name[name]
            share = int(max_prompts * w[name] / total)
            if class_balance is True or (class_balance and name in class_balance):
                rows = rare_first(rows, label_source, rng, share)
            else:
                rng.shuffle(rows)
            chosen += rows[:share]
            rest += rows[share:]
        rng.shuffle(rest)
        pairs = chosen + rest[: max_prompts - len(chosen)]
    return pairs


def parse_min_source(spec: str) -> dict[str, int]:
    """--min-source "kisa_gen=5000,gizli_gen=2500" -> minimum selected training pairs per meta.kaynak (15 Dec 2026: the 15 Dec
    round silently lost the boundary rows that taught the insult rule; a missing source must stop the run before d3 loads)."""
    out = {}
    for part in filter(None, (x.strip() for x in (spec or "").split(","))):
        name, sep, value = part.partition("=")
        try:
            n = int(value)
        except ValueError:
            n = -1
        if not sep or not name.strip() or n < 1:
            raise SystemExit(f"--min-source: '{part}' tanınmadı (kaynak=en az çift sayısı)")
        if name.strip() in out:
            raise SystemExit(f"--min-source: '{name.strip()}' iki kez verildi")
        out[name.strip()] = n
    return out


def source_problems(pairs: list, floors: dict[str, int]) -> tuple[dict[str, int], list[str]]:
    got = {}
    for ex, _ in pairs:
        k = str(ex.meta.get("kaynak", ""))
        got[k] = got.get(k, 0) + 1
    bad = [f"{k}: {got.get(k, 0)} çift, en az {n}" for k, n in sorted(floors.items()) if got.get(k, 0) < n]
    return {k: got.get(k, 0) for k in sorted(floors)}, bad


def load_anchor(a) -> tuple[dict, dict]:
    path = a.anchor_preds
    for k in ("anchor_weight", "anchor_free_weight"):
        weight = getattr(a, k)
        flag = "--" + k.replace("_", "-")
        if not math.isfinite(weight) or weight < 0:
            raise SystemExit(f"{flag}: sonlu ve negatif olmayan bir sayı olmalı")
        if weight > 0 and path is None:
            raise SystemExit(f"{flag}: pozitif ağırlık için --anchor-preds gerekli")
    exempt = parse_exempt(getattr(a, "anchor_exempt", ""))
    if exempt and path is None:
        raise SystemExit("--anchor-exempt: --anchor-preds gerekli")
    if path is None and not a.anchor_free:
        return {}, {}
    settings = {"preds": path, "weight": a.anchor_weight, "free": a.anchor_free, "free_weight": a.anchor_free_weight,
                "sha256": None}
    if exempt:  # only when used: older runs' saved settings (resume check) stay byte-identical
        settings["exempt"] = ",".join(f"{s}:{q}" for s, q in sorted(exempt))
    rows = {}
    if path is not None:
        digest = hashlib.sha256()
        try:
            with Path(path).open("rb") as f:
                for n, line in enumerate(f, 1):
                    digest.update(line)
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        key = row["id"], row["q"]
                        if not all(isinstance(k, str) for k in key):
                            raise ValueError
                    except (ValueError, KeyError, TypeError):
                        raise SystemExit(f"--anchor-preds {path}:{n}: geçersiz tahmin satırı") from None
                    values = row.get("keys"), row.get("p")
                    rows[key] = values if rows.get(key, values) == values else None
        except OSError as e:
            raise SystemExit(f"--anchor-preds {path}: dosya okunamadı ({e.strerror})") from None
        settings["sha256"] = digest.hexdigest()
    return {"anchor": settings}, rows


def parse_exempt(spec: str) -> frozenset:
    """--anchor-exempt "kisa_gen:hakaret,..." -> {("kisa_gen", "hakaret"), ...}: (meta.kaynak, question) pairs that get no
    anchor (15 Dec 2026: rule-labelled boundary rows must raise their margin by hard-label CE, not stay at the start model)."""
    out = set()
    for part in filter(None, (x.strip() for x in (spec or "").split(","))):
        src, sep, q = part.partition(":")
        if not sep or not src.strip() or not q.strip():
            raise SystemExit(f"--anchor-exempt: '{part}' tanınmadı (kaynak:soru)")
        out.add((src.strip(), q.strip()))
    return frozenset(out)


def anchor_targets(pairs: list, meta: dict, rows: dict) -> tuple[dict, dict]:
    settings = meta.get("anchor")
    if not settings or not settings["preds"]:
        return {}, {}
    free = {name.strip() for name in settings["free"].split(",")}
    exempt = parse_exempt(settings.get("exempt", ""))
    targets, matched, required, skipped, exempt_keys = {}, 0, 0, 0, set()
    for ex, name in pairs:
        key = ex.id, name
        if (str(ex.meta.get("kaynak", "")), name) in exempt:
            skipped += 1  # no anchor and no prediction needed
            exempt_keys.add(key)
            continue
        matched += key in rows
        weight = settings["free_weight"] if name in free else settings["weight"]
        if not weight:
            continue
        required += 1
        where = f"--anchor-preds {settings['preds']}: {ex.id}/{name}"
        if key not in rows:
            raise SystemExit(f"{where} için tahmin yok")
        if rows[key] is None:
            raise SystemExit(f"{where} için birbiriyle uyuşmayan tahminler var")
        keys, p = rows[key]
        expected = ex.questions[name].option_keys()
        if (not isinstance(keys, list) or not all(isinstance(k, str) for k in keys)
                or sorted(keys) != sorted(expected)):
            raise SystemExit(f"{where}: seçenek anahtarları uyuşmuyor")
        if (not isinstance(p, list) or len(p) != len(keys)
                or not all(type(v) in (float, int) and 0 <= v <= 1.001 + 1e-9 for v in p)
                or not 0.999 - 1e-9 <= sum(p) <= 1.001 + 1e-9):  # margin: float rounding at the boundary
            raise SystemExit(f"{where}: p sonlu, negatif olmayan olasılıklar içermeli ve toplamı 1 olmalı (tolerans 0.001)")
        total = sum(p)  # eval rounds each probability to five decimals
        targets[key] = ({k: v / total for k, v in zip(keys, p)}, weight)
    shared = sorted(exempt_keys & set(targets))
    if shared:  # targets are keyed by (id, question): a shared key would hand the exempt row an anchor (Codex 15 Dec 2026)
        raise SystemExit(f"--anchor-exempt: muaf ve kilitli çift aynı kimliği taşıyor ({shared[0][0]}/{shared[0][1]})")
    cov = {"selected": len(pairs), "matched": matched, "required": required}
    if exempt:
        cov["exempt"] = skipped
    return targets, cov


def build_items(examples: list[Example], decider, label_source: str, rng: Optional[random.Random],
                max_prompts: int = 0, weights: Optional[dict[str, float]] = None,
                class_balance: bool | frozenset = False, anchors: Optional[dict] = None) -> list[Item]:
    from .d3model import prompt_for, shuffled_order

    pairs = select_pairs(examples, label_source, rng, max_prompts, weights, class_balance)
    if not pairs:
        return []
    prompts, meta = [], []
    for k, (ex, name) in enumerate(pairs):
        q = ex.questions[name]
        keys = q.option_keys()
        order = shuffled_order(q, rng) if rng is not None else None
        label = keys.index(ex.labels[label_source][name])
        shown = order.index(label) if order is not None else label
        prompts.append(prompt_for(decider, ex.state, q, order))
        soft = ex.teacher.get(name)
        if soft is not None and order is not None:
            soft = [soft[i] for i in order]
        ref = (k, ex.id, [keys[i] for i in order] if order is not None else list(keys))
        target = anchors.get((ex.id, name)) if anchors else None
        anchor = ([target[0][key] for key in ref[2]], target[1]) if target else None
        meta.append((name, q.type, shown, len(keys), soft, ref, anchor))
    ids = decider.encode(prompts)
    return [Item(n, t, i, lab, c, s, r, a) for i, (n, t, lab, c, s, r, a) in zip(ids, meta)]


def smoothed_ce(logits, labels, counts, eps: float):
    """Cross-entropy with label smoothing spread over each question's OWN options only.

    torch's built-in label_smoothing also puts mass on the padded (-1e4) codes of shorter questions, which
    explodes the loss and pushes every real code down."""
    import torch

    logp = torch.log_softmax(logits.float(), dim=-1)
    valid = torch.arange(logits.shape[1], device=logits.device)[None] < torch.as_tensor(counts, device=logits.device)[:, None]
    nll = -logp.gather(1, labels[:, None]).squeeze(1)
    smooth = -(logp.masked_fill(~valid, 0.0).sum(1) / valid.sum(1))
    return ((1 - eps) * nll + eps * smooth).mean()


def distill_kl(logits, batch):
    """KL(teacher || student) over each question's own options, for the items that carry a teacher distribution."""
    import torch

    rows = [r for r, it in enumerate(batch) if it.soft is not None]
    if not rows:
        return logits.sum() * 0.0
    k = logits.shape[1]
    target = torch.zeros((len(rows), k), device=logits.device)
    for j, r in enumerate(rows):
        target[j, : batch[r].count] = torch.as_tensor(batch[r].soft, device=logits.device)
    logp = torch.log_softmax(logits[rows].float(), dim=-1)
    valid = target > 0
    return (target[valid] * (target[valid].log() - logp[valid])).sum() / len(rows)


def anchor_loss(logits, batch):
    """Weighted KL over the whole batch, plus the unweighted sum and count for logging."""
    import torch

    rows = [r for r, it in enumerate(batch) if it.anchor is not None]
    if not rows:
        zero = logits.new_zeros(())
        return zero, zero, 0
    k = logits.shape[1]
    probs, weights = zip(*(batch[r].anchor for r in rows))
    target = torch.tensor([p + [0.0] * (k - len(p)) for p in probs], device=logits.device, dtype=torch.float32)
    counts = torch.tensor([batch[r].count for r in rows], device=logits.device)
    valid = torch.arange(k, device=logits.device)[None] < counts[:, None]
    logp = torch.log_softmax(logits[rows].float().masked_fill(~valid, -torch.inf), dim=-1)
    kl = (torch.xlogy(target, target) - target * logp.masked_fill(target == 0, 0.0)).sum(-1)
    w = target.new_tensor(weights)
    return (w * kl).sum() / len(batch), kl.detach().sum(), len(rows)


def micro_batches(items: list[Item], token_budget: int, rng: Optional[random.Random]) -> list[list[Item]]:
    rows = list(items)
    if rng is not None:
        rng.shuffle(rows)
    batches = []
    for c in range(0, len(rows), 2048):
        part = sorted(rows[c:c + 2048], key=lambda it: len(it.ids))
        cur, width = [], 0
        for it in part:
            w = max(width, len(it.ids))
            if cur and w * (len(cur) + 1) > token_budget:
                batches.append(cur)
                cur, w = [], len(it.ids)
            cur.append(it)
            width = w
        if cur:
            batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def evaluate(decider, items: list[Item], token_budget: int, rank: int = 0, world: int = 1, dist=None,
             preds: Optional[list] = None) -> dict:
    """Accuracy and ECE. With world > 1 (training validation, 12 Nov 2026) every rank builds the same micro-batches and
    scores every world-th one, then the rows are gathered and put back in the single-GPU order: each batch holds the same
    questions as on one GPU, so the numbers are the same while all training GPUs work (before: rank 0 alone, others waited).
    `preds` (a list, eval --preds, 15 Nov 2026): one row per question is appended, see `pred_rows`."""
    import torch

    batches = micro_batches(items, token_budget, None)
    rows = []  # (batch index, position, name, ok, confidence)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for bi in range(rank, len(batches), world):
            batch = batches[bi]
            probs = torch.softmax(decider.logits([it.ids for it in batch], [it.count for it in batch]), dim=-1)
            for j, (it, p) in enumerate(zip(batch, probs)):
                top = int(p.argmax().item())
                # only the item's own options: a batch with more options pads the rest (-1e4 logits, probability ~0)
                pr = (it.ref, it.label, top, [round(v, 5) for v in p[:it.count].float().tolist()]) if preds is not None else None
                rows.append((bi, j, it.name, int(top == it.label), p.max().item(), pr))
    if world > 1:
        parts: list = [None] * world
        dist.all_gather_object(parts, rows)
        rows = sorted((r for part in parts for r in part), key=lambda r: (r[0], r[1]))
    per_q: dict[str, list[int]] = defaultdict(list)
    conf, ok_all = [], []
    for _, _, name, ok, c, _ in rows:
        per_q[name].append(ok)
        conf.append(c)
        ok_all.append(ok)
    acc = {k: round(sum(v) / len(v), 4) for k, v in sorted(per_q.items())}
    bins, ece = 15, 0.0
    for b in range(bins):
        sel = [i for i, c in enumerate(conf) if b / bins < c <= (b + 1) / bins]
        if sel:
            ece += len(sel) / len(conf) * abs(sum(ok_all[i] for i in sel) / len(sel) - sum(conf[i] for i in sel) / len(sel))
    if preds is not None:
        preds.extend(pred_rows(rows))
    return {"n": len(ok_all), "macro_acc": round(sum(acc.values()) / max(len(acc), 1), 4),
            "micro_acc": round(sum(ok_all) / max(len(ok_all), 1), 4), "ece": round(ece, 4), "acc": acc}


def pred_rows(rows: list) -> list[dict]:
    """Per-question predictions in item order (messages in file order, each message's label keys in order): option
    keys as shown, gold key, predicted key (argmax), its probability and every option's probability."""
    out = []
    for _, _, name, _, conf, (ref, label, top, p) in rows:
        if ref is None:
            raise ValueError("eval --preds needs items made by build_items")
        k, ex_id, keys = ref
        out.append({"item": k, "id": ex_id, "q": name, "gold": keys[label], "pred": keys[top], "conf": round(conf, 5),
                    "keys": keys, "p": p})
    return sorted(out, key=lambda r: r["item"])


def val_set(examples: list[Example], decider, seed: int, max_val: int) -> list[Item]:
    """Validation items: options in a fixed-seed shuffled order (a writer that puts its target first must not reward a
    first-option habit), then a fixed subset so every evaluation is comparable."""
    items = build_items(examples, decider, "final", random.Random(seed + 1000))
    if max_val and len(items) > max_val:
        items = random.Random(0).sample(items, max_val)
    return items


class TokenizerDecider:
    """What build_items needs (tokenizer, codes, encode) without the d3 weights: a CPU gate before a GPU run."""

    def __init__(self, model_dir: str):
        from transformers import AutoTokenizer

        from .d3model import PREFIX_BIDIR, load_format

        fmt = load_format(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.codes = fmt.codes
        self.layout = fmt.layout
        self.blocked = fmt.attention_mode == PREFIX_BIDIR

    def encode(self, prompts):
        from .d3model import encode_prompts

        return encode_prompts(self.tokenizer, prompts, self.layout, self.blocked)


def run_check(a) -> None:
    """CPU gate: the training and evaluation items build exactly as `train` / `eval` build them (labels valid,
    validation not empty). Exits non-zero on any problem; lengths over the token budgets are reported (an item
    longer than the budget runs as a batch of its own)."""
    anchor_meta, rows = load_anchor(a)
    if a.anchor_preds and not a.data:
        raise SystemExit("--anchor-preds kapsamı için --data gerekli")
    decider = TokenizerDecider(a.d3)
    report, problems = {}, []

    def lengths(name, items, budget):
        lens = sorted(len(it.ids) for it in items)
        report[name] = {"items": len(items), "max_tokens": lens[-1] if lens else 0,
                        "mean_tokens": round(sum(lens) / max(len(lens), 1), 1),
                        "over_budget": sum(x > budget for x in lens)}

    floors = parse_floors(a.min_risky)
    src_floors = parse_min_source(a.min_source)
    if floors and not a.data:
        problems.append("--min-risky --data olmadan denetlenemez")
    if src_floors and not a.data:
        problems.append("--min-source --data olmadan denetlenemez")
    if a.data:
        weights = {name: a.focus_weight for name in a.focus.split(",") if name} if a.focus else None
        try:
            train_ex = read_examples(Path(a.data) / "train.jsonl")
            pairs = select_pairs(train_ex, "final", random.Random(a.seed), a.max_prompts, weights, _balance(a))
            shares = risky_shares(pairs, "final")
            _, coverage = anchor_targets(pairs, anchor_meta, rows)
            train_items = build_items(train_ex, decider, "final", random.Random(a.seed), a.max_prompts, weights,
                                      _balance(a))
            val_items = val_set(read_examples(Path(a.data) / "val.jsonl"), decider, a.seed, a.max_val)
        except Exception as e:  # noqa: BLE001 - every failure is a gate failure, reported with its cause
            problems.append(f"{a.data}: {type(e).__name__}: {e}")
        else:
            report["safety_risky_pct"] = shares
            if coverage:
                report["anchor_coverage"] = coverage
            problems += floor_problems(shares, floors)
            if src_floors:
                report["source_pairs"], bad_src = source_problems(pairs, src_floors)
                problems += [f"--min-source {b}" for b in bad_src]
            lengths("train", train_items, a.token_budget)
            lengths("val", val_items, a.token_budget)
            if not val_items:
                problems.append(f"{a.data}/val.jsonl: doğrulama sorusu yok")
            if a.focus:
                seen = {it.name for it in train_items}
                missing = [n for n in a.focus.split(",") if n and n not in seen]
                if missing:
                    report["focus_missing"] = missing  # a warning: the share goes to the other names
    for f in a.eval or []:
        try:
            examples = read_examples(f)
            source = "gold" if any("gold" in ex.labels for ex in examples) else "final"
            items = build_items(examples, decider, source, None)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{f}: {type(e).__name__}: {e}")
            continue
        lengths(Path(f).name, items, a.eval_token_budget)
        if not items:
            problems.append(f"{f}: etiketli soru yok")
    report["problems"] = problems
    print(json.dumps(report, ensure_ascii=False))
    if problems:
        raise SystemExit(1)


def _precision(a) -> Optional[bool]:
    return {"4bit": True, "bf16": False}.get(a.precision)  # "auto" -> None (decided by GPU memory)


def _dist():
    """(rank, world, device) — torchrun sets RANK/WORLD_SIZE/LOCAL_RANK; plain python runs single-GPU."""
    import os

    import torch
    import torch.distributed as dist

    world = int(os.getenv("WORLD_SIZE", "1"))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    local = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    return (dist.get_rank() if world > 1 else 0), world, f"cuda:{local}"


def _swap_in(tmp: Path, dst: Path) -> None:
    """Moves a fully written checkpoint folder into place: a kill at any point leaves ``dst`` or ``dst.old`` complete."""
    old = dst.with_name(dst.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if dst.exists():
        dst.rename(old)
    tmp.rename(dst)
    shutil.rmtree(old, ignore_errors=True)


def _recover(dst: Path) -> None:
    """Undoes a save that was cut between the two renames of ``_swap_in``; drops a half-written ``.tmp``."""
    old, tmp = dst.with_name(dst.name + ".old"), dst.with_name(dst.name + ".tmp")
    if not dst.exists() and old.exists():
        old.rename(dst)
    elif old.exists():
        shutil.rmtree(old)
    if tmp.exists():
        shutil.rmtree(tmp)


def _fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    return path


def keep_copy(decider, keep_dir: Path, step: int, anchor_meta: Optional[dict] = None) -> Optional[Path]:
    """A lasting copy of this checkpoint's adapter (LoRA + readout, no optimizer state) as ``<keep_dir>/adim_<step>``, for
    weight averaging and per-checkpoint evaluation (12 Dec 2026, Pusula 2.1 short extra training): ``last`` and ``best`` are
    overwritten. Written to ``.tmp`` and renamed, so a folder without the suffix is complete; a copy that already exists (a
    resumed run saving the same step again) is kept as it is."""
    keep_dir.mkdir(parents=True, exist_ok=True)
    dst = keep_dir / f"adim_{step:05d}"
    if dst.exists():
        return None
    tmp = _fresh(keep_dir / f"adim_{step:05d}.tmp")
    decider.save_adapter(tmp, {"step": step, **(anchor_meta or {})})
    tmp.rename(dst)
    return dst


def params_digest(params) -> int:
    """63-bit digest of the exact values of `params` (fp32 view, so bf16 and fp32 hash the same way)."""
    import hashlib

    import torch

    h = hashlib.sha256()
    with torch.no_grad():
        for p in params:
            h.update(p.detach().to(dtype=torch.float32, device="cpu").numpy().tobytes())
    return int.from_bytes(h.digest()[:8], "big") >> 1


def sync_params(dist, params) -> None:
    """Every rank takes rank 0's values. A fresh LoRA starts from random weights that differ per process, and the
    optimizer only all-reduces gradients: without this each GPU would train a different model."""
    for p in params:
        dist.broadcast(p.data, src=0)


def params_in_sync(dist, params, device) -> bool:
    """True when all ranks hold bit-identical trainable values."""
    import torch

    lo = torch.tensor([params_digest(params)], dtype=torch.long, device=device)
    hi = lo.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    return lo.item() == hi.item()


def train(a) -> None:
    """Single- or multi-GPU (torchrun --nproc-per-node N): every GPU holds a full d3 copy, each optimizer
    step's micro-batches are split across GPUs and the LoRA/readout gradients are averaged."""
    if a.val_every and a.val_every % a.save_every:  # before any GPU work
        raise SystemExit(f"--val-every {a.val_every} --save-every {a.save_every} katı olmalı (doğrulama yalnız kayıtta yapılır)")
    floors = parse_floors(a.min_risky)
    src_floors = parse_min_source(a.min_source)
    if a.anchor_exempt and a.distill_alpha < 1.0:  # exempt rows must learn the hard label only (Codex 15 Dec 2026)
        raise SystemExit("--anchor-exempt --distill-alpha < 1 ile birlikte kullanılamaz")
    anchor_meta, rows = load_anchor(a)
    train_ex, val_ex = read_examples(Path(a.data) / "train.jsonl"), read_examples(Path(a.data) / "val.jsonl")
    weights = {name: a.focus_weight for name in a.focus.split(",") if name} if a.focus else None
    pairs = select_pairs(train_ex, "final", random.Random(a.seed), a.max_prompts, weights, _balance(a))
    anchors, coverage = anchor_targets(pairs, anchor_meta, rows)
    shares = risky_shares(pairs, "final")  # build_items picks the same pairs with the same seed
    src_got, src_bad = source_problems(pairs, src_floors)
    del pairs, rows
    import torch
    import torch.distributed as dist

    from .d3model import D3Decider

    rank, world, device = _dist()
    main = rank == 0
    say = console.print if main else (lambda *x, **k: None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last"
    if main:  # a save cut by a kill: the previous complete checkpoint is used
        _recover(out / "best")
        _recover(last)
    if world > 1:
        dist.barrier()
    resume = (last / "trainer_state.json").exists() and not a.bench
    start = str(last) if resume else a.init_adapter  # continue from a trained Pusula adapter (e.g. v1 -> v2)
    if resume:
        state = json.loads((last / "trainer_state.json").read_text())
        if state.get("anchor") != anchor_meta.get("anchor"):
            raise SystemExit(f"{last}: referans ayarları veya --anchor-preds SHA256 değeri kayıtla uyuşmuyor")
    if not a.bench and not any(ex.labels.get("final") for ex in val_ex):  # before d3 is loaded (GPU time)
        raise SystemExit(f"{Path(a.data) / 'val.jsonl'}: etiketli doğrulama sorusu yok; en iyi kayıt seçilemez")
    if coverage:
        say(f"referans tahminleri: {coverage['matched']}/{coverage['selected']} eşleşme, {coverage['required']} gerekli"
            + (f", {coverage['exempt']} muaf" if "exempt" in coverage else ""))
    say("güvenlik riskli payı: " + (", ".join(f"{k} %{v['pct']:g} ({v['risky']}/{v['n']})" for k, v in shares.items()) or "yok"))
    bad = floor_problems(shares, floors)
    if bad:  # before d3 is loaded (GPU time)
        raise SystemExit("güvenlik riskli payı alt sınırın altında: " + "; ".join(bad))
    if src_floors:
        say("kaynak çiftleri: " + ", ".join(f"{k} {v}" for k, v in src_got.items()))
    if src_bad:  # before d3 is loaded (GPU time)
        raise SystemExit("--min-source: eğitim kaynağı eksik: " + "; ".join(src_bad))
    decider = D3Decider.load(a.d3, adapter=start, lora_rank=a.lora_rank,
                             gradient_checkpointing=not a.no_grad_ckpt, load_in_4bit=_precision(a), device=device)
    decider.readout.requires_grad_(True)
    if world > 1:  # a resumed or --init-adapter run loads the same values on every rank; a fresh LoRA does not
        sync_params(dist, [p for p in decider.backbone.parameters() if p.requires_grad] + [decider.readout])
    rng = random.Random(a.seed)
    t0 = time.time()
    train_items = build_items(train_ex, decider, "final", rng, a.max_prompts, weights, _balance(a), anchors)
    val_items = val_set(val_ex, decider, a.seed, a.max_val)
    say(f"[cyan]{len(train_items)} eğitim / {len(val_items)} doğrulama sorusu "
        f"({time.time() - t0:.0f}s tokenizasyon), {world} GPU[/cyan]")

    params = [p for p in decider.backbone.parameters() if p.requires_grad] + [decider.readout]
    opt = torch.optim.AdamW([{"params": params[:-1], "lr": a.lr}, {"params": [decider.readout], "lr": a.readout_lr}],
                            weight_decay=0.0)
    epochs_batches = [micro_batches(train_items, a.token_budget, random.Random(a.seed + e)) for e in range(a.epochs)]
    schedule = [b for eb in epochs_batches for b in eb]
    steps_total = math.ceil(len(schedule) / a.accum)
    warmup = max(1, int(a.warmup_frac * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * max(
        0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total)))))
    step, best = 0, -1.0
    bad = skipped = 0  # non-finite micro-batch losses (all GPUs) / optimizer steps skipped for non-finite gradients; kept across resume
    if resume:
        saved = (state.get("token_budget", a.token_budget), state.get("accum", a.accum))
        if saved != (a.token_budget, a.accum):  # the step counter is an index into a schedule these two values define
            raise SystemExit(f"{last}: kayıt token bütçesi/accum {saved} ile yazıldı, bu çalıştırma {(a.token_budget, a.accum)}")
        step, best = state["step"], state.get("best", -1.0)
        bad, skipped = state.get("bad", 0), state.get("skipped", 0)
        opt.load_state_dict(torch.load(last / "optimizer.pt", map_location="cpu"))
        sched.load_state_dict(torch.load(last / "scheduler.pt", map_location="cpu"))
        say(f"[yellow]Kaldığı yerden devam: adım {step}/{steps_total}[/yellow]")
        if a.keep_dir and main:  # a save cut between `last` and its kept copy: `last` holds exactly this step (Codex 12 Dec 2026)
            keep_copy(decider, Path(a.keep_dir), step, anchor_meta)
    saved_step, stopped = step, False  # the last step with a checkpoint (a resumed run starts from one); --stop-file
    say(f"[cyan]{steps_total} adım ({a.accum} mikro-batch/adım), {len(schedule)} mikro-batch[/cyan]")

    if world > 1 and not params_in_sync(dist, params, decider.device):
        raise SystemExit("kartlar aynı parametrelerle başlamadı")
    decider.backbone.train()
    log = (out / "train_log.jsonl").open("a", encoding="utf-8") if main else None
    running, t_step = 0.0, time.time()
    running_kl, running_anchored = 0.0, 0
    logged = step  # the last logged step: the final interval may be shorter than --log-every (Codex 12 Dec 2026)
    t_save = t_step
    bench_tokens, t_bench = 0, 0.0
    while step < steps_total:
        step_batches = schedule[step * a.accum:(step + 1) * a.accum]
        if a.bench and step == 1:  # the first step warms up kernels and the allocator
            torch.cuda.synchronize()
            t_bench = time.time()
            torch.cuda.reset_peak_memory_stats()
        if a.bench and step >= 1:
            bench_tokens += sum(len(it.ids) for b in step_batches for it in b)  # real tokens, all GPUs
        step_loss, step_bad, step_kl, step_anchored = 0.0, 0, 0.0, 0
        for batch in step_batches[rank::world]:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = decider.logits([it.ids for it in batch], [it.count for it in batch])
            labels = torch.tensor([it.label for it in batch], device=decider.device)
            loss = smoothed_ce(logits, labels, [it.count for it in batch], a.label_smoothing)
            if a.distill_alpha < 1.0:
                loss = a.distill_alpha * loss + (1 - a.distill_alpha) * distill_kl(logits, batch)
            if anchors:
                penalty, kl, anchored = anchor_loss(logits, batch)
                if anchored:
                    loss = loss + penalty
            if not torch.isfinite(loss):  # one bad micro-batch must not poison the weights
                step_bad += 1
                continue
            (loss / len(step_batches)).backward()
            step_loss += loss.item() / len(step_batches)
            if anchors and anchored:
                step_kl += kl.item()
                step_anchored += anchored
        if world > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)  # sum of per-GPU partial means = mean over the step's micro-batches
            stats = [step_loss, float(step_bad)]
            if anchors:
                stats += [step_kl, float(step_anchored)]
            t = torch.tensor(stats, device=decider.device)
            dist.all_reduce(t)  # only this step's partial losses: the running sum must not be reduced again
            step_loss, step_bad = t[0].item(), int(round(t[1].item()))
            if anchors:
                step_kl, step_anchored = t[2:].tolist()
        bad += step_bad
        running += step_loss
        running_kl += step_kl
        running_anchored += step_anchored
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(norm):  # same decision on every GPU: gradients were all-reduced
            opt.step()
        else:
            skipped += 1
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if world > 1 and step == 1 and not params_in_sync(dist, params, decider.device):
            raise SystemExit("kartlar ilk adımdan sonra ayrıştı")
        if a.bench and step == a.bench + 1:
            torch.cuda.synchronize()
            dt = time.time() - t_bench
            res = {"grad_ckpt": not a.no_grad_ckpt, "token_budget": a.token_budget, "accum": a.accum,
                   "tokens_per_s": round(bench_tokens / dt), "s_per_step": round(dt / a.bench, 2),
                   "est_hours": round(dt / a.bench * steps_total / 3600, 2),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            say(json.dumps(res))
            if main:
                with (out / "bench.jsonl").open("a") as f:
                    f.write(json.dumps(res) + "\n")
            break
        if step % a.log_every == 0 or step == steps_total:
            n = step - logged
            rate = n / (time.time() - t_step)
            mean_kl = running_kl / max(running_anchored, 1)
            anchor_log = {"anchor_kl": mean_kl} if coverage else {}
            say(f"adım {step}/{steps_total} loss {running / n:.4f} ({rate:.2f} adım/s)"
                + (f" anchor_kl {mean_kl:.4f}" if coverage else "")
                + (f" [yellow]atlanan: {bad} mikro-batch, {skipped} adım[/yellow]" if bad or skipped else ""))
            if main:
                log.write(json.dumps({"step": step, "loss": running / n, "bad": bad, "skipped": skipped,
                                      **anchor_log}) + "\n")
                log.flush()
            running, t_step, logged = 0.0, time.time(), step
            running_kl, running_anchored = 0.0, 0
        due = save_due(step, steps_total, a.save_every, 0 if a.bench else a.save_minutes, time.time() - t_save)
        if world > 1 and a.save_minutes and not a.bench and due is not True:
            # the clocks of the ranks may disagree: all ranks reach this line together (the step schedule is shared)
            # and take the same branch (the barrier below)
            flag = torch.tensor([float(due == "clock")], device=decider.device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            due = flag.item() > 0
        if not a.bench and due:
            t_save = time.time()
            saved_step = step
            if val_due(step, steps_total, a.val_every):  # every rank takes this branch (due and the schedule are shared)
                decider.backbone.eval()
                m = evaluate(decider, val_items, a.val_token_budget or a.token_budget, rank, world, dist)
                decider.backbone.train()
                if main:
                    say(f"[bold]adım {step}[/bold] val macro_acc {m['macro_acc']:.4f} ece {m['ece']:.4f}")
                    log.write(json.dumps({"step": step, "val": m}, ensure_ascii=False) + "\n")
                    log.flush()
                if m["macro_acc"] > best:  # same m on every rank; written to <name>.tmp, then swapped in
                    best = m["macro_acc"]
                    if main:
                        tmp = _fresh(out / "best.tmp")
                        decider.save_adapter(tmp, {"step": step, "val": m, **anchor_meta})
                        _swap_in(tmp, out / "best")
            elif main:
                say(f"adım {step} kayıt (doğrulama yok)")
            if main:
                tmp = _fresh(out / "last.tmp")
                decider.save_adapter(tmp, {"step": step, **anchor_meta})
                torch.save(opt.state_dict(), tmp / "optimizer.pt")
                torch.save(sched.state_dict(), tmp / "scheduler.pt")
                (tmp / "trainer_state.json").write_text(json.dumps({"step": step, "best": best, "token_budget": a.token_budget, "accum": a.accum,
                                                                   "bad": bad, "skipped": skipped, **anchor_meta}))
                _swap_in(tmp, last)
                if a.keep_dir:
                    keep_copy(decider, Path(a.keep_dir), step, anchor_meta)
            if world > 1:
                dist.barrier()
        if a.stop_file and not a.bench:
            # early stop asked from outside (16 Dec 2026, insan_uzak.sh): the run ends cleanly and DONE names the last
            # checkpoint, so the caller evaluates and selects only saved steps. The file can appear between two ranks'
            # checks: every rank takes the same decision
            stop = Path(a.stop_file).exists()
            if world > 1:
                flag = torch.tensor([float(stop)], device=decider.device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                stop = flag.item() > 0
            if stop:
                stopped = True
                say(f"[yellow]durma dosyası görüldü ({a.stop_file}): eğitim adım {step}'de bitti, son kayıt adım {saved_step}[/yellow]")
                break
    if main and not a.bench:
        (out / "DONE").write_text(json.dumps({"steps": saved_step if stopped else step, "best_val_macro_acc": best, "bad": bad,
                                             "skipped": skipped, **anchor_meta, **({"stopped": True} if stopped else {})}))
        say(f"[green]✓ Bitti: en iyi val macro_acc {best:.4f} → {out / 'best'}[/green]")
    if world > 1:
        dist.destroy_process_group()


def run_eval(a) -> None:
    import os

    import torch
    import torch.distributed as dist

    from .d3model import D3Decider

    # torchrun (12 Nov 2026): every GPU scores every world-th micro-batch of each set, rank 0 writes the reports; the
    # batches are the ones a single GPU builds, so the numbers are the same (evaluate). Plain python: one GPU, as before.
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank, device = 0, ("cuda:0" if torch.cuda.is_available() else "cpu")
    if world > 1:
        rank, world, device = _dist()
    if len(a.data) != len(a.out) or (a.preds and len(a.preds) != len(a.data)):
        raise SystemExit(f"--data ({len(a.data)}), --out ({len(a.out)}) and --preds must pair up")
    # one model load for every set (30 Oct 2026: a load per set cost ~3 min each, ~half of the evaluation time)
    decider = D3Decider.load(a.d3, adapter=a.adapter, load_in_4bit=_precision(a), device=device)
    decider.backbone.eval()
    for i, (data, out_path) in enumerate(zip(a.data, a.out)):
        examples = read_examples(data)
        source = a.label_source or ("gold" if any("gold" in ex.labels for ex in examples) else "final")
        items = build_items(examples, decider, source, None)
        preds = [] if a.preds else None
        report = {"model": "pusula-d3" if a.adapter else "d3-base", "adapter": a.adapter, "data": data,
                  "reference": source,
                  **evaluate(decider, items, a.token_budget, rank, world, dist if world > 1 else None, preds)}
        if rank != 0:
            continue
        # atomic: a run cut while writing must not leave a partial file that the next run takes as done;
        # predictions first, so a finished report means its predictions are there too
        if preds is not None:
            _write_atomic(Path(a.preds[i]), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in preds))
        out = Path(out_path)
        _write_atomic(out, json.dumps(report, ensure_ascii=False, indent=2))
        console.print(f"EVAL_DONE {out}")
        console.print_json(data=report)
    if world > 1:
        dist.barrier()  # rank 0 has written every report
        dist.destroy_process_group()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def ddp_probe(dist, device: str, rank: int, world: int, mb: int = 256, small: int = 200) -> tuple[bool, float]:
    """All-reduces one large tensor (3 times) and many small ones (like the per-parameter LoRA gradients), every
    result checked exactly (a broken peer-to-peer path can corrupt data as well as hang). Returns (ok on all ranks,
    GB/s of the large all-reduces)."""
    import torch

    want = world * (world + 1) / 2  # rank r sends r + 1; sums of small integers are exact in float32
    big = torch.full((mb * 2**18,), float(rank + 1), device=device)
    good, t0 = True, time.time()
    for _ in range(3):
        x = big.clone()
        dist.all_reduce(x)
        good &= bool((x == want).all())
    gbps = 3 * big.numel() * 4 / max(time.time() - t0, 1e-9) / 1e9
    for _ in range(small):
        x = torch.full((2**18,), float(rank + 1), device=device)
        dist.all_reduce(x)
        good &= bool((x == want).all())
    flag = torch.tensor([0.0 if good else 1.0], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return flag.item() == 0.0, gbps


def run_ddpcheck(a) -> None:
    """Link test before multi-GPU training (under torchrun): rank 0 prints DDP_OK or DDP_BAD, a bad result exits 2.
    A hung link never returns; the caller's timeout catches it."""
    import sys

    import torch.distributed as dist

    rank, world, device = _dist()
    t0 = time.time()
    ok, gbps = ddp_probe(dist, device, rank, world, a.mb, a.small)
    if rank == 0:
        print(f"{'DDP_OK' if ok else 'DDP_BAD'} {world} GPU, {gbps:.1f} GB/s, {time.time() - t0:.1f} s", flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()
    if not ok:
        sys.exit(2)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--d3", required=True, help="local vllm-sr/d3 snapshot directory")
    t.add_argument("--data", required=True, help="directory with train.jsonl / val.jsonl")
    t.add_argument("--out", required=True)
    t.add_argument("--max-prompts", type=int, default=40000, help="training questions (0 = all)")
    t.add_argument("--focus", default="", help="comma-separated question names that get a larger share "
                                                 "of --max-prompts (e.g. where base d3 is weakest)")
    t.add_argument("--focus-weight", type=float, default=2.0)
    t.add_argument("--max-val", type=int, default=1500)
    t.add_argument("--val-token-budget", type=int, default=0,
                   help="padded tokens per validation micro-batch (no gradients, so it can be larger; 0 = --token-budget)")
    t.add_argument("--no-class-balance", action="store_true",
                   help="sample each question name's share at random (v1.0) instead of rare label values first")
    t.add_argument("--balance-only", default="",
                   help="comma-separated names: rare label values first only in these names, the rest at random")
    t.add_argument("--min-risky", default="",
                   help="safety floors, e.g. guvenlik=6,hakaret=3.5: stop before loading d3 when a named safety question "
                        "is missing or its risky label share (percent of its training items) is below the floor")
    t.add_argument("--min-source", default="",
                   help="minimum selected pairs per meta.kaynak, e.g. kisa_gen=5000: stop before loading d3 when a source "
                        "is missing or smaller")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--lora-rank", type=int, default=32)
    t.add_argument("--init-adapter", default=None, help="start from this trained adapter (LoRA + readout) instead of base d3")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--warmup-frac", type=float, default=0.03, help="linear warm-up share of the steps before the cosine decay")
    t.add_argument("--readout-lr", type=float, default=2e-5)
    t.add_argument("--label-smoothing", type=float, default=0.05)
    t.add_argument("--token-budget", type=int, default=8192, help="padded tokens per micro-batch")
    t.add_argument("--accum", type=int, default=8, help="micro-batches per optimizer step")
    t.add_argument("--no-grad-ckpt", action="store_true",
                   help="keep activations instead of recomputing them (faster, needs more GPU memory; pair with a "
                        "smaller --token-budget and a larger --accum to keep the same tokens per step)")
    t.add_argument("--distill-alpha", type=float, default=1.0,
                   help="weight of the hard-label loss; the rest is KL to the teacher distribution (1 = no distillation)")
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--save-every", type=int, default=200)
    t.add_argument("--keep-dir", default=None,
                   help="also keep every checkpoint's adapter as <dir>/adim_<step> (weight averaging, per-checkpoint eval)")
    t.add_argument("--stop-file", default=None,
                   help="end the run cleanly when this file exists (checked after every step); DONE then records the last "
                        "saved step as 'steps' and 'stopped': true")
    t.add_argument("--save-minutes", type=float, default=0,
                   help="also validate and save when this many minutes passed since the last save (0 = off)")
    t.add_argument("--val-every", type=int, default=0,
                   help="validate only every N steps (a multiple of --save-every) and at the last step; other saves "
                        "only write the checkpoint (0 = validate at every save)")
    t.add_argument("--seed", type=int, default=17)
    t.add_argument("--precision", choices=["auto", "4bit", "bf16"], default="auto",
                   help="d3 weights: bf16 (LoRA, needs ~80 GB GPU) or 4bit (QLoRA); auto picks by GPU memory")
    t.add_argument("--bench", type=int, default=0, help="speed test: time this many optimizer steps after a warm-up "
                                                       "step, append tokens/s and peak memory to OUT/bench.jsonl, "
                                                       "save nothing (see scripts/speedtest.sh)")
    e = sub.add_parser("eval")
    e.add_argument("--d3", required=True)
    e.add_argument("--adapter", default=None)
    e.add_argument("--data", required=True, nargs="+", help="one or more evaluation files (the model loads once)")
    e.add_argument("--label-source", default=None)
    e.add_argument("--token-budget", type=int, default=16384)
    e.add_argument("--out", required=True, nargs="+", help="one report per --data file, same order")
    e.add_argument("--precision", choices=["auto", "4bit", "bf16"], default="auto")
    e.add_argument("--preds", nargs="+", default=None,
                   help="optional: one JSONL of per-question predictions (keys, gold, pred, probabilities) per --data")
    c = sub.add_parser("check", help="CPU gate before a GPU run: build the items with the d3 tokenizer only")
    c.add_argument("--d3", required=True, help="d3 directory (only the tokenizer and decision_config.json are read)")
    c.add_argument("--data", default=None, help="training directory (train.jsonl / val.jsonl), built as `train` does")
    c.add_argument("--eval", nargs="*", default=None, help="evaluation files, built as `eval` does")
    c.add_argument("--max-prompts", type=int, default=40000)
    c.add_argument("--focus", default="")
    c.add_argument("--focus-weight", type=float, default=2.0)
    c.add_argument("--max-val", type=int, default=1500)
    c.add_argument("--no-class-balance", action="store_true")
    c.add_argument("--balance-only", default="")
    c.add_argument("--min-risky", default="", help="as in train: a floor below its value is a gate failure")
    c.add_argument("--min-source", default="", help="as in train: a source below its count is a gate failure")
    c.add_argument("--seed", type=int, default=17)
    c.add_argument("--token-budget", type=int, default=8192)
    c.add_argument("--eval-token-budget", type=int, default=16384)
    for parser in (t, c):
        parser.add_argument("--anchor-preds", help="eval --preds ile yazılan referans tahmin dosyası")
        parser.add_argument("--anchor-weight", type=float, default=0.0, help="--anchor-free dışındaki soruların KL ağırlığı")
        parser.add_argument("--anchor-free", default="", help="hedef soru adları, virgülle ayrılır")
        parser.add_argument("--anchor-free-weight", type=float, default=0.0, help="--anchor-free sorularının KL ağırlığı")
        parser.add_argument("--anchor-exempt", default="",
                            help="kaynak:soru çiftleri (virgülle): meta.kaynak'ı ve sorusu eşleşen çiftlerde kilit yok, tahmin gerekmez")
    d = sub.add_parser("ddpcheck", help="multi-GPU link test before training (run under torchrun)")
    d.add_argument("--mb", type=int, default=256, help="size of the large all-reduce in MiB")
    d.add_argument("--small", type=int, default=200, help="number of 1 MiB all-reduces")
    a = p.parse_args(argv)
    {"train": train, "eval": run_eval, "check": run_check, "ddpcheck": run_ddpcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
