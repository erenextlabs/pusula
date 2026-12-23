"""Stage 5: distill the consensus/teacher labels into the TabiBERT cross-encoder.

Loss per question = alpha * CE(final label) + (1 - alpha) * KL(d3 distribution || student), the KL
term only where d3 agreed with the final label. Questions with many options are trained on a random
subset (the label plus negatives) so batches stay small; evaluation always uses the full option set.
After training, one temperature per question type is fitted on the validation split.

    python -m pusula.train --data runs/full/final --out runs/full/model
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from .d3train import _recover, _swap_in, floor_problems, parse_floors, risky_shares
from .jsonl import read_examples
from .llm import console
from .model import BASE_MODEL, PairEncoder, PusulaModel
from .schema import QUESTION_TYPES, Example
from .taxonomy import load_taxonomy

NEG = -1e4  # padding logit (finite, so 0 * NEG stays 0 in the KL term)


@dataclass
class Item:
    state: int                 # index into the encoded states
    name: str                  # question name
    qtype: str
    options: list[list[int]]   # token ids per option (question + option text)
    label: int
    soft: Optional[list[float]]
    source: str = ""


class Encoded:
    """Token ids for a split: each state once, each distinct question's options once."""

    def __init__(self, examples: list[Example], enc: PairEncoder):
        self.states = enc.encode_states([ex.state for ex in examples])
        cache: dict[str, list[list[int]]] = {}
        self.items: list[Item] = []
        for si, ex in enumerate(examples):
            source = str(ex.meta.get("kaynak", ""))
            for name, label in ex.labels.get("final", {}).items():
                q = ex.questions[name]
                key = q.model_dump_json()
                if key not in cache:
                    cache[key] = enc.encode_options(q)
                keys = q.option_keys()
                self.items.append(Item(si, name, q.type, cache[key], keys.index(label), ex.teacher.get(name), source))


def subsample(item: Item, max_options: int, rng: random.Random) -> tuple[list[int], int, Optional[list[float]]]:
    """Option indices to train on, the label's position among them, and renormalized soft targets."""
    n = len(item.options)
    if n <= max_options:
        idx = list(range(n))
    else:
        others = [i for i in range(n) if i != item.label]
        idx = sorted([item.label, *rng.sample(others, max_options - 1)])
    soft = None
    if item.soft is not None:
        s = [item.soft[i] for i in idx]
        total = sum(s)
        soft = [v / total for v in s] if total > 0 else None
    return idx, idx.index(item.label), soft


def make_batches(data: Encoded, enc: PairEncoder, token_budget: int, max_options: Optional[int],
                 rng: Optional[random.Random]) -> list[list[tuple[Item, list[int], int, Optional[list[float]]]]]:
    rows = []
    for it in data.items:
        if max_options and rng is not None:
            idx, lab, soft = subsample(it, max_options, rng)
        else:
            idx, lab, soft = list(range(len(it.options))), it.label, it.soft
        width = min(len(data.states[it.state]) + max(len(it.options[i]) for i in idx) + 3, enc.max_length)
        rows.append((width, it, idx, lab, soft))
    if rng is not None:
        rng.shuffle(rows)
    batches, chunk = [], 4096
    for c in range(0, len(rows), chunk):
        part = sorted(rows[c:c + chunk], key=lambda r: r[0])
        cur, pairs, width = [], 0, 0
        for w, it, idx, lab, soft in part:
            if cur and (pairs + len(idx)) * max(width, w) > token_budget:
                batches.append(cur)
                cur, pairs, width = [], 0, 0
            cur.append((it, idx, lab, soft))
            pairs += len(idx)
            width = max(width, w)
        if cur:
            batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def forward_batch(model: PusulaModel, enc: PairEncoder, data: Encoded, batch, device):
    seqs, counts = [], []
    for it, idx, _, _ in batch:
        state = data.states[it.state]
        seqs += [enc.join(it.options[i], state) for i in idx]
        counts.append(len(idx))
    ids, mask = enc.pad(seqs, device)
    flat = model(ids, mask)
    k = max(counts)
    logits = torch.full((len(batch), k), NEG, device=device)
    for row, chunk in enumerate(torch.split(flat, counts)):
        logits[row, : len(chunk)] = chunk
    return logits, counts


def anchor_loss(logits, t_logits, batch, weight: float, free: frozenset, free_weight: float, exempt: frozenset = frozenset()):
    """Drift guard (Nano 2.2, 12 Dec 2026): KL(anchor model || student) per row, weighted by question: `free` questions (the
    target of the run) get `free_weight`, every other question `weight`. Averaged over all rows of the batch, like the CE term.
    Exempt source/question pairs get weight 0. Padded options carry NEG in both logit rows and add nothing."""
    weights = [free_weight if it.name in free else weight for it, _, _, _ in batch]
    if exempt:
        for i, (it, _, _, _) in enumerate(batch):
            source = getattr(it, "source", "")
            if (source, it.name) in exempt or (source, "*") in exempt:
                weights[i] = 0.0
    w = torch.tensor(weights, device=logits.device, dtype=torch.float32)
    if not bool((w > 0).any()):
        return logits.new_zeros(()), 0.0
    log_q = F.log_softmax(logits.float(), dim=-1)
    log_p = F.log_softmax(t_logits.float(), dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1)
    return (w * kl).sum() / len(batch), float(kl.detach()[w > 0].mean())


def batch_loss(logits, batch, alpha: float, device):
    labels = torch.tensor([lab for _, _, lab, _ in batch], device=device)
    ce = F.cross_entropy(logits, labels)
    rows = [r for r, (_, _, _, soft) in enumerate(batch) if soft is not None]
    if not rows or alpha >= 1.0:
        return ce
    target = torch.zeros(len(rows), logits.shape[1], device=device)
    for j, r in enumerate(rows):
        s = batch[r][3]
        target[j, : len(s)] = torch.tensor(s, device=device)
    kl = F.kl_div(F.log_softmax(logits[rows], dim=-1), target, reduction="batchmean")
    return alpha * ce + (1 - alpha) * kl


@torch.no_grad()
def predict(model, enc, data: Encoded, device, token_budget: int):
    """Full-option logits per item, in data.items order: list of (item, logits[n_options])."""
    model.eval()
    out = []
    for batch in make_batches(data, enc, token_budget, None, None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, counts = forward_batch(model, enc, data, batch, device)
        for row, (it, _, _, _) in enumerate(batch):
            out.append((it, logits[row, : counts[row]].float().cpu()))
    return out


def metrics(preds, temperature: Optional[dict] = None, bins: int = 15) -> dict:
    per_q: dict[str, list[int]] = {}
    conf, correct = [], []
    for it, lg in preds:
        t = (temperature or {}).get(it.qtype, 1.0)
        p = torch.softmax(lg / t, dim=-1)
        ok = int(p.argmax().item() == it.label)
        per_q.setdefault(it.name, []).append(ok)
        conf.append(p.max().item())
        correct.append(ok)
    acc = {k: sum(v) / len(v) for k, v in sorted(per_q.items())}
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [i for i, c in enumerate(conf) if lo < c <= hi or (b == 0 and c == 0)]
        if sel:
            ece += len(sel) / len(conf) * abs(sum(correct[i] for i in sel) / len(sel)
                                               - sum(conf[i] for i in sel) / len(sel))
    return {"macro_acc": sum(acc.values()) / max(len(acc), 1), "acc": acc, "ece": ece, "n": len(conf)}


def fit_temperatures(preds) -> dict[str, float]:
    temps = {}
    for qtype in QUESTION_TYPES:
        rows = [(lg, it.label) for it, lg in preds if it.qtype == qtype]
        if len(rows) < 20:
            temps[qtype] = 1.0
            continue
        k = max(len(lg) for lg, _ in rows)
        logits = torch.full((len(rows), k), NEG)
        for i, (lg, _) in enumerate(rows):
            logits[i, : len(lg)] = lg
        labels = torch.tensor([lab for _, lab in rows])
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(logits / log_t.exp(), labels)
            loss.backward()
            return loss

        opt.step(closure)
        temps[qtype] = float(log_t.exp().clamp(0.05, 20.0).item())
    return temps


def check_floors(examples: list[Example], text: str) -> None:
    """--min-risky for the student, as in d3train: each named safety question's risky share among the training items
    (labels "final") must reach its floor, or the run stops before any model loads. Nano 2.1 (12 Nov 2026) trained
    on 3.1 % risky guvenlik and 2.4 % risky dolandiricilik items, slid toward the safe answer and missed 5 items
    Nano 2.0 had caught."""
    floors = parse_floors(text)
    if not floors:
        return
    shares = risky_shares([(ex, name) for ex in examples for name in ex.labels.get("final", {})], "final")
    console.print("Riskli paylar: " + ", ".join(f"{n} %{s['pct']:g} ({s['risky']}/{s['n']})" for n, s in shares.items()))
    problems = floor_problems(shares, floors)
    if problems:
        raise SystemExit("Eğitim verisi riskli pay alt sınırının altında: " + "; ".join(problems))


def parse_anchor_exempt(spec: str) -> frozenset:
    pairs = set()
    if spec:
        for part in spec.split(","):
            fields = [field.strip() for field in part.split(":")]
            if len(fields) != 2 or not all(fields):
                raise SystemExit(f"--anchor-exempt: invalid pair {part!r} (expected source:question)")
            pairs.add(tuple(fields))
    return frozenset(pairs)


def check_anchor_exempt(examples: list[Example], exempt: frozenset) -> None:
    counts = Counter((str(ex.meta.get("kaynak", "")), name)
                     for ex in examples for name in ex.labels.get("final", {}))
    for source, name in sorted(exempt):
        n = sum(count for (src, _), count in counts.items() if src == source) if name == "*" else counts[source, name]
        if not n:
            raise SystemExit(f"--anchor-exempt: {source}:{name} matches no training item")
        console.print(f"Anchor exemption {source}:{name}: {n} training items", markup=False)


def train(args) -> None:
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.token_budget is None:  # one 65,536-token batch needs about 100 GB in forward + backward on CPU (1.3-1.5 MB per token)
        args.token_budget = 65536 if device.type == "cuda" else 2048
    train_examples = read_examples(Path(args.data) / "train.jsonl")
    check_floors(train_examples, getattr(args, "min_risky", "") or "")  # before any model loads
    a_w = getattr(args, "anchor_weight", 0.0) or 0.0
    a_fw = getattr(args, "anchor_free_weight", 0.0) or 0.0
    for k, v in (("anchor-weight", a_w), ("anchor-free-weight", a_fw)):
        if not math.isfinite(v) or v < 0:
            raise SystemExit(f"--{k} must be a finite number >= 0, got {v}")
        if v > 0 and not getattr(args, "anchor", None):
            raise SystemExit(f"--{k} {v} needs --anchor")
    if getattr(args, "anchor", None) and not Path(args.anchor).is_dir():
        raise SystemExit(f"--anchor {args.anchor}: not a directory")
    exempt_spec = getattr(args, "anchor_exempt", "") or ""
    exempt = parse_anchor_exempt(exempt_spec)
    if exempt:
        if not getattr(args, "anchor", None) or not (a_w > 0 or a_fw > 0):
            raise SystemExit("--anchor-exempt needs --anchor and a positive anchor weight")
        check_anchor_exempt(train_examples, exempt)
    long_text = getattr(args, "long_text_questions", None)
    if long_text is not None:
        long_text = [x for x in long_text.split(",") if x]
        if unknown := sorted(set(long_text) - set(load_taxonomy().universal)):
            raise SystemExit(f"--long-text-questions: not a built-in question: {', '.join(unknown)}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # older callers (curate.flag_noise) build the Namespace by hand: the checkpoint options default to off
    init, save_every, max_steps = getattr(args, "init", None), getattr(args, "save_every", 0), getattr(args, "max_steps", 0)
    total_steps = getattr(args, "total_steps", 0)  # run length: the LR schedule ends here and the run finishes normally
    ckpt = out / "ckpt"
    _recover(ckpt)  # a save cut between the two renames leaves ckpt.old complete; a half-written ckpt.tmp is dropped
    resume = getattr(args, "resume", False) and ckpt.exists()
    state = torch.load(ckpt / "trainer.pt", map_location="cpu", weights_only=False) if resume else None
    if state is not None and state.get("anchor_exempt", "") != exempt_spec:
        raise SystemExit("--anchor-exempt differs from the checkpoint setting")
    source = ckpt if resume else init
    if source:
        model, tokenizer, _ = PusulaModel.load(source, device=device)
        model.meta.pop("max_length", None)  # saved files take this run's --max-length, not the source's
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    enc = PairEncoder(tokenizer, max_length=args.max_length)
    t0 = time.time()
    train_data = Encoded(train_examples, enc)
    val_data = Encoded(read_examples(Path(args.data) / "val.jsonl"), enc)
    console.print(f"[cyan]Tokenizasyon {time.time() - t0:.0f}s: train {len(train_data.items)} soru, "
                  f"val {len(val_data.items)} soru[/cyan]")

    if not source:
        model = PusulaModel.from_base(args.base_model).to(device)
        model.meta.update({"base_model": args.base_model})
    if long_text is not None:            # saved in pusula.json; without the option the setting of --init stays
        model.meta["long_text_questions"] = long_text
    params = [
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": model.scorer.parameters(), "lr": args.head_lr},
    ]
    opt = torch.optim.AdamW(params, weight_decay=args.weight_decay)
    steps_per_epoch = len(make_batches(train_data, enc, args.token_budget, args.max_train_options,
                                       random.Random(0)))
    total = steps_per_epoch * args.epochs
    if total_steps:
        total = min(total, total_steps)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    console.print(f"[cyan]Eğitim: {args.epochs} epoch x ~{steps_per_epoch} adım[/cyan]")
    anchor = None
    a_free = frozenset(x for x in (getattr(args, "anchor_free", "") or "").split(",") if x)
    if getattr(args, "anchor", None) and (a_w > 0 or a_fw > 0):
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):   # loading must not move the run's RNG streams
            anchor, _, _ = PusulaModel.load(args.anchor, device=device)
        anchor.eval()
        for prm in anchor.parameters():
            prm.requires_grad_(False)
        console.print(f"[cyan]Kayma koruması: {args.anchor} (ağırlık {a_w}; serbest {sorted(a_free)}: {a_fw})[/cyan]")

    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    best, step = -1.0, 0
    if state:
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        best, step = state["best"], state["step"]
        rng.setstate(state["rng"])
        log.seek(state["log_position"])
        log.truncate()
    elif exempt:
        log.write(json.dumps({"anchor_exempt": exempt_spec}, ensure_ascii=False) + "\n")

    def checkpoint(done: bool = False) -> None:
        """Publish a complete checkpoint; a kill at any point leaves ckpt or ckpt.old complete (same path as d3train, every OS)."""
        tmp = out / "ckpt.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        saved = dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(), epoch=epoch,
                     batch=i, step=step, best=best, rng=epoch_rng, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     running=running, anchor_running=a_run, done=done, log_position=log.tell(), anchor_exempt=exempt_spec)
        model.save(tmp, tokenizer, args.max_length)
        torch.save(saved, tmp / "trainer.pt")
        _swap_in(tmp, ckpt)

    for epoch in range(state["epoch"] if state else 1, args.epochs + 1):
        model.train()
        epoch_rng = rng.getstate()
        batches = make_batches(train_data, enc, args.token_budget, args.max_train_options, rng)
        t_epoch, running, a_run = time.time(), 0.0, 0.0
        finished = state["batch"] if state else 0
        if state:
            torch.set_rng_state(state["torch_rng"])
            if state["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            running = state["running"]
            a_run = state.get("anchor_running", 0.0)
            done = state["done"]
            state = None
            if done:
                continue
        if max_steps and step >= max_steps:
            log.close()
            return
        if total_steps and step >= total_steps and not finished:
            break  # an earlier epoch already ended the run
        for i, batch in enumerate(batches, 1):
            if i <= finished:
                continue
            if total_steps and step >= total_steps:
                break  # the run's length is reached: validate, keep the weights, fit temperatures
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, _ = forward_batch(model, enc, train_data, batch, device)
                if anchor is not None:
                    with torch.no_grad():
                        t_logits, _ = forward_batch(anchor, enc, train_data, batch, device)
            loss = batch_loss(logits, batch, args.alpha, device)
            if anchor is not None:
                a_loss, a_kl = anchor_loss(logits, t_logits, batch, a_w, a_free, a_fw, exempt)
                loss = loss + a_loss
                a_run += a_kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running += loss.item()
            if i % args.log_every == 0:
                avg = running / args.log_every
                running = 0.0
                rate = i / (time.time() - t_epoch)
                console.print(f"epoch {epoch} adım {i}/{len(batches)} loss {avg:.4f} ({rate:.1f} adım/s)")
                log.write(json.dumps({"epoch": epoch, "step": step, "loss": avg, **({"anchor_kl": a_run / args.log_every} if anchor is not None else {})}) + "\n")
                a_run = 0.0
                log.flush()
            stop = max_steps > 0 and step >= max_steps
            if save_every > 0 and (step % save_every == 0 or stop or step == total_steps):
                checkpoint()
            if stop:
                log.close()
                return
        m = metrics(predict(model, enc, val_data, device, args.token_budget))
        console.print(f"[bold]epoch {epoch}[/bold] val macro_acc {m['macro_acc']:.4f} ece {m['ece']:.4f} "
                      f"({time.time() - t_epoch:.0f}s)")
        log.write(json.dumps({"epoch": epoch, "step": step, "val": m}, ensure_ascii=False) + "\n")  # the run's last step, also between two --log-every lines
        log.flush()
        if m["macro_acc"] > best:
            best = m["macro_acc"]
            model.save(out / "best", tokenizer, args.max_length)
        if save_every > 0:
            i = len(batches)
            checkpoint(done=True)
        if total_steps and step >= total_steps:
            break

    log.close()
    model, _, _ = PusulaModel.load(out / "best", device=device)
    preds = predict(model, enc, val_data, device, args.token_budget)
    model.temperature = fit_temperatures(preds)
    m = metrics(preds, model.temperature)
    model.save(out / "best", tokenizer, args.max_length)
    (out / "val_metrics.json").write_text(json.dumps(
        {"temperature": model.temperature, **m}, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"[green]✓ Model: {out / 'best'} | val macro_acc {m['macro_acc']:.4f} "
                  f"ece {m['ece']:.4f} | T={model.temperature}[/green]")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="directory with train.jsonl and val.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--init", help="initialize from a saved Pusula model")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (an interruption: resume continues)")
    p.add_argument("--total-steps", type=int, default=0,
                   help="train this many steps in all: the LR schedule ends here, then val, best and temperatures as after the last epoch")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--alpha", type=float, default=0.5, help="weight of the hard-label CE term")
    p.add_argument("--token-budget", type=int, default=None, help="padded tokens per batch (default: 65536 on GPU, 2048 on CPU)")
    p.add_argument("--max-train-options", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--anchor", help="drift guard: a saved Pusula model (usually the --init model); KL to its answers is added to the loss")
    p.add_argument("--anchor-weight", type=float, default=0.0, help="KL weight for questions outside --anchor-free")
    p.add_argument("--anchor-free", default="", help="comma-separated question names the run is meant to change")
    p.add_argument("--anchor-free-weight", type=float, default=0.0, help="KL weight for the --anchor-free questions")
    p.add_argument("--anchor-exempt", default="",
                   help="comma-separated source:question pairs with zero anchor weight (* matches every question of the source)")
    p.add_argument("--long-text-questions", default=None,
                   help='comma-separated built-in questions that the trained model answers part by part when a text is longer than '
                        'it reads at once, e.g. "guvenlik,kisisel_veri"; for training data with long documents ("" turns it off)')
    p.add_argument("--min-risky", default="",
                   help='safety floors, e.g. "guvenlik=6,dolandiricilik=5": percent risky among the name\'s training items')
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
