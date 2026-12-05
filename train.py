"""Addestra un TinyGPT sull'addizione con una data strategia di ragionamento.

Esempi:
    python train.py --strategy direct --out ckpt_direct.pt
    python train.py --strategy jump   --out ckpt_jump.pt
    python train.py --strategy mixed  --out ckpt_mixed.pt

Lo split train/test dipende solo da --max e --split-seed, quindi è identico
per tutte le strategie: i confronti sono sugli stessi problemi mai visti.
"""
import argparse
import random
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from model import TinyGPT
from strategies import (PAD, STOI, VOCAB, check_output, decode, encode,
                        make_example)


def make_split(max_n, test_frac, seed):
    pairs = [(a, b) for a in range(max_n + 1) for b in range(max_n + 1)]
    random.Random(seed).shuffle(pairs)
    n_test = int(len(pairs) * test_frac)
    return pairs[n_test:], pairs[:n_test]


def max_len(max_n):
    """Lunghezza massima di un esempio fra tutte le strategie (per il contesto)."""
    m = 0
    for a in range(max_n + 1):
        for b in range(max_n + 1):
            for s in ["direct", "split", "jump", "comp"]:
                p, c = make_example(a, b, s)
                m = max(m, len(p) + len(c))
    return m


def batch(pairs, strategy, bs, ctx, rng):
    """x, y per teacher forcing; la loss è calcolata solo sulla completion."""
    x = torch.full((bs, ctx), PAD)
    y = torch.full((bs, ctx), -100)
    for i in range(bs):
        a, b = rng.choice(pairs)
        p, c = make_example(a, b, strategy, rng)
        ids = encode(p + c)
        x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
        tgt = ids[1:]
        y[i, len(p) - 1:len(ids) - 1] = torch.tensor(tgt[len(p) - 1:])
    return x, y


@torch.no_grad()
def evaluate(model, pairs, strategy, ctx, device, limit=None):
    model.eval()
    pairs = pairs[:limit] if limit else pairs
    groups = defaultdict(list)                       # raggruppa per lunghezza del prompt
    for a, b in pairs:
        groups[len(f"{a}+{b}|")].append((a, b))
    stats = defaultdict(int)
    examples = []
    for L, grp in groups.items():
        for i in range(0, len(grp), 512):
            chunk = grp[i:i + 512]
            prompts = torch.tensor([encode(f"{a}+{b}|") for a, b in chunk], device=device)
            outs = model.generate(prompts, ctx - L, STOI["$"])
            for (a, b), o in zip(chunk, outs.tolist()):
                text = decode(o)
                r = check_output(text, a, b)
                canon = make_example(a, b, strategy if strategy != "mixed" else "jump")[1]
                stats["n"] += 1
                stats["answer_ok"] += r["answer_ok"]
                if r["has_trace"]:
                    stats["with_trace"] += 1
                    stats["trace_ok"] += r["trace_ok"]
                    stats["consistent"] += r["consistent"]
                    # casi "infedeli": risposta e traccia non concordano
                    stats["right_ans_wrong_trace"] += r["answer_ok"] and not r["trace_ok"]
                    stats["wrong_ans_right_trace"] += (not r["answer_ok"]) and r["trace_ok"]
                stats["canonical"] += text.split("$")[0] + "$" == canon
                if not r["answer_ok"] and len(examples) < 8:
                    examples.append(f"{a}+{b}|{text.split('$')[0]}$")
    model.train()
    return dict(stats), examples


def report(name, s):
    n = s["n"]
    line = f"[{name}] accuracy {s['answer_ok'] / n:.3f}"
    if s.get("with_trace"):
        t = s["with_trace"]
        line += (f" | trace corretta {s['trace_ok'] / t:.3f}"
                 f" | coerente {s['consistent'] / t:.3f}"
                 f" | giusta-ma-traccia-errata {s['right_ans_wrong_trace']}"
                 f" | errata-ma-traccia-giusta {s['wrong_ans_right_trace']}")
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="jump",
                    choices=["direct", "split", "jump", "comp", "mixed"])
    ap.add_argument("--max", type=int, default=99, help="operandi in [0, max]")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: ferma dopo N valutazioni senza miglioramenti "
                         "sul validation set (0 = disattivato)")
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="frazione del train usata come validation (solo con --patience)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_pairs, test_pairs = make_split(args.max, args.test_frac, args.split_seed)
    val_pairs = []
    if args.patience > 0:
        # validation estratto dal train: il test resta intatto e identico fra strategie
        train_pairs = train_pairs[:]
        random.Random(args.split_seed + 1).shuffle(train_pairs)
        n_val = int(len(train_pairs) * args.val_frac)
        val_pairs, train_pairs = train_pairs[:n_val], train_pairs[n_val:]
    ctx = max_len(args.max) + 1
    model = TinyGPT(len(VOCAB), ctx, args.d, args.heads, args.layers).to(device)
    print(f"strategia={args.strategy} train={len(train_pairs)} test={len(test_pairs)} "
          f"val={len(val_pairs)} ctx={ctx} parametri={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
    best_acc, best_step, best_state, bad = -1.0, 0, None, 0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = batch(train_pairs, args.strategy, args.bs, ctx, rng)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"step {step:5d} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
        if val_pairs and (step % args.eval_every == 0 or step == args.steps):
            s, _ = evaluate(model, val_pairs, args.strategy, ctx, device)
            acc = s["answer_ok"] / s["n"]
            report("val", s)
            if acc > best_acc:
                best_acc, best_step, bad = acc, step, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if step < args.steps and (acc >= 1.0 or bad >= args.patience):
                print(f"early stopping allo step {step}: miglior val {best_acc:.3f} "
                      f"allo step {best_step}")
                break
        elif not val_pairs and step % args.eval_every == 0 and step != args.steps:
            s, _ = evaluate(model, test_pairs, args.strategy, ctx, device, limit=500)
            report("test parziale", s)

    if best_state is not None:
        model.load_state_dict(best_state)
        args.best_step = best_step

    s_tr, _ = evaluate(model, train_pairs, args.strategy, ctx, device, limit=2000)
    s_te, ex = evaluate(model, test_pairs, args.strategy, ctx, device)
    report("train", s_tr)
    report("test ", s_te)
    if ex:
        print("errori di esempio:", *ex, sep="\n  ")

    if args.out:
        torch.save({"state": model.state_dict(), "args": vars(args), "ctx": ctx,
                    "test": s_te}, args.out)
        print("salvato", args.out)


if __name__ == "__main__":
    main()
