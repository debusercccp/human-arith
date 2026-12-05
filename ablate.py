"""Ablazioni: quale componente del modello decide la cifra delle unità?

Per ogni somma indicata si dà al modello la sequenza canonica (teacher
forcing) fino al carattere da cui deve scrivere la cifra delle unità del
risultato (la stessa posizione di `probe.py --pos digit`) e si guarda quale
cifra sceglie spegnendo, uno alla volta, pezzi di un layer:

    skip      tutto il blocco (attenzione + MLP)
    no_attn   solo l'attenzione
    no_mlp    solo l'MLP
    headN     solo la testa di attenzione N

Come controllo, ogni ablazione è ripetuta su tutte le somme 0..max e si
contano le somme che corregge e quelle che rompe rispetto al modello intatto.

    python ablate.py ckpt_direct.pt 7+7                  # tutti i layer
    python ablate.py ckpt_direct.pt 7+7 7+8 --layer 4 --attn
    python ablate.py ckpt_direct.pt 7+7 --layer 4 --list head1

Nota: con i modelli a traccia la sequenza forzata è la traccia canonica (giusta),
che contiene già il risultato; il modello che genera da solo può comportarsi
diversamente.
"""
import argparse
import math
import re

import torch
import torch.nn.functional as F

from model import TinyGPT
from strategies import PAD, STOI, VOCAB, encode, make_example
from train import make_split

DIGITS = torch.tensor([STOI[str(i)] for i in range(10)])


def load(path):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    model = TinyGPT(len(VOCAB), ck["ctx"], a["d"], a["heads"], a["layers"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def attention(blk, h, mask, dead_head=None):
    """Ricalcola nn.MultiheadAttention a mano, per poter spegnere una testa e
    leggere i pattern. Ritorna (output, pesi (B, heads, T, T))."""
    mha = blk.attn
    B, T, d = h.shape
    nh = mha.num_heads
    dh = d // nh
    q, k, v = F.linear(h, mha.in_proj_weight, mha.in_proj_bias).split(d, -1)
    q, k, v = (t.view(B, T, nh, dh).transpose(1, 2) for t in (q, k, v))
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
    w = scores.masked_fill(mask, float("-inf")).softmax(-1)
    heads = w @ v                                            # (B, nh, T, dh)
    if dead_head is not None:
        heads[:, dead_head] = 0
    out = mha.out_proj(heads.transpose(1, 2).reshape(B, T, d))
    return out, w


@torch.no_grad()
def run(model, X, layer=None, mode="none"):
    """Forward con un'ablazione sul layer `layer` (0-based). Ritorna (logits, pesi
    di attenzione per layer)."""
    T = X.size(1)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    x = model.tok(X) + model.pos(torch.arange(T))
    weights = []
    for i, blk in enumerate(model.blocks):
        m = mode if i == layer else "none"
        dead = int(m[4:]) if m.startswith("head") else None
        att, w = attention(blk, blk.ln1(x), mask, dead)
        weights.append(w)
        if m not in ("skip", "no_attn"):
            x = x + att
        if m not in ("skip", "no_mlp"):
            x = x + blk.mlp(blk.ln2(x))
    return model.head(model.ln_f(x)), weights


def batch(pairs, strategy, ctx):
    """Sequenze canoniche e indice della posizione 'digit' per ogni somma."""
    strat = "jump" if strategy == "mixed" else strategy
    seqs = [encode("".join(make_example(a, b, strat))) for a, b in pairs]
    X = torch.full((len(seqs), ctx), PAD)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = torch.tensor(s)
    return X, torch.tensor([len(s) - 3 for s in seqs])     # s finisce con "<unità>$"


def digit_probs(model, X, idx, layer, mode, bs=2048):
    out = []
    for i in range(0, len(X), bs):
        logits, _ = run(model, X[i:i + bs], layer, mode)
        rows = torch.arange(len(logits))
        out.append(logits[rows, idx[i:i + bs]][:, DIGITS].softmax(-1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("problems", nargs="+", metavar="A+B")
    ap.add_argument("--layer", type=int, default=None,
                    help="layer da ablare, 1-based come in probe.py (default: tutti)")
    ap.add_argument("--attn", action="store_true",
                    help="mostra dove guarda ogni testa del layer dalla posizione 'digit'")
    ap.add_argument("--list", metavar="MODO", default=None,
                    help="elenca le somme corrette/rotte da un'ablazione (es. head1)")
    ap.add_argument("--no-global", action="store_true",
                    help="salta il controllo su tutte le somme (più veloce)")
    args = ap.parse_args()

    model, ck = load(args.ckpt)
    a = ck["args"]
    n_layers, n_heads = len(model.blocks), a["heads"]
    modes = ["skip", "no_attn", "no_mlp"] + [f"head{h}" for h in range(n_heads)]
    if args.layer is not None and not 1 <= args.layer <= n_layers:
        ap.error(f"--layer deve essere fra 1 e {n_layers}")
    if args.list and args.list not in modes:
        ap.error(f"--list deve essere uno fra {', '.join(modes)}")
    if (args.list or args.attn) and args.layer is None:
        ap.error("--list e --attn richiedono --layer")
    layers = [args.layer - 1] if args.layer else list(range(n_layers))

    problems = []
    for p in args.problems:
        m = re.fullmatch(r"\s*(\d+)\s*\+\s*(\d+)\s*", p)
        if not m or int(m[1]) > a["max"] or int(m[2]) > a["max"]:
            ap.error(f"{p!r}: serve a+b con operandi in 0..{a['max']}")
        problems.append((int(m[1]), int(m[2])))
    train_set = set(make_split(a["max"], a["test_frac"], a["split_seed"])[0])

    Xp, ip = batch(problems, a["strategy"], ck["ctx"])
    if not args.no_global:
        allp = [(x, y) for x in range(a["max"] + 1) for y in range(a["max"] + 1)]
        Xa, ia = batch(allp, a["strategy"], ck["ctx"])
        truth = torch.tensor([(x + y) % 10 for x, y in allp])
        base_ok = digit_probs(model, Xa, ia, None, "none").argmax(-1) == truth

    # risultati per (layer, modo): probabilità sulle somme scelte + effetto globale
    rows = [(None, "none")] + [(l, md) for l in layers for md in modes]
    res = {}
    for l, md in rows:
        P = digit_probs(model, Xp, ip, l, md)
        glob = None
        if not args.no_global:
            ok = digit_probs(model, Xa, ia, l, md).argmax(-1) == truth
            glob = (ok.float().mean().item(), (~base_ok & ok).nonzero().flatten().tolist(),
                    (base_ok & ~ok).nonzero().flatten().tolist())
        res[l, md] = (P, glob)

    print(f"modello={a['strategy']}  cifra delle unità dalla posizione 'digit' (teacher forcing)")
    for i, (x, y) in enumerate(problems):
        seq = "".join(make_example(x, y, "jump" if a["strategy"] == "mixed" else a["strategy"]))
        true = (x + y) % 10
        where = "train" if (x, y) in train_set else "test"
        print(f"\n{x}+{y} [{where}]  input {seq[:ip[i] + 1]!r} -> unità vera {true}")
        head = f"{'ablazione':12s} {'pred':>4s} {'p(vera)':>8s}"
        if not args.no_global:
            head += f"   {'tutte le somme:':15s} {'acc':>6s} {'corrette':>8s} {'rotte':>6s}"
        print(head)
        for l, md in rows:
            P, glob = res[l, md]
            pred = P[i].argmax().item()
            name = "nessuna" if md == "none" else f"L{l + 1} {md}"
            line = f"{name:12s} {str(pred) + ('' if pred == true else '✗'):>4s} {P[i, true].item():8.3f}"
            if glob:
                line += f"   {'':15s} {glob[0]:6.4f} {len(glob[1]):8d} {len(glob[2]):6d}"
            print(line)

    if args.attn:
        l = args.layer - 1
        _, W = run(model, Xp, None, "none")
        print(f"\nattenzione delle teste di L{args.layer} dalla posizione 'digit' (modello intatto)")
        for i, (x, y) in enumerate(problems):
            seq = "".join(make_example(x, y, "jump" if a["strategy"] == "mixed" else a["strategy"]))
            j = ip[i].item()
            print(f"{x}+{y}  (da {seq[j]!r} in posizione {j})")
            for h in range(n_heads):
                w = W[l][i, h, j, :j + 1].tolist()
                top = sorted(range(j + 1), key=lambda t: -w[t])[:5]
                print(f"  testa{h}: " + "  ".join(f"{seq[t]}@{t}:{w[t]:.2f}" for t in sorted(top)))

    if args.list:
        if args.no_global:
            ap.error("--list richiede il controllo globale (togli --no-global)")
        _, (acc, fixed, broke) = res[args.layer - 1, args.list]
        fmt = lambda ids: " ".join(f"{allp[k][0]}+{allp[k][1]}" for k in ids) or "-"
        print(f"\nL{args.layer} {args.list}: corregge {len(fixed)}, rompe {len(broke)}")
        print("  corrette:", fmt(fixed))
        print("  rotte:   ", fmt(broke))


if __name__ == "__main__":
    main()
