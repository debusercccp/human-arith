"""Probe lineari sul residual stream: cosa "sa" il modello e in quale layer?

Per ogni layer allena un classificatore lineare (sui problemi di train) e
misura l'accuratezza sui problemi di test, per alcune variabili intermedie:

    carry        le unità di a e b sommano a >= 10 (serve il "ponte" sulla decina?)
    units_sum    a%10 + b%10 (0..18)
    ans_units    cifra delle unità del risultato
    ans_tens     cifra delle decine del risultato

Posizioni:
    --pos prompt   sul carattere '|', prima che il modello scriva qualunque cosa
    --pos answer   sul carattere '>', dopo la traccia (teacher forcing sulla
                   traccia canonica), subito prima di scrivere la risposta
    --pos digit    sul carattere subito prima della cifra delle unità del
                   risultato (teacher forcing), cioè dove il modello deve
                   scriverla: es. il '8' in '>85$', il '>' in '>9$'

Idea: se il modello "direct" codifica già carry/units_sum a '|', sta facendo
internamente qualcosa di simile al ragionamento esplicito. Se un modello con
traccia NON li codifica a '|' ma sì a '>', sta davvero usando la traccia.

    python probe.py ckpt_direct.pt --pos prompt
    python probe.py ckpt_jump.pt   --pos prompt
    python probe.py ckpt_jump.pt   --pos answer
    python probe.py ckpt_jump.pt   --pos prompt --show 7+8 48+37

--show: oltre alla tabella, per ogni somma indicata stampa cosa leggono i
probe in ogni layer (valore predetto; * = diverso dal valore vero).
"""
import argparse
import re

import torch
import torch.nn.functional as F

from model import TinyGPT
from strategies import PAD, VOCAB, encode, make_example
from train import make_split

TARGETS = {
    "carry": (lambda a, b: int(a % 10 + b % 10 >= 10), 2),
    "units_sum": (lambda a, b: a % 10 + b % 10, 19),
    "ans_units": (lambda a, b: (a + b) % 10, 10),
    "ans_tens": (lambda a, b: (a + b) // 10 % 10, 10),
}


@torch.no_grad()
def collect(model, pairs, strategy, pos, ctx):
    """Hidden states (layers+1, N, d) nella posizione richiesta."""
    seqs, idx = [], []
    for a, b in pairs:
        p, c = make_example(a, b, "jump" if strategy == "mixed" else strategy)
        s = p + c
        seqs.append(encode(s))
        idx.append({"prompt": len(p) - 1, "answer": s.index(">"),
                    "digit": len(s) - 3}[pos])          # s finisce con "<unità>$"
    x = torch.full((len(seqs), ctx), PAD)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    out = []
    for i in range(0, len(seqs), 1024):
        _, hid = model(x[i:i + 1024], return_hidden=True)
        rows = torch.arange(min(1024, len(seqs) - i))
        out.append(torch.stack([h[rows, torch.tensor(idx[i:i + 1024])] for h in hid]))
    return torch.cat(out, 1)


def fit_probe(Xtr, ytr, Xte, yte, n_cls, steps=500):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.size(1), n_cls, requires_grad=True)
    bias = torch.zeros(n_cls, requires_grad=True)
    opt = torch.optim.Adam([W, bias], lr=0.05, weight_decay=1e-3)
    for _ in range(steps):
        loss = F.cross_entropy(Xtr @ W + bias, ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    W, bias = W.detach(), bias.detach()
    predict = lambda X: ((X - mu) / sd @ W + bias).argmax(-1)
    return (predict(Xte) == yte).float().mean().item(), predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--pos", choices=["prompt", "answer", "digit"], default="prompt")
    ap.add_argument("--show", nargs="+", default=[], metavar="A+B",
                    help="somme di cui mostrare le predizioni dei probe layer per layer")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    model = TinyGPT(len(VOCAB), ck["ctx"], a["d"], a["heads"], a["layers"])
    model.load_state_dict(ck["state"])
    model.eval()

    tr, te = make_split(a["max"], a["test_frac"], a["split_seed"])
    show = []
    for p in args.show:
        m = re.fullmatch(r"\s*(\d+)\s*\+\s*(\d+)\s*", p)
        if not m or int(m[1]) > a["max"] or int(m[2]) > a["max"]:
            ap.error(f"--show {p!r}: serve a+b con operandi in 0..{a['max']}")
        show.append((int(m[1]), int(m[2])))
    Htr = collect(model, tr, a["strategy"], args.pos, ck["ctx"])
    Hte = collect(model, te, a["strategy"], args.pos, ck["ctx"])

    print(f"modello={a['strategy']}  posizione={args.pos}  (accuratezza probe sul test)")
    header = f"{'target':10s} {'base':>6s} " + " ".join(f"{'L' + str(l):>6s}" for l in range(Htr.size(0)))
    print(header)
    probes = {}
    for name, (fn, n_cls) in TARGETS.items():
        ytr = torch.tensor([fn(x, y) for x, y in tr])
        yte = torch.tensor([fn(x, y) for x, y in te])
        base = (yte == ytr.bincount().argmax()).float().mean().item()   # classe maggioritaria
        res = [fit_probe(Htr[l], ytr, Hte[l], yte, n_cls) for l in range(Htr.size(0))]
        probes[name] = [pr for _, pr in res]
        print(f"{name:10s} {base:6.2f} " + " ".join(f"{acc:6.2f}" for acc, _ in res))
    print("L0 = solo embedding; L1..Ln = dopo ciascun blocco transformer")

    if show:
        Hs = collect(model, show, a["strategy"], args.pos, ck["ctx"])
        train_set = set(tr)
        for i, (x, y) in enumerate(show):
            print(f"\n{x}+{y}  [{'train' if (x, y) in train_set else 'test'}]"
                  f"  predizioni dei probe (* = sbagliata)")
            print(f"{'target':10s} {'vero':>6s} " + " ".join(f"{'L' + str(l):>6s}" for l in range(Hs.size(0))))
            for name, (fn, _) in TARGETS.items():
                true = fn(x, y)
                preds = [probes[name][l](Hs[l, i:i + 1]).item() for l in range(Hs.size(0))]
                cells = " ".join(f"{str(p) + ('*' if p != true else ''):>6s}" for p in preds)
                print(f"{name:10s} {true:6d} " + cells)


if __name__ == "__main__":
    main()
