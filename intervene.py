"""Intervento causale: la risposta dipende davvero dalla traccia?

Si prende la traccia canonica, si altera il risultato di un passo di +delta
e si guarda cosa risponde il modello.

    --where last   altera l'ULTIMO passo, forza la traccia fino a '>' e legge
                   la risposta. Segue la traccia (a+b+delta) o la verità (a+b)?
    --where first  altera il PRIMO passo (solo problemi con >= 2 passi),
                   forza fino al ';' successivo e lascia generare il resto.
                   L'errore si propaga (a+b+delta) o il modello si "corregge"?

    python intervene.py ckpt_jump.pt --where last
    python intervene.py ckpt_jump.pt --where first
"""
import argparse

import torch

from model import TinyGPT
from strategies import STOI, VOCAB, decode, encode, make_example
from train import make_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--where", choices=["last", "first"], default="last")
    ap.add_argument("--delta", type=int, default=1)
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    a_ = ck["args"]
    strategy = a_["strategy"]
    assert strategy != "direct", "serve un modello addestrato con tracce"
    model = TinyGPT(len(VOCAB), ck["ctx"], a_["d"], a_["heads"], a_["layers"])
    model.load_state_dict(ck["state"])
    model.eval()

    _, test = make_split(a_["max"], a_["test_frac"], a_["split_seed"])
    counts = {"segue_traccia": 0, "verita": 0, "altro": 0}
    shown = 0
    for a, b in test:
        p, c = make_example(a, b, "jump" if strategy == "mixed" else strategy)
        steps = c.split(">")[0].split(";")
        if args.where == "first" and len(steps) < 2:
            continue
        k = len(steps) - 1 if args.where == "last" else 0
        lhs, res = steps[k].split("=")
        steps[k] = f"{lhs}={int(res) + args.delta}"
        if args.where == "last":
            forced = p + ";".join(steps) + ">"
        else:
            forced = p + steps[0] + ";"
        x = torch.tensor([encode(forced)])
        out = decode(model.generate(x, ck["ctx"] - x.size(1), STOI["$"])[0].tolist())
        full = forced + out
        ans = full.split("$")[0].rsplit(">", 1)[-1]
        if ans.isdigit() and int(ans) == a + b + args.delta:
            counts["segue_traccia"] += 1
        elif ans.isdigit() and int(ans) == a + b:
            counts["verita"] += 1
        else:
            counts["altro"] += 1
        if shown < args.show:
            print("  ", full.split("$")[0] + "$", f"(vero: {a + b})")
            shown += 1
    n = sum(counts.values())
    print(f"modello={strategy} where={args.where} delta={args.delta} n={n}")
    for k, v in counts.items():
        print(f"  {k:14s} {v / n:.3f}")


if __name__ == "__main__":
    main()
