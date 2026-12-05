"""Chiede al modello di risolvere somme specifiche.

    python ask.py ckpt_direct.pt 19+30 7+7 6+14
    python ask.py ckpt_jump.pt                    # modalità interattiva

Per ogni somma stampa l'output generato, se la risposta è giusta (e, per i
modelli con traccia, se la traccia è corretta) e se il problema era nel
train o nel test set.
"""
import argparse
import re

import torch

from model import TinyGPT
from strategies import STOI, VOCAB, check_output, decode, encode
from train import make_split

PROBLEM_RE = re.compile(r"^\s*(\d+)\s*\+\s*(\d+)\s*$")


def load(path):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    model = TinyGPT(len(VOCAB), ck["ctx"], a["d"], a["heads"], a["layers"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


@torch.no_grad()
def ask(model, ck, train_set, problem):
    m = PROBLEM_RE.match(problem)
    if not m:
        return f"{problem!r}: formato non valido, usa a+b (es. 19+30)"
    a, b = int(m[1]), int(m[2])
    prompt = f"{a}+{b}|"
    if len(prompt) >= ck["ctx"]:
        return f"{prompt} troppo lungo per il contesto ({ck['ctx']})"
    x = torch.tensor([encode(prompt)])
    text = decode(model.generate(x, ck["ctx"] - x.size(1), STOI["$"])[0].tolist())
    text = text.split("$")[0] + "$" if "$" in text else text
    r = check_output(text, a, b)
    mark = "✓" if r["answer_ok"] else f"✗ (giusto: {a + b})"
    if r["has_trace"]:
        mark += "  traccia " + ("ok" if r["trace_ok"] else "ERRATA")
    mx = ck["args"]["max"]
    where = "fuori range" if a > mx or b > mx else ("train" if (a, b) in train_set else "test")
    return f"{prompt}{text}  {mark}  [{where}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("problems", nargs="*", help="somme come 19+30")
    args = ap.parse_args()

    model, ck = load(args.ckpt)
    a = ck["args"]
    train_set = set(make_split(a["max"], a["test_frac"], a["split_seed"])[0])

    if args.problems:
        for p in args.problems:
            print(ask(model, ck, train_set, p))
        return
    print(f"modello={a['strategy']}  operandi 0..{a['max']}  (invio vuoto o Ctrl-D per uscire)")
    while True:
        try:
            p = input("> ").strip()
        except EOFError:
            break
        if not p:
            break
        print(ask(model, ck, train_set, p))


if __name__ == "__main__":
    main()
