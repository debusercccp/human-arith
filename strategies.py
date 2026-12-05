"""Generatori di tracce di ragionamento "umane" per l'addizione a + b.

Ogni strategia restituisce una lista di passi testuali "x+y=z" (o "x-y=z").
Il formato completo di un esempio è:

    prompt:      "47+36|"
    completion:  "47+30=77;77+3=80;80+3=83>83$"

dove ';' separa i passi, '>' introduce la risposta finale e '$' chiude.
"""
import random
import re

VOCAB = list("#0123456789+-=;|>$")  # '#' = padding
STOI = {c: i for i, c in enumerate(VOCAB)}
ITOS = {i: c for c, i in STOI.items()}
PAD = STOI["#"]


# ---------------------------------------------------------------- strategie

def direct(a, b):
    """Nessun ragionamento esplicito: 47+36|>83$"""
    return []


def split(a, b):
    """Scomposizione per valore posizionale.
    47+36 -> 40+30=70; 7+6=13; 70+13=83
    13+8  -> 10+0=10; 3+8=11; 10+11=21
    """
    sa, sb = str(a), str(b)
    L = max(len(sa), len(sb))
    sa, sb = sa.zfill(L), sb.zfill(L)
    steps, partials = [], []
    for i in range(L):
        w = 10 ** (L - i - 1)
        x, y = int(sa[i]) * w, int(sb[i]) * w
        if x == 0 and y == 0:
            continue
        steps.append(f"{x}+{y}={x + y}")
        partials.append(x + y)
    if not partials:
        return [f"{a}+{b}={a + b}"]
    acc = partials[0]
    for p in partials[1:]:
        steps.append(f"{acc}+{p}={acc + p}")
        acc += p
    return steps


def jump(a, b):
    """Salti sulla linea dei numeri, passando per la decina ("fare dieci").
    47+36 -> 47+30=77; 77+3=80; 80+3=83
    13+8  -> 13+7=20; 20+1=21
    """
    steps, acc = [], a
    hi, u = b - b % 10, b % 10
    if hi:
        steps.append(f"{acc}+{hi}={acc + hi}")
        acc += hi
    if u:
        r = acc % 10
        if r and r + u > 10:          # serve il "ponte" sulla decina
            k = 10 - r
            steps.append(f"{acc}+{k}={acc + k}")
            acc += k
            steps.append(f"{acc}+{u - k}={acc + u - k}")
            acc += u - k
        else:
            steps.append(f"{acc}+{u}={acc + u}")
            acc += u
    return steps or [f"{a}+0={a}"]


def comp(a, b):
    """Compensazione: arrotonda b alla decina superiore e poi correggi.
    47+36 -> 47+40=87; 87-4=83      (solo se le unità di b sono >= 6,
    13+8  -> 13+10=23; 23-2=21       altrimenti usa jump)
    """
    u = b % 10
    if u < 6:
        return jump(a, b)
    d = 10 - u
    up = b + d
    return [f"{a}+{up}={a + up}", f"{a + up}-{d}={a + b}"]


STRATEGIES = {"direct": direct, "split": split, "jump": jump, "comp": comp}


def make_example(a, b, strategy, rng=random):
    """Restituisce (prompt, completion) come stringhe."""
    if strategy == "mixed":
        strategy = rng.choice(["split", "jump", "comp"])
    steps = STRATEGIES[strategy](a, b)
    return f"{a}+{b}|", ";".join(steps) + f">{a + b}$"


def encode(s):
    return [STOI[c] for c in s]


def decode(ids):
    return "".join(ITOS[i] for i in ids)


# ---------------------------------------------------------------- verifica

STEP_RE = re.compile(r"^(\d+)([+-])(\d+)=(\d+)$")


def check_output(completion, a, b):
    """Analizza l'output generato.

    Ritorna un dict con:
      answer_ok   la risposta dopo '>' è a+b
      trace_ok    ogni passo è aritmeticamente corretto
      consistent  la risposta coincide con il risultato dell'ultimo passo
      has_trace   c'è almeno un passo
    """
    out = {"answer_ok": False, "trace_ok": False, "consistent": False,
           "has_trace": False, "parsed": False}
    s = completion.split("$")[0]
    if ">" not in s:
        return out
    trace, ans = s.rsplit(">", 1)
    if not ans.isdigit():
        return out
    out["parsed"] = True
    out["answer_ok"] = int(ans) == a + b
    if not trace:
        return out
    out["has_trace"] = True
    ok, last = True, None
    for st in trace.split(";"):
        m = STEP_RE.match(st)
        if not m:
            ok = False
            break
        x, op, y, z = int(m[1]), m[2], int(m[3]), int(m[4])
        ok &= (x + y if op == "+" else x - y) == z
        last = z
    out["trace_ok"] = bool(ok)
    out["consistent"] = last is not None and last == int(ans)
    return out


if __name__ == "__main__":
    for a, b in [(13, 8), (47, 36), (5, 3), (90, 10), (29, 7), (0, 0)]:
        for s in ["direct", "split", "jump", "comp"]:
            p, c = make_example(a, b, s)
            r = check_output(c, a, b)
            assert r["answer_ok"] and (s == "direct" or (r["trace_ok"] and r["consistent"])), (s, p, c)
            print(f"{s:7s} {p}{c}")
        print()
