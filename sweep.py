"""Esperimento completo: tutte le strategie × più seed, metriche e test statistici.

    python sweep.py run     --regime full --seeds 8
    python sweep.py run     --regime low  --seeds 8
    python sweep.py analyze --regime full

Regimi (lo split train/test è fisso dentro ogni regime, identico per tutte le
strategie e tutti i seed):
    full   test_frac 0.2 -> 7200 train / 800 val / 2000 test
    low    test_frac 0.8 -> 1800 train / 200 val / 8000 test   (pochi dati)

`run` lancia train.py (early stopping) per ogni strategia e seed, salvando in
runs/<regime>/<strategia>_s<seed>.pt; i checkpoint già presenti sono saltati.

`analyze` calcola per ogni checkpoint (con cache in runs/<regime>/metrics.json):
    acc          accuratezza sul test (generazione libera)
    trace_ok     frazione di tracce aritmeticamente corrette (solo strategie con traccia)
    carry_prompt accuratezza massima fra i layer del probe lineare 'carry' sul '|'
    usum_prompt  idem per 'units_sum'
    follow       intervento: ultimo passo della traccia alterato di +1, frazione
                 di risposte che seguono la traccia invece della verità
    best_step    step scelto dall'early stopping
e poi, per ogni metrica: media e IC 95% (t di Student) per strategia, e
confronti a coppie con test esatto a permutazione sulla differenza delle medie
(bilaterale), p-value corretti con Holm dentro ciascuna metrica.
"""
import argparse
import itertools
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

STRATEGIES = ["direct", "split", "jump", "comp", "mixed"]
REGIMES = {"full": 0.2, "low": 0.8}
METRICS = ["acc", "trace_ok", "carry_prompt", "usum_prompt", "follow", "best_step"]
ROOT = Path(__file__).resolve().parent


# ------------------------------------------------------------------ training

def run(args):
    out = ROOT / "runs" / args.regime
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in range(1, args.seeds + 1):
        for st in STRATEGIES:
            ck = out / f"{st}_s{s}.pt"
            if not ck.exists():
                jobs.append((st, s, ck))
    print(f"{len(jobs)} run da fare in {out} ({args.jobs} in parallelo)", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, (os.cpu_count() or 4) // args.jobs)))

    def one(job):
        st, s, ck = job
        cmd = [sys.executable, "-u", str(ROOT / "train.py"), "--strategy", st, "--seed", str(s),
               "--test-frac", str(REGIMES[args.regime]), "--patience", str(args.patience),
               "--eval-every", str(args.eval_every), "--steps", str(args.steps),
               "--out", str(ck)]
        with open(ck.with_suffix(".log"), "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        print(f"  {'ok ' if r.returncode == 0 else 'ERR'} {ck.name}", flush=True)
        return r.returncode

    with ThreadPoolExecutor(args.jobs) as ex:
        codes = list(ex.map(one, jobs))
    if any(codes):
        sys.exit(f"{sum(c != 0 for c in codes)} run falliti: guarda i .log")


# ------------------------------------------------------------------ metriche

@torch.no_grad()
def follow_rate(model, ck, test, strategy, limit, delta=1):
    """Frazione di risposte che seguono l'ultimo passo alterato di +delta."""
    from strategies import STOI, decode, encode, make_example
    strat = "jump" if strategy == "mixed" else strategy
    groups = {}
    for a, b in test[:limit]:
        p, c = make_example(a, b, strat)
        steps = c.split(">")[0].split(";")
        lhs, res = steps[-1].split("=")
        steps[-1] = f"{lhs}={int(res) + delta}"
        forced = p + ";".join(steps) + ">"
        groups.setdefault(len(forced), []).append((forced, a + b))
    follow = n = 0
    dev = next(model.parameters()).device
    for L, grp in groups.items():
        for i in range(0, len(grp), 512):
            chunk = grp[i:i + 512]
            x = torch.tensor([encode(f) for f, _ in chunk], device=dev)
            outs = model.generate(x, ck["ctx"] - L, STOI["$"])
            for (_, true), o in zip(chunk, outs.tolist()):
                ans = decode(o).split("$")[0]
                follow += ans.isdigit() and int(ans) == true + delta
                n += 1
    return follow / n


def metrics_for(path, follow_limit):
    from model import TinyGPT
    from probe import TARGETS, collect, fit_probe
    from strategies import VOCAB
    from train import make_split
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    model = TinyGPT(len(VOCAB), ck["ctx"], a["d"], a["heads"], a["layers"])
    model.load_state_dict(ck["state"])
    model.eval()
    tr, te = make_split(a["max"], a["test_frac"], a["split_seed"])
    t = ck["test"]
    m = {"acc": t["answer_ok"] / t["n"],
         "trace_ok": t["trace_ok"] / t["with_trace"] if t.get("with_trace") else None,
         "best_step": a.get("best_step", a["steps"])}
    Htr = collect(model, tr, a["strategy"], "prompt", ck["ctx"])
    Hte = collect(model, te, a["strategy"], "prompt", ck["ctx"])
    for key, target in [("carry_prompt", "carry"), ("usum_prompt", "units_sum")]:
        fn, n_cls = TARGETS[target]
        ytr = torch.tensor([fn(x, y) for x, y in tr])
        yte = torch.tensor([fn(x, y) for x, y in te])
        m[key] = max(fit_probe(Htr[l], ytr, Hte[l], yte, n_cls)[0] for l in range(Htr.size(0)))
    m["follow"] = None if a["strategy"] == "direct" else follow_rate(
        model, ck, te, a["strategy"], follow_limit)
    return m


# ------------------------------------------------------------------ statistica

# quantili t di Student a 0.975, gdl 1..30 (oltre: 1.96)
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def mean_ci(xs):
    n = len(xs)
    mu = sum(xs) / n
    if n < 2:
        return mu, float("nan")
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    t = T975[n - 2] if n - 1 <= len(T975) else 1.96
    return mu, t * sd / math.sqrt(n)


def perm_test(x, y, n_mc=20000, seed=0):
    """Test a permutazione bilaterale sulla differenza delle medie.
    Esatto se le combinazioni sono <= 50k, altrimenti Monte Carlo."""
    pooled, nx = x + y, len(x)
    obs = abs(sum(x) / nx - sum(y) / len(y))
    tot = sum(pooled)
    eps = 1e-12

    def stat(sx):
        return abs(sx / nx - (tot - sx) / len(y))

    if math.comb(len(pooled), nx) <= 50000:
        hits = cnt = 0
        for idx in itertools.combinations(range(len(pooled)), nx):
            cnt += 1
            hits += stat(sum(pooled[i] for i in idx)) >= obs - eps
        return hits / cnt
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_mc):
        rng.shuffle(pooled)
        hits += stat(sum(pooled[:nx])) >= obs - eps
    return (hits + 1) / (n_mc + 1)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run_max = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run_max
    return adj


def analyze(args):
    out = ROOT / "runs" / args.regime
    cache_path = out / "metrics.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cks = sorted(out.glob("*.pt"))
    if not cks:
        sys.exit(f"nessun checkpoint in {out}: lancia prima `sweep.py run`")
    for i, ck in enumerate(cks, 1):
        key = f"{ck.name}:{ck.stat().st_mtime_ns}"
        if key not in cache:
            print(f"  metriche {i}/{len(cks)} {ck.name}", flush=True)
            cache[key] = metrics_for(ck, args.follow_limit)
            cache_path.write_text(json.dumps(cache, indent=1))
    data = {st: {m: [] for m in METRICS} for st in STRATEGIES}
    for key, m in cache.items():
        name = key.split(":")[0]
        if not (out / name).exists():
            continue
        st = name.rsplit("_s", 1)[0]
        for k in METRICS:
            if m.get(k) is not None:
                data[st][k].append(m[k])

    lines = [f"# regime={args.regime} (test_frac {REGIMES[args.regime]})\n"]
    for metric in METRICS:
        groups = {st: data[st][metric] for st in STRATEGIES if data[st][metric]}
        if not groups:
            continue
        fmt = (lambda v: f"{v:7.0f}") if metric == "best_step" else (lambda v: f"{v:7.4f}")
        lines.append(f"## {metric}")
        lines.append(f"{'strategia':10s} {'n':>3s} {'media':>7s} {'±IC95':>7s} {'min':>7s} {'max':>7s}")
        for st, xs in groups.items():
            mu, ci = mean_ci(xs)
            lines.append(f"{st:10s} {len(xs):3d} {fmt(mu)} {fmt(ci)} {fmt(min(xs))} {fmt(max(xs))}")
        pairs = list(itertools.combinations(groups, 2))
        if pairs:
            ps = [perm_test(groups[s1], groups[s2]) for s1, s2 in pairs]
            adj = holm(ps)
            lines.append(f"\n{'confronto':18s} {'diff':>8s} {'p':>8s} {'p Holm':>8s}")
            for (s1, s2), p, pa in zip(pairs, ps, adj):
                d = sum(groups[s1]) / len(groups[s1]) - sum(groups[s2]) / len(groups[s2])
                star = " *" if pa < 0.05 else ""
                lines.append(f"{s1 + ' - ' + s2:18s} {d:+8.4f} {p:8.4f} {pa:8.4f}{star}")
        lines.append("")
    lines.append("diff = media(prima) - media(seconda); * = p Holm < 0.05\n"
                 "test esatto a permutazione sulla differenza delle medie, bilaterale;\n"
                 "correzione di Holm sui confronti a coppie dentro ciascuna metrica.")
    text = "\n".join(lines)
    print(text)
    (out / "report.txt").write_text(text + "\n")
    print(f"\nsalvato {out / 'report.txt'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--regime", choices=REGIMES, default="full")
    r.add_argument("--seeds", type=int, default=8)
    r.add_argument("--jobs", type=int, default=1,
                   help="run in parallelo (su una sola GPU di solito conviene 1)")
    r.add_argument("--patience", type=int, default=3)
    r.add_argument("--eval-every", type=int, default=200)
    r.add_argument("--steps", type=int, default=3000)
    z = sub.add_parser("analyze")
    z.add_argument("--regime", choices=REGIMES, default="full")
    z.add_argument("--follow-limit", type=int, default=1000,
                   help="problemi di test usati per l'intervento (per velocità)")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else analyze(args)


if __name__ == "__main__":
    main()
