import json, sys
import matplotlib; matplotlib.use("agg")
import matplotlib.pyplot as plt
m = json.load(open(sys.argv[1]))
S = ["direct", "split", "jump", "comp", "mixed"]
col = {"direct": "#4C4C4C", "split": "#2E6FB7", "jump": "#D9822B", "comp": "#B23A48", "mixed": "#6A9F58"}
d = {s: {} for s in S}
for k, v in m.items():
    s = k.split(":")[0].rsplit("_s", 1)[0]
    for mm, x in v.items():
        if x is not None: d[s].setdefault(mm, []).append(x)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
def panel(ax, metric, title, chance=None, ylim=None, strats=S, scale=1):
    import random; rnd = random.Random(0)
    for i, s in enumerate(strats):
        xs = [x * scale for x in d[s].get(metric, [])]
        if not xs: continue
        ax.scatter([i + rnd.uniform(-.12, .12) for _ in xs], xs, s=12, color=col[s], alpha=.75, lw=0)
        mu = sum(xs) / len(xs); ax.plot([i - .28, i + .28], [mu, mu], color=col[s], lw=2)
    ax.set_xticks(range(len(strats))); ax.set_xticklabels(strats, fontsize=7.5)
    if chance is not None:
        ax.axhline(chance, ls=":", color="grey", lw=1); ax.text(len(strats) - .5, chance, "chance", ha="right", va="bottom", fontsize=7, color="grey")
    if ylim: ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=9)
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.4))
panel(ax[0], "acc", "(a) test accuracy (%)", scale=100)
panel(ax[1], "carry_prompt", "(b) carry probe at '|'", chance=.553, ylim=(.4, 1))
panel(ax[2], "usum_prompt", "(c) units-sum probe at '|'", chance=.105, ylim=(0, .95))
fig.tight_layout(); fig.savefig("fig_main.svg")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
panel(ax[0], "follow", "(a) follow rate under +1 intervention", strats=S[1:], ylim=(-.03, 1))
panel(ax[1], "best_step", "(b) early-stopping step", ylim=(0, 2800))
fig.tight_layout(); fig.savefig("fig_follow.svg")
