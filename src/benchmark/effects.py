"""How reliable is each setting's effect: paired gain over the default per patient, bootstrap 95 % interval,
Wilcoxon p (Holm-corrected over all comparisons) and Spearman correlation between setting value and score.

    .venv/Scripts/python -B src/benchmark/effects.py        # writes output/convexadam/effects.txt
"""
import collections
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

OUT = str(Path(__file__).resolve().parents[2] / "output" / "convexadam") + "/"
sys.stdout = open(OUT + "effects.txt", "w", encoding="utf-8")
rng = np.random.default_rng(221022)


def load(name):
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(OUT + name)):
        if r["stage"] == "final" and r["score"]:
            acc[r["set"], r["impl"], r["config"]][r["case"]].append(float(r["score"]))
    return {k: {c: st.mean(v) for c, v in d.items()} for k, d in acc.items()}


def paired(a, b, lower):
    """gain of b over a per patient, positive = better"""
    cases = sorted(a)
    d = np.array([(a[c] - b[c]) if lower else (b[c] - a[c]) for c in cases])
    boot = rng.choice(d, (20000, len(d))).mean(1)
    p = wilcoxon(d).pvalue if np.any(d) else 1.0
    return d.mean(), np.percentile(boot, [2.5, 97.5]), int((d > 0).sum()), len(d), p


tune, test = load("tuning.csv"), load("test.csv")
SWEEPS = dict(disp_hw=[2, 3, 4, 6, 8], grid_sp=[3, 4, 5, 6, 8], lambda_weight=[0.5, 1.25, 2.5, 5],
              niter=[20, 40, 80, 160], adam_lr=[.25, .5, 1.0], mind_d=[1, 2, 3], mind_r=[1, 2, 3], smooth=[0, 3, 5])
DEF = dict(disp_hw=4, grid_sp=6, lambda_weight=1.25, niter=80, adam_lr=.5, mind_d=2, mind_r=1, smooth=0)
sets = ("resect-pre", "resect-post", "lungct")
rows = []
for s in sets:
    lower = s != "lungct"
    base = tune[s, "ours", "default"]
    names = [f"{k}={v}" for k, vs in SWEEPS.items() for v in vs if v != DEF[k]]
    names += ["lambda_weight=0"] + (["mask", "rigid", "mask+rigid"] if lower else ["rigid"])
    for n in names:
        rows.append((s, n, *paired(base, tune[s, "ours", n], lower)))
# Holm correction over every comparison
order = sorted(range(len(rows)), key=lambda i: rows[i][-1])
adj, running = [0] * len(rows), 0
for rank, i in enumerate(order):
    running = max(running, min(1, rows[i][-1] * (len(rows) - rank)))
    adj[i] = running
print(len(rows), "comparisons")
for r, q in zip(rows, adj):
    s, n, g, ci, k, m, p = r
    print(f"{s:11} {n:18} gain {g:+.3f} CI [{ci[0]:+.3f},{ci[1]:+.3f}] better {k}/{m} p {p:.4f} holm {q:.4f}")

print("\nSpearman per patient between the setting value and the score (sign: + = larger value, higher score)")
for s in sets:
    for k, vs in SWEEPS.items():
        names = ["default" if v == DEF[k] else f"{k}={v}" for v in vs]
        rho = []
        for c in tune[s, "ours", "default"]:
            y = [tune[s, "ours", n][c] for n in names]
            rho.append(spearmanr(vs, y).statistic)
        rho = np.array(rho)
        print(f"{s:11} {k:14} median rho {np.median(rho):+.2f}  positive in {(rho > 0).sum()}/{len(rho)}")

print("\nTest: tuned vs default")
for s in sets:
    best = next(iter(json.load(open(OUT + "selection.json"))[s]))
    g, ci, k, m, p = paired(test[s, "ours", "default"], test[s, "ours", best], s != "lungct")
    print(f"{s:11} gain {g:+.3f} CI [{ci[0]:+.3f},{ci[1]:+.3f}] better {k}/{m} p {p:.4f}")
