"""The rule that picks the top 5 settings from the tuning scores (fixed before the benchmark ran).

RESECT: lowest mean landmark error. Lung CT: highest mean lung Dice among configs with at most 1.0 % folded
voxels inside the lung. Per patient, the T1 and FLAIR results are averaged.
"""
import csv
import json
from collections import defaultdict

import numpy as np

import datasets

NUMBERS = ("score", "worst_mm", "hd95_mm", "folded_pct", "sdlogj", "seconds", "gpu_gb")
MAX_FOLDED_LUNG = 1.0


def read(f):
    """{(set, impl, config, stage): {case: {mod: row}}} and {(set, config): params}."""
    table, params = defaultdict(lambda: defaultdict(dict)), {}
    if f.exists():
        with f.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r["status"] != "ok":
                    continue
                for k in NUMBERS:
                    r[k] = float(r[k]) if r[k] else None
                table[(r["set"], r["impl"], r["config"], r["stage"])][r["case"]][r["mod"]] = r
                params[(r["set"], r["config"])] = json.loads(r["params"])
    return table, params


def per_patient(table, key, cases, mods, field="score"):
    """One value per patient (mean over MR contrasts), or None unless every pair is there."""
    got = table.get(key)
    if not got or any(c not in got or set(got[c]) < mods[c] for c in cases):
        return None
    values = [[got[c][m][field] for m in mods[c]] for c in cases]
    if any(v is None for row in values for v in row):
        return None
    return np.array([np.mean(row) for row in values])


def mods_of(dataset):
    return {c: set(v["moving"]) for c, v in datasets.load(dataset).items()}


def ranked(table, dataset, cases, mods):
    """Complete configs of our implementation, best first, under the selection rule."""
    lower = dataset.startswith("resect")
    out = []
    for (d, impl, config, stage) in list(table):
        if d != dataset or impl != "ours" or stage != "final":
            continue
        score = per_patient(table, (d, impl, config, stage), cases, mods)
        if score is None:
            continue
        if not lower and per_patient(table, (d, impl, config, stage), cases, mods, "folded_pct").mean() > MAX_FOLDED_LUNG:
            continue
        out.append((score.mean(), config))
    return [c for _, c in sorted(out, reverse=not lower)]


def select(out, split):
    table, params = read(out / "tuning.csv")
    return {d: {c: params[(d, c)] for c in ranked(table, d, split[d]["tune"], mods_of(d))[:5]} for d in datasets.NAMES}
