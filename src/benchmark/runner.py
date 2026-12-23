"""Shared by the runs: a resumable results.csv, the scorer of a case, and the loop over patients."""
import argparse
import csv
import json
import time
import traceback

import nibabel as nib
import numpy as np
import torch

import datasets
import guard
import own_convexadam as ca
import paths
from scoring import Scorer, hd95, jacobian_stats

FIELDS = ["set", "case", "mod", "method", "seed", "status", "score", "worst_mm", "dice_per_organ", "hd95_mm",
          "folded_pct", "sdlogj", "seconds", "gpu_gb"]


class Run:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.file = folder / "results.csv"
        self.done = set()
        if self.file.exists():
            with self.file.open(newline="") as fh:
                self.done = {(r["set"], r["case"], r["mod"], r["method"], r["seed"]) for r in csv.DictReader(fh)
                             if r["status"] == "ok"}

    def has(self, key, method, seed=0):
        return (*key, method, str(seed)) in self.done

    def write(self, row):
        new = not self.file.exists()
        with self.file.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)

    def attempt(self, key, method, fn, scorers, seed=0):
        """Runs fn() -> field, scores it and writes one row. Returns whatever extra fn hands back."""
        base = dict(zip(("set", "case", "mod"), key), method=method, seed=seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        try:
            out = fn()
            field, extra = out if isinstance(out, tuple) else (out, None)
            torch.cuda.synchronize()
            seconds, gpu = time.time() - start, torch.cuda.max_memory_allocated() / 2**30
            values = scorers(field)
            self.write({**base, "status": "ok", **values, "seconds": round(seconds, 2), "gpu_gb": round(gpu, 2)})
            self.done.add((*key, method, str(seed)))
            return extra
        except torch.cuda.OutOfMemoryError:
            self.write({**base, "status": "oom"})
        except Exception:
            traceback.print_exc()
            self.write({**base, "status": "fail"})
        return None


def make_scorer(case, mod, fixed):
    """Landmark sets: mean and worst distance in mm. Label sets: Dice and HD95 averaged over the organs present."""
    if "us" in case:
        scorer = Scorer(case, fixed)
        return lambda u: {k: round(v, 5) for k, v in scorer(u).items()}
    fix = torch.from_numpy(np.asarray(nib.load(case["fixed_label"]).dataobj).astype(np.int16)).cuda()
    mov = torch.from_numpy(np.asarray(nib.load(case["moving_label"][mod]).dataobj).astype(np.int16)).cuda()
    organs = sorted(set(fix.unique().tolist()) & set(mov.unique().tolist()) - {0})
    body = fixed > 0

    def score(u):
        grid = ca._identity(u.shape[1:], u.device)
        warped = ca.sample(mov.float()[None], grid + u, "nearest", "zeros")[0].round().short()
        dice, dist = {}, []
        for o in organs:
            a, b = warped == o, fix == o
            dice[o] = float(2 * (a & b).sum() / (a.sum() + b.sum()))
            if a.any():
                dist.append(hd95(b.cpu().numpy(), a.cpu().numpy(), case["spacing"]))
        folded, sdlogj = jacobian_stats(u, body)
        return {"score": round(float(np.mean(list(dice.values()))), 5), "hd95_mm": round(float(np.mean(dist)), 3),
                "dice_per_organ": json.dumps({o: round(v, 4) for o, v in dice.items()}),
                "folded_pct": round(folded, 5), "sdlogj": round(sdlogj, 5)}
    return score


def loop(sets, name, patient, order=None):
    """Calls patient(run, set, case_id, case) over every set; --smoke: first patient of each, into output/smoke."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    guard.apply(gpu_cap_gb=14.0, min_free_ram_gb=1.0)
    run = Run(paths.OUTPUT / ("smoke" if args.smoke else name))
    todo = []
    for dataset in sets:
        cases = datasets.load(dataset)
        ids = sorted(cases)[:1] if args.smoke else sorted(cases)
        todo += [(dataset, i, cases[i]) for i in ids]
    if order:
        todo = order(todo)
    for n, (dataset, case_id, case) in enumerate(todo, 1):
        while paths.PAUSE.exists():
            time.sleep(30)
        start = time.time()
        patient(run, dataset, case_id, case)
        torch.cuda.empty_cache()
        print(f"{time.strftime('%H:%M:%S')} {n}/{len(todo)} {dataset} {case_id} "
              f"{(time.time() - start) / 60:.1f} min", flush=True)
    print("FINISHED", flush=True)
