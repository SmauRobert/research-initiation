"""The official benchmark, seed 221022: tune on the tuning patients, freeze the top 5, test once.

    python src/benchmark/convexadam_benchmark.py            # both phases; restarting skips what is already recorded
    python src/benchmark/convexadam_benchmark.py --smoke    # pipeline check on tuning patients only, in output/smoke

Phase 1: every config of our ConvexAdam on every tuning patient, scored after every step.
Phase 2: selection.json is written once (top 5 per dataset). Then ours (top 5 + default) and the authors'
package (same settings + its default) run on the test patients. A `PAUSE` file at the repository root halts it.
"""
import argparse
import csv
import functools
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "common"), str(SRC / "convex-adam-implementation")]
import datasets  # noqa: E402
import guard  # noqa: E402
import methods  # noqa: E402
import own_convexadam as ca  # noqa: E402
import paths  # noqa: E402
import selection as selection_rule  # noqa: E402
import split as patient_split  # noqa: E402
from scoring import Scorer  # noqa: E402

FIELDS = ["set", "case", "mod", "impl", "config", "stage", "status", "score", "worst_mm", "hd95_mm", "folded_pct",
          "sdlogj", "seconds", "gpu_gb", "params"]
RANDOM_CONFIGS = 40


def structured_configs():
    """Default, one setting changed at a time, and the three pairs that interact."""
    c = {"default": {}, "mask": dict(use_mask=1), "rigid": dict(rigid=1), "mask+rigid": dict(use_mask=1, rigid=1)}
    single = dict(mind_r=[2, 3], mind_d=[1, 3], grid_sp=[3, 4, 5, 8], disp_hw=[2, 3, 6, 8],
                  lambda_weight=[0, 0.5, 2.5, 5], niter=[20, 40, 160], smooth=[3, 5], adam_lr=[0.25, 1.0])
    for key, values in single.items():
        c.update({f"{key}={v}": {key: v} for v in values})
    pairs = [("grid_sp", [3, 4, 5, 6, 8], "disp_hw", [2, 3, 4, 6, 8]),
             ("lambda_weight", [0.5, 1.25, 2.5, 5], "niter", [20, 80, 160]),
             ("mind_r", [1, 2, 3], "mind_d", [1, 2, 3])]
    for a, av, b, bv in pairs:
        for x in av:
            for y in bv:
                changed = {k: v for k, v in ((a, x), (b, y)) if v != ca.DEFAULTS[k]}
                if len(changed) == 2:              # zero or one change is already in the list above
                    c[f"{a}={x},{b}={y}"] = changed
    return c


def random_configs():
    rng = np.random.default_rng(patient_split.SEED)
    pick = lambda values: values[int(rng.integers(len(values)))]  # noqa: E731
    out = {}
    for i in range(RANDOM_CONFIGS):
        out[f"random{i:02d}"] = dict(
            mind_r=pick([1, 2, 3]), mind_d=pick([1, 2, 3]), grid_sp=pick([3, 4, 5, 6, 8]),
            disp_hw=pick([2, 3, 4, 5, 6]), lambda_weight=pick([0.5, 0.75, 1.25, 2.0, 3.0]),
            niter=pick([20, 40, 80, 160]), smooth=pick([0, 3, 5]), adam_lr=pick([0.25, 0.5, 1.0]),
            use_mask=int(rng.integers(2)), rigid=int(rng.integers(2)))
    return out


def for_dataset(configs, dataset):
    """On Lung CT the foreground mask is the scoring label, so masked configs are left out."""
    if dataset != "lungct":
        return configs
    out = {}
    for name, cfg in configs.items():
        if name.startswith("random"):
            out[name] = {**cfg, "use_mask": 0}
        elif not cfg.get("use_mask"):
            out[name] = cfg
    return out


@functools.lru_cache(maxsize=4)
def image(path):
    return torch.from_numpy(nib.load(path).get_fdata(dtype=np.float32))


methods.load = image                 # the package runner then times registration only, not file reading


class Log:
    def __init__(self, f):
        self.f = f
        self.done = set()
        if f.exists():
            with f.open(newline="") as fh:
                self.done = {(r["set"], r["case"], r["mod"], r["impl"], r["config"])
                             for r in csv.DictReader(fh) if r["stage"] == "final"}

    def write(self, rows):
        new = not self.f.exists()
        with self.f.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)


def run_one(log, key, cfg, a, b, scorer, masks, curves):
    """One registration; rows for every step (ours) or the result (package), ending with a `final` row."""
    dataset, case, mod, impl, config = key
    base = dict(set=dataset, case=case, mod=mod, impl=impl, config=config, params=json.dumps(cfg))
    rows, scoring = [], [0.0]

    def add(stage, field, surface=False):
        t = time.time()
        values = {k: round(v, 5) for k, v in scorer(field, surface=surface, plausibility=stage[0].isdigit() or stage == "final").items()}
        rows.append({**base, "stage": stage, "status": "ok", **values})
        scoring[0] += time.time() - t

    def step(name, field):
        if curves or name[0].isdigit():
            add(name, field)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    try:
        if impl == "none":
            u = torch.zeros((3, *a.shape), device="cuda")
        elif impl == "ours":
            u = ca.register(a, b, cfg, masks=masks, report=step)
        else:
            full = {**ca.DEFAULTS, **cfg}
            args = {k: full[k] for k in ("mind_r", "mind_d", "grid_sp", "disp_hw", "lambda_weight", "use_mask", "rigid")}
            args.update(selected_niter=full["niter"], selected_smooth=full["smooth"])
            field = methods.convexadam(key_paths[0], key_paths[1], args, Path(tempfile.gettempdir()) / "convexadam-package")
            u = torch.from_numpy(np.asarray(field, np.float32)).cuda().movedim(-1, 0)
        torch.cuda.synchronize()
        seconds = time.time() - start - scoring[0]
        gpu = torch.cuda.max_memory_allocated() / 2**30
        add("final", u, surface=True)
        rows[-1].update(seconds=round(seconds, 2), gpu_gb=round(gpu, 2))
    except torch.cuda.OutOfMemoryError:
        rows = [{**base, "stage": "final", "status": "oom"}]
    except Exception:
        traceback.print_exc()
        rows = [{**base, "stage": "final", "status": "fail"}]
    log.write(rows)
    log.done.add(key)


key_paths = [None, None]             # files of the current pair, for the package


def run(log, dataset, case_ids, jobs, curves):
    """jobs: [(impl, config name, params)] applied to every pair of the given patients."""
    cases = datasets.load(dataset)
    for case_id in case_ids:
        case = cases[case_id]
        for mod, moving in case["moving"].items():
            todo = [j for j in jobs if (dataset, case_id, mod, j[0], j[1]) not in log.done]
            if not todo:
                continue
            while paths.PAUSE.exists():
                time.sleep(30)
            a, b = image(case["fixed"]).cuda(), image(moving).cuda()
            key_paths[:] = [case["fixed"], moving]
            if "us" in case:
                masks, labels = None, ()
            else:
                labels = (image(case["moving_label"][mod]).cuda() > 0, image(case["fixed_label"]).cuda() > 0)
                masks = (labels[1], labels[0])
            scorer = Scorer(case, a, *labels)
            start = time.time()
            for impl, name, cfg in todo:
                run_one(log, (dataset, case_id, mod, impl, name), cfg, a, b, scorer, masks, curves)
            print(time.strftime("%H:%M:%S"), dataset, case_id, mod, f"{len(todo)} runs",
                  f"{(time.time() - start) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    guard.apply(gpu_cap_gb=13.0, min_free_ram_gb=1.0)
    split = patient_split.load()
    out = paths.OUTPUT / "smoke" if args.smoke else paths.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    structured, rand = structured_configs(), random_configs()
    if args.smoke:
        structured = {k: structured[k] for k in ("default", "mask", "rigid", "disp_hw=2", "smooth=3", "grid_sp=3,disp_hw=8")}
        rand = {k: rand[k] for k in ("random00",)}
        split = {d: {"tune": s["tune"][:2], "test": s["tune"][2:3]} for d, s in split.items()}

    tuning = Log(out / "tuning.csv")
    for configs, curves in ((structured, True), (rand, False)):
        for dataset in datasets.NAMES:
            jobs = [("none", "identity", {})] + [("ours", n, c) for n, c in for_dataset(configs, dataset).items()]
            run(tuning, dataset, split[dataset]["tune"], jobs, curves)
        print("block finished", flush=True)

    selection_file = out / "selection.json"
    if not selection_file.exists():
        selection_file.write_text(json.dumps(selection_rule.select(out, split), indent=1))
    selection = json.loads(selection_file.read_text())

    test = Log(out / "test.csv")
    for dataset in datasets.NAMES:
        chosen = {"default": {}, **selection[dataset]}
        jobs = [("none", "identity", {})]
        jobs += [("ours", n, c) for n, c in chosen.items()]
        jobs += [("package", n, c) for n, c in chosen.items()]
        run(test, dataset, split[dataset]["test"], jobs, False)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
