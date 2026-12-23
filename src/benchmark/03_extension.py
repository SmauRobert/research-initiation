"""Run 3: candidate improvements of MCPO, on every multimodal set. Resumable.

    python src/benchmark/03_extension.py            # skips what output/03_extension/results.csv already has
    python src/benchmark/03_extension.py --smoke    # first patient of every set, into output/smoke

The RESECT tuning patients come first: the choice between candidates is made on them alone. The baseline rows
(MCPO as released) are those of output/02_ablation. A file named PAUSE at the repository root makes it wait.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "common"), str(SRC / "convex-adam-implementation"), str(SRC / "methods"),
                str(SRC / "benchmark")]
import extensions  # noqa: E402
import paths  # noqa: E402
import successors  # noqa: E402
from runner import loop, make_scorer  # noqa: E402

SETS = ("resect-pre", "resect-post", "bite-pre", "bite-post", "abdomenmrct")
TUNED = json.loads((paths.RESULTS / "selection.json").read_text())["resect-pre"]["random39"]
TUNE = {s: set(v["tune"]) for s, v in json.loads((paths.RESULTS / "split.json").read_text()).items()}
MI_WEIGHTS = (1, 10, 100)


def tuning_first(todo):
    return sorted(todo, key=lambda t: t[1] not in TUNE.get(t[0], ()))


def patient(run, dataset, case_id, case):
    for mod, moving in case["moving"].items():
        key = (dataset, case_id, mod)
        fix = case["fixed"]
        a, b = (torch.from_numpy(nib.load(f).get_fdata(dtype=np.float32)) for f in (fix, moving))
        score = make_scorer(case, mod, a.cuda())
        extensions.clear_cache()

        def attempt(name, fn):
            if not run.has(key, name):
                return run.attempt(key, name, fn, score)

        # MCPO's own pyramid: the start of the hybrid and of the mutual-information refinements
        needs = ["hybrid", *(f"mi-w{w}" for w in MI_WEIGHTS)]
        if not all(run.has(key, n) for n in needs):
            start = successors.mcpo_pyramid(a, b)
            attempt("hybrid", lambda: extensions.hybrid(a, b, start, TUNED))
            for w in MI_WEIGHTS:
                attempt(f"mi-w{w}", lambda: extensions.mcpo_mi(a, b, start, w))

        # one pyramid level and no inverse consistency, together (each alone is in run 2)
        def pyramid(**changes):
            out = successors.mcpo_pyramid(a, b, **changes)
            return successors.as_field(out), out

        def both(name, context, changes):
            if run.has(key, name) and run.has(key, f"{name}-pyramid"):
                return
            with context():
                if not run.has(key, f"{name}-pyramid"):
                    start = attempt(f"{name}-pyramid", lambda: pyramid(**changes))
                else:
                    start = pyramid(**changes)[1]
                if start is not None:
                    attempt(name, lambda: successors.mcpo_deform(a, b, start))

        both("levels1-noic", extensions.contextlib.nullcontext, {"grids": (6,), "ic": False})
        both("anatomix-raw", lambda: extensions.anatomix_features(False), {})
        both("anatomix-l2", lambda: extensions.anatomix_features(True), {})
        both("anatomix-mind", lambda: extensions.anatomix_features(False, with_mind=True), {})


if __name__ == "__main__":
    loop(SETS, "03_extension", patient, order=tuning_first)
