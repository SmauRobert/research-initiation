"""Run 2: MCPO with one part changed at a time, on every multimodal set. Resumable.

    python src/benchmark/02_ablation.py            # skips what output/02_ablation/results.csv already has
    python src/benchmark/02_ablation.py --smoke    # first patient of every set, into output/smoke

Each variant gives two rows: `<name>-pyramid` (before the refinement) and `<name>` (after it).
The MCBO ablations need no run of their own: their rows are in output/01_reproduce.
A file named PAUSE at the repository root makes it wait before the next patient.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "common"), str(SRC / "convex-adam-implementation"), str(SRC / "methods"),
                str(SRC / "benchmark")]
import successors  # noqa: E402
from runner import loop, make_scorer  # noqa: E402

SETS = ("resect-pre", "resect-post", "bite-pre", "bite-post", "abdomenmrct")
# name: (changes to the pyramid, changes to the refinement)
VARIANTS = {
    "full": ({}, {}),
    "no-rigid": ({"rigid": False}, {}),
    "levels1": ({"grids": (6,)}, {}),
    "levels2": ({"grids": (6, 5)}, {}),
    "levels3": ({"grids": (6, 5, 4)}, {}),
    "no-ic": ({"ic": False}, {}),
    "no-mask": ({"use_mask": False}, {"use_mask": False}),
    "mind-r1d2": ({"mind_r": 1, "mind_d": 2}, {"mind_r": 1, "mind_d": 2}),
}
ITERATIONS = (5, 100)           # refinement length on the full pyramid; the authors use 20


def patient(run, dataset, case_id, case):
    for mod, moving in case["moving"].items():
        key = (dataset, case_id, mod)
        a, b = (torch.from_numpy(nib.load(f).get_fdata(dtype=np.float32)) for f in (case["fixed"], moving))
        score = make_scorer(case, mod, a.cuda())
        for name, (pyramid, refine) in VARIANTS.items():
            extra = [f"iter{n}" for n in ITERATIONS] if name == "full" else []
            if all(run.has(key, m) for m in [name, f"{name}-pyramid", *extra]):
                continue

            def compute():
                start = successors.mcpo_pyramid(a, b, **pyramid)
                return successors.as_field(start), start
            if not run.has(key, f"{name}-pyramid"):
                start = run.attempt(key, f"{name}-pyramid", compute, score)
            else:
                start = compute()[1]
            if start is None:
                continue
            if not run.has(key, name):
                run.attempt(key, name, lambda: successors.mcpo_deform(a, b, start, **refine), score)
            for n, label in zip(ITERATIONS, extra):
                if not run.has(key, label):
                    run.attempt(key, label, lambda: successors.mcpo_deform(a, b, start, selected_niter=n), score)


if __name__ == "__main__":
    loop(SETS, "02_ablation", patient)
