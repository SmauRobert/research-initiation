"""Run 1: ConvexAdam, MCBO and MCPO as published, on every multimodal set. Resumable.

    python src/benchmark/01_reproduce.py            # skips what output/01_reproduce/results.csv already has
    python src/benchmark/01_reproduce.py --smoke    # first patient of every set, into output/smoke

A file named PAUSE at the repository root makes it wait before the next patient.
"""
import json
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "common"), str(SRC / "convex-adam-implementation"), str(SRC / "methods"),
                str(SRC / "benchmark")]
import methods  # noqa: E402
import own_convexadam as ca  # noqa: E402
import paths  # noqa: E402
import successors  # noqa: E402
from runner import loop, make_scorer  # noqa: E402

SETS = ("resect-pre", "bite-pre", "abdomenmrct", "bite-post", "resect-post")
TUNED = json.loads((paths.RESULTS / "selection.json").read_text())["resect-pre"]["random39"]
REFINEMENTS = (("mcpo-deform", True), ("mcpo-deform-nomi", False))      # as released, and without the MI term


def package_args(cfg):
    full = {**ca.DEFAULTS, **cfg}
    args = {k: full[k] for k in ("mind_r", "mind_d", "grid_sp", "disp_hw", "lambda_weight", "use_mask", "rigid")}
    return {**args, "selected_niter": full["niter"], "selected_smooth": full["smooth"]}


def patient(run, dataset, case_id, case):
    work = Path(tempfile.gettempdir()) / "convexadam-package"
    levels, scorers = {}, {}
    for mod, moving in case["moving"].items():
        key = (dataset, case_id, mod)
        fix = case["fixed"]
        a, b = (torch.from_numpy(nib.load(f).get_fdata(dtype=np.float32)) for f in (fix, moving))
        ga, gb = a.cuda(), b.cuda()
        score = scorers[mod] = make_scorer(case, mod, ga)

        if not run.has(key, "none"):
            run.attempt(key, "none", lambda: torch.zeros((3, *a.shape), device="cuda"), score)
        for name, cfg in (("convexadam", {}), ("convexadam-rigid", {"rigid": 1}), ("convexadam-tuned", TUNED)):
            if not run.has(key, name):
                run.attempt(key, name, lambda: torch.from_numpy(np.asarray(
                    methods.convexadam(fix, moving, package_args(cfg), work), np.float32)).cuda().movedim(-1, 0), score)
        if not run.has(key, "ours-tuned"):
            run.attempt(key, "ours-tuned", lambda: ca.register(ga, gb, TUNED), score)
        del ga, gb

        # MCBO: the four levels are computed once, every fusion of them is then free
        names = ["mcbo", "mcbo-code-weights", "mcbo-no-subvolume"] + [f"mcbo-level{g}" for g in (1, 2, 4, 6)]
        both = len(case["moving"]) == 2 and not all(run.has((dataset, case_id, "both"), n)
                                                     for n in ("mcbo-max", "mcbo-mean"))
        if both or not all(run.has(key, n) for n in names):
            def compute():
                out = successors.mcbo_levels(fix, moving, a, b)
                return successors.fuse(out, successors.PAPER_WEIGHTS), out
            if not run.has(key, "mcbo"):
                levels[mod] = run.attempt(key, "mcbo", compute, score)
            else:
                levels[mod] = successors.mcbo_levels(fix, moving, a, b)
            got = levels[mod]
            if got:
                variants = {"mcbo-code-weights": lambda: successors.fuse(got, successors.CODE_WEIGHTS),
                            "mcbo-no-subvolume": lambda: successors.fuse({g: got[g] for g in (2, 4, 6)},
                                                                         successors.PAPER_WEIGHTS),
                            **{f"mcbo-level{g}": (lambda g=g: got[g]) for g in (1, 2, 4, 6)}}
                for name, fn in variants.items():
                    if not run.has(key, name):
                        run.attempt(key, name, fn, score)

        if not all(run.has(key, n) for n in ("mcpo-rigid", "mcpo-deform", "mcpo-deform-nomi")):
            def rigid():
                return successors.mcpo_rigid(fix, moving)
            if not run.has(key, "mcpo-rigid"):
                start = run.attempt(key, "mcpo-rigid", rigid, score)
            else:
                start = rigid()[1]
            if start is not None:
                for name, mi in REFINEMENTS:
                    if not run.has(key, name):
                        run.attempt(key, name, lambda: successors.mcpo_deform(a, b, start, mi), score)

    # MCBO as released merges the two MR contrasts into one field (maximum of the signed displacements)
    if len(levels) == 2 and all(levels.values()):
        first, second = levels.values()
        score = next(iter(scorers.values()))
        for name, merge in (("mcbo-max", torch.maximum), ("mcbo-mean", lambda x, y: (x + y) / 2)):
            key = (dataset, case_id, "both")
            if not run.has(key, name):
                run.attempt(key, name, lambda: successors.fuse(
                    {g: merge(first[g], second[g]) for g in first}, successors.PAPER_WEIGHTS), score)


if __name__ == "__main__":
    loop(SETS, "01_reproduce", patient)
