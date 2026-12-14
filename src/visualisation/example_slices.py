"""Re-runs the selected setting on every tuning and test patient (first MR contrast) and saves one slice each
for plot_benchmark.py.

    .venv/Scripts/python -B src/visualisation/example_slices.py
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "common"), str(SRC / "convex-adam-implementation"), str(SRC / "benchmark")]

import datasets  # noqa: E402
import guard  # noqa: E402
import own_convexadam as ca  # noqa: E402
import paths  # noqa: E402
from scoring import Scorer  # noqa: E402


def image(path):
    return torch.from_numpy(nib.load(path).get_fdata(dtype=np.float32)).cuda()


def warp(volume, u, mode="bilinear"):
    grid = ca._identity(u.shape[1:], u.device)
    return ca.sample(volume[None].float(), grid + u, mode, "zeros")[0]


def main():
    guard.apply(gpu_cap_gb=13.0)
    bench = paths.RESULTS
    out = paths.OUTPUT / "visualisations" / "slices"
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((bench / "selection.json").read_text())
    split = json.loads((bench / "split.json").read_text())
    for dataset, part, case_id in [(d, p, c) for d in datasets.NAMES for p in ("tune", "test") for c in split[d][p]]:
        case = datasets.load(dataset)[case_id]
        name, cfg = next(iter(selection[dataset].items()))        # ranked first on the tuning patients
        mod, moving_file = next(iter(case["moving"].items()))
        fixed, moving = image(case["fixed"]), image(moving_file)
        if "us" in case:
            masks, labels = None, ()
        else:
            labels = (image(case["moving_label"][mod]) > 0, image(case["fixed_label"]) > 0)
            masks = (labels[1], labels[0])
        u = ca.register(fixed, moving, cfg, masks=masks)
        before, after = (Scorer(case, fixed, *labels)(f, plausibility=False)["score"] for f in (torch.zeros_like(u), u))
        if "us" in case:
            axis, index = 2, int(np.median(np.asarray(case["us"])[:, 2]).round())
            spacing = [case["spacing"]] * 3
        else:
            axis, index = 1, fixed.shape[1] // 2
            spacing = case["spacing"]
        data = dict(fixed=fixed, moving=moving, moved=warp(moving, u))
        if labels:
            data.update(fixed_label=labels[1], moving_label=labels[0], moved_label=warp(labels[0], u, "nearest"))
        slices = {k: v.select(axis, index).float().cpu().numpy() for k, v in data.items()}
        aspect = [s for i, s in enumerate(spacing) if i != axis]
        np.savez_compressed(out / f"{dataset}_{case_id}.npz", **slices, aspect=aspect, before=before, after=after,
                            case=case_id, config=name, mod=mod, dataset=dataset, part=part)
        print(dataset, part, case_id, name, round(before, 3), "->", round(after, 3))


if __name__ == "__main__":
    main()
