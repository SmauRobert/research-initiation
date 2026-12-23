"""Every figure and every tested number of report/main.tex, from the results of the three benchmark runs.

    python src/visualisation/report_figures.py            # charts (CPU) and images (GPU)
    python src/visualisation/report_figures.py charts     # charts and statistics only
    python src/visualisation/report_figures.py images
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.stats import wilcoxon

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / "common"), str(SRC / "convex-adam-implementation"), str(SRC / "methods")]
import datasets  # noqa: E402
import paths  # noqa: E402

ROOT = SRC.parent
OUT = ROOT / "report" / "figures"
SETS = ["resect-pre", "resect-post", "bite-pre", "bite-post", "abdomenmrct"]
TITLES = ["RESECT pre", "RESECT post", "BITE pre", "BITE post", "Abdomen CT-MR"]
BLUE, ORANGE, AQUA, INK, GREY, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"
WIDE, NARROW = 7.16, 3.5                     # IEEE text and column width, inches

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
                     "axes.edgecolor": GREY, "axes.linewidth": 0.6, "xtick.color": GREY, "ytick.color": GREY,
                     "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def per_patient():
    """One row per (set, method, patient): the mean over the patient's modalities."""
    frames = [pd.read_csv(ROOT / "output" / run / "results.csv") for run in
              ("01_reproduce", "02_ablation", "03_extension")]
    d = pd.concat(frames)
    d = d[d.status == "ok"].drop_duplicates(["set", "case", "mod", "method"], keep="last")
    return d.groupby(["set", "method", "case"])[["score", "folded_pct", "seconds"]].mean()


# ---- charts -----------------------------------------------------------------

def reproduction(p):
    """Run 1: one dot per method, one panel per set."""
    methods = [("none", "no registration"), ("convexadam", "ConvexAdam, default"),
               ("convexadam-tuned", "ConvexAdam, tuned"), ("mcbo", "MCBO"), ("mcpo-rigid", "MCPO, pyramid only"),
               ("mcpo-deform", "MCPO, full")]
    mean = p.score.groupby(["set", "method"]).mean()
    fig, axes = plt.subplots(1, 5, figsize=(WIDE, 1.65), sharey=True)
    for ax, s, title in zip(axes, SETS, TITLES):
        values = [mean[s, m] for m, _ in methods]
        dice = s == "abdomenmrct"
        best = max(values) if dice else min(values)
        for y, v in enumerate(values):
            ax.plot([0, v], [y, y], color=GRID, lw=1, zorder=1)
            ax.scatter(v, y, s=22, color=BLUE if methods[y][0].startswith("mcpo") else GREY, zorder=2)
            ax.annotate(f"{v:.2f}", (v, y), textcoords="offset points", xytext=(5, -2.6), fontsize=7,
                        fontweight="bold" if v == best else "normal")
        ax.set_title(f"{title}\n{'Dice' if dice else 'error (mm)'}")
        ax.set_xlim(0, 1.12 if dice else 7.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(methods)), [n for _, n in methods])
    axes[0].invert_yaxis()
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(OUT / "reproduction.pdf")
    plt.close(fig)


def patients(p):
    """Error after registration against error before it, every landmark patient."""
    methods = [("convexadam-tuned", "ConvexAdam, tuned"), ("mcbo", "MCBO"), ("mcpo-deform", "MCPO, full")]
    groups = [(("resect-pre", "resect-post"), "RESECT", BLUE, "o"), (("bite-pre", "bite-post"), "BITE", ORANGE, "^")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.45), sharex=True, sharey=True)
    for ax, (m, title) in zip(axes, methods):
        ax.plot([0.8, 25], [0.8, 25], color=GREY, lw=0.7, ls="--")
        better = total = 0
        for sets, name, colour, marker in groups:
            x = np.concatenate([p.score[s, "none"].values for s in sets])
            y = np.concatenate([p.score[s, m].values for s in sets])
            ax.scatter(x, y, s=15, color=colour, marker=marker, label=name, lw=0.5, edgecolor="white")
            better, total = better + int((y < x).sum()), total + len(x)
        ax.set_title(f"{title}: {better} of {total} improved")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.8, 25)
        ax.set_ylim(0.8, 25)
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_aspect("equal")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("error before registration (mm)")
    axes[0].set_ylabel("error after (mm)")
    axes[0].legend(frameon=False, loc="upper left", handletextpad=0.1)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(OUT / "patients.pdf")
    plt.close(fig)


VARIANTS = [("no-rigid", "no rigid fit"), ("mind-r1d2", "smaller MIND (1, 2)"), ("no-mask", "no foreground mask"),
            ("levels1", "1 pyramid level"), ("no-ic", "no inverse consistency"), ("iter5", "5 Adam steps"),
            ("iter100", "100 Adam steps")]


def ablation(p):
    """Run 2: relative change of the error against full MCPO (for abdomen, of 1 - Dice); * is p < 0.05."""
    change, star = np.zeros((len(VARIANTS), 5)), np.zeros((len(VARIANTS), 5), bool)
    for j, s in enumerate(SETS):
        base = p.score[s, "full"]
        for i, (v, _) in enumerate(VARIANTS):
            other = p.score[s, v].loc[base.index]
            a, b = (1 - base, 1 - other) if s == "abdomenmrct" else (base, other)
            change[i, j] = 100 * (b.mean() / a.mean() - 1)
            diff = (b - a).values
            star[i, j] = wilcoxon(diff).pvalue < 0.05 if np.any(diff) else False
    cmap = LinearSegmentedColormap.from_list("d", [BLUE, "#f0f0f0", "#dc3c3d"])
    fig, ax = plt.subplots(figsize=(NARROW, 2.2))
    ax.imshow(change, cmap=cmap, norm=TwoSlopeNorm(0, -100, 100), aspect="auto")
    for i in range(len(VARIANTS)):
        for j in range(5):
            v = change[i, j]
            ax.text(j, i, f"{'+' if v >= 0.5 else ''}{int(round(v))}{'*' if star[i, j] else ''}", ha="center",
                    va="center", color="white" if abs(v) > 65 else INK, fontsize=7.5)
    ax.set_xticks(range(5), ["RESECT\npre", "RESECT\npost", "BITE\npre", "BITE\npost", "Abdomen\nCT-MR"])
    ax.set_yticks(range(len(VARIANTS)), [n for _, n in VARIANTS])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 5), minor=True)
    ax.set_yticks(np.arange(-0.5, len(VARIANTS)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    fig.savefig(OUT / "ablation.pdf")
    plt.close(fig)


CANDIDATES = [("full", "MCPO", "full-pyramid"), ("levels1-noic", "1 level, no IC", "levels1-noic-pyramid"),
              ("anatomix-mind", "anatomix + MIND", "anatomix-mind-pyramid"),
              ("hybrid", "MCPO pyramid + ConvexAdam", "full-pyramid"), ("mi-w1", "MI, weight 1", "full-pyramid"),
              ("mi-w10", "MI, weight 10", "full-pyramid"), ("mi-w100", "MI, weight 100", "full-pyramid")]
RESECT = ["resect-pre", "resect-post"]


def tradeoff(p):
    """Run 3: error on all RESECT patients against seconds per pair."""
    fig, ax = plt.subplots(figsize=(NARROW, 2.3))
    offsets = {"full": (-4, -11), "levels1-noic": (6, -2), "anatomix-mind": (-32, -12), "hybrid": (6, -3),
               "mi-w1": (6, -3), "mi-w10": (6, -3), "mi-w100": (6, -3)}
    for m, name, start in CANDIDATES:
        err = np.concatenate([p.score[s, m].values for s in RESECT]).mean()
        sec = np.mean([p.seconds[s, m].mean() + p.seconds[s, start].mean() for s in RESECT])
        colour = BLUE if m == "full" else AQUA if m == "levels1-noic" else GREY
        ax.scatter(sec, err, s=28, color=colour, zorder=3)
        ax.annotate(name, (sec, err), textcoords="offset points", xytext=offsets[m], fontsize=7)
    ax.set_xlabel("seconds per pair")
    ax.set_ylabel("RESECT error (mm)")
    ax.set_xlim(0, 36)
    ax.set_ylim(1.8, 5.2)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "tradeoff.pdf")
    plt.close(fig)


def statistics(p):
    """The numbers quoted in the text."""
    for m, _, start in CANDIDATES:
        row = [f"{m:14s}"]
        for s in SETS:
            row.append(f"{p.score[s, m].mean():.2f}")
        row.append(f"t={np.mean([p.seconds[s, m].mean() + p.seconds[s, start].mean() for s in RESECT]):.1f}")
        print(" ".join(row))
    split = json.loads((paths.RESULTS / "split.json").read_text())
    for m in ("levels1-noic", "anatomix-mind", "mcpo-deform-nomi"):
        for name, part in (("tune", "tune"), ("test", "test")):
            a = np.concatenate([p.score[s, "full"].loc[[int(c) for c in split[s][part]]].values for s in RESECT])
            b = np.concatenate([p.score[s, m].loc[[int(c) for c in split[s][part]]].values for s in RESECT]) \
                if m != "mcpo-deform-nomi" else None
            if b is not None:
                print(m, name, len(a), f"{a.mean():.3f} -> {b.mean():.3f} p={wilcoxon(b - a).pvalue:.2f} "
                      f"worst +{(b - a).max():.2f}")
    print("RESECT all, MCPO vs tuned ConvexAdam:")
    for s in SETS[:4]:
        a, b = p.score[s, "convexadam-tuned"], p.score[s, "mcpo-deform"]
        print(" ", s, f"better on {int((b < a).sum())}/{len(a)} p={wilcoxon(b - a).pvalue:.4f}")


# ---- images -----------------------------------------------------------------

def images():
    import contextlib

    import nibabel as nib
    import torch

    import extensions
    import own_convexadam as ca
    import successors

    tuned = json.loads((paths.RESULTS / "selection.json").read_text())["resect-pre"]["random39"]
    load = lambda f: torch.from_numpy(nib.load(f).get_fdata(dtype=np.float32))

    def warp(volume, u, mode="bilinear"):
        grid = ca._identity(u.shape[1:], u.device)
        return ca.sample(volume.cuda()[None].float(), grid + u, mode, "zeros")[0].cpu()

    def norm(x):
        x = x.numpy()
        inside = x[x != 0]
        lo, hi = np.percentile(inside, [1, 99]) if inside.size else (0, 1)
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    def show(ax, img):
        ax.imshow(np.rot90(img), cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)

    def point(ax, xy, shape, **style):               # voxel (i, j) of a slice, in the rotated picture
        ax.plot(xy[0], shape[1] - 1 - xy[1], **style)

    def crop(mask2d, pad=8):
        rows = np.where(mask2d.any(1))[0]
        cols = np.where(mask2d.any(0))[0]
        side = max(rows[-1] - rows[0], cols[-1] - cols[0]) + 2 * pad
        ci, cj = (rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2
        return ci - side / 2, ci + side / 2, cj - side / 2, cj + side / 2

    def zoom(ax, box, shape):
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(shape[1] - 1 - box[2], shape[1] - 1 - box[3])

    p = per_patient()

    def patient_at(dataset, quantile):               # chosen by error before registration, not by result
        initial = p.score[dataset, "none"].sort_values()
        return initial.index[int(round(quantile * (len(initial) - 1)))]

    def get(dataset, number):
        cases = datasets.load(dataset)
        key = next(k for k in cases if int(k) == number)
        return key, cases[key]

    # 1: what the pairs look like
    picks = [("resect-pre", "RESECT pre"), ("resect-post", "RESECT post"), ("bite-pre", "BITE pre"),
             ("abdomenmrct", "Abdomen")]
    fig, axes = plt.subplots(2, 4, figsize=(WIDE, 3.7))
    for j, (dataset, title) in enumerate(picks):
        _, case = get(dataset, patient_at(dataset, 0.5) if dataset != "abdomenmrct" else 1)
        a, b = load(case["fixed"]), load(next(iter(case["moving"].values())))
        if dataset == "abdomenmrct":
            index, axis = a.shape[2] // 2, 2
        else:
            index, axis = int(np.median(np.asarray(case["us"])[:, 2]).round()), 2
        fa, fb = a.select(axis, index), b.select(axis, index)
        show(axes[0, j], norm(fb))
        show(axes[1, j], norm(fa))
        axes[0, j].set_title(f"{title}\n{'CT' if dataset == 'abdomenmrct' else 'MRI (T1)'} (moving)")
        axes[1, j].set_title(f"{'MRI' if dataset == 'abdomenmrct' else 'ultrasound'} (fixed)")
    fig.subplots_adjust(wspace=0.04, hspace=0.14)
    fig.savefig(OUT / "data.png", dpi=250)
    plt.close(fig)

    # 2: what MIND and anatomix see in the two modalities
    _, case = get("resect-pre", patient_at("resect-pre", 0.5))
    us, mr = load(case["fixed"]), load(next(iter(case["moving"].values())))
    # the two images as given are not aligned, so the MRI is first brought over with MCPO
    u = successors.mcpo_deform(us, mr, successors.mcpo_pyramid(us, mr))
    mr = warp(mr, u)
    index = int(np.median(np.asarray(case["us"])[:, 2]).round())
    inside = us[:, :, index] > 0

    def mind(img):
        return successors.mcpo.MINDSSC(img[None, None].cuda(), 3, 3)[0, :, :, :, index].float().cpu()

    def anatomix(img):
        extensions.clear_cache()
        return extensions._anatomix(img[None, None].cuda())[0, :, :, :, index].float().cpu()

    def rgb(fa, fb):
        """Both images projected on the same three principal components of their features."""
        x = torch.cat([fa[:, inside].T, fb[:, inside].T])
        mean = x.mean(0)
        _, _, v = torch.linalg.svd(x[::7] - mean, full_matrices=False)
        y = (x - mean) @ v[:3].T
        lo, hi = np.percentile(y.numpy(), [2, 98], axis=0)
        out = []
        for part in y.split(int(inside.sum())):
            img = np.ones((*inside.shape, 3))
            img[inside.numpy()] = np.clip((part.numpy() - lo) / (hi - lo), 0, 1)
            out.append(img)
        return out

    pairs = [("image", [norm(us[:, :, index]), np.where(inside.numpy(), norm(mr[:, :, index]), 0)]),
             ("MIND-SSC", rgb(mind(us), mind(mr))), ("anatomix", rgb(anatomix(us), anatomix(mr)))]
    box = crop(inside.numpy(), 4)
    fig, axes = plt.subplots(2, 3, figsize=(NARROW, 2.5))
    for j, (name, imgs) in enumerate(pairs):
        for i, img in enumerate(imgs):
            show(axes[i, j], img)
            zoom(axes[i, j], box, inside.shape)
        axes[0, j].set_title(name)
    axes[0, 0].set_ylabel("ultrasound")
    axes[1, 0].set_ylabel("MRI, aligned")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(OUT / "features.png", dpi=300)
    plt.close(fig)

    # 3: before and after, on patients picked by their initial error, and MCPO's worst RESECT patient
    worst = p.score["resect-pre", "mcpo-deform"].idxmax()
    rows = [("resect-pre", patient_at("resect-pre", 0.75), "RESECT pre"),
            ("bite-pre", patient_at("bite-pre", 0.75), "BITE pre"),
            ("resect-pre", worst, "MCPO's worst"),
            ("abdomenmrct", patient_at("abdomenmrct", 0.5), "Abdomen")]
    fig, axes = plt.subplots(len(rows), 4, figsize=(WIDE, 7.3))
    for i, (dataset, number, title) in enumerate(rows):
        key, case = get(dataset, number)
        a, b = load(case["fixed"]), load(next(iter(case["moving"].values())))
        fields = [torch.zeros((3, *a.shape), device="cuda"), ca.register(a.cuda(), b.cuda(), tuned),
                  successors.mcpo_deform(a, b, successors.mcpo_pyramid(a, b))]
        show_abdomen = dataset == "abdomenmrct"
        if show_abdomen:
            index, axis = a.shape[2] // 2, 2
            fixed_label = load(case["fixed_label"])
            moving_label = load(next(iter(case["moving_label"].values())))
        else:
            axis = 2
            x = torch.tensor(case["us"], dtype=torch.float32, device="cuda")
            y = torch.tensor(case["mri"], dtype=torch.float32, device="cuda")
            index = int(x[:, 2].median().round())
        fa = a.select(axis, index)
        box = crop((fa > 0).numpy())
        show(axes[i, 0], norm(fa))
        zoom(axes[i, 0], box, fa.shape)
        axes[i, 0].set_ylabel(f"{title}, patient {key}")
        for j, u in enumerate(fields, 1):
            moved = warp(b, u).select(axis, index)
            ax = axes[i, j]
            if show_abdomen:
                show(ax, norm(moved))
                labels = warp(moving_label, u, "nearest").select(axis, index)
                for organ in range(1, 5):
                    for mask, colour in ((fixed_label.select(axis, index) == organ, BLUE), (labels == organ, ORANGE)):
                        if mask.any():
                            ax.contour(np.rot90(mask.numpy().astype(float)), [0.5], colors=colour, linewidths=0.8)
                dice = [float(2 * ((fixed_label == o) & (warp(moving_label, u, "nearest").round() == o)).sum()
                              / ((fixed_label == o).sum() + (warp(moving_label, u, "nearest").round() == o).sum()))
                        for o in range(1, 5)]
                ax.set_xlabel(f"Dice {np.mean(dice):.2f}", labelpad=2)
            else:
                board = (np.indices(fa.shape) // 24).sum(0) % 2
                show(ax, np.where(board == 0, norm(fa), norm(moved)))
                shift = ca.sample(u, x.T[:, :, None, None])[:, :, 0, 0].T
                error = (x + shift - y).norm(dim=1).mean().item() * case["spacing"]
                near = (x[:, 2] - index).abs() <= 12
                for target, seen in zip(x[near].cpu().numpy(), (y - shift)[near].cpu().numpy()):
                    point(ax, target, fa.shape, marker="+", color=AQUA, ms=7, mew=1.3)
                    point(ax, seen, fa.shape, marker="o", mec=ORANGE, mfc="none", ms=5, mew=1.2)
                ax.set_xlabel(f"mean error {error:.2f} mm", labelpad=2)
            zoom(ax, box, fa.shape)
    for ax, title in zip(axes[0], ["fixed image", "before", "ConvexAdam, tuned", "MCPO"]):
        ax.set_title(title)
    fig.subplots_adjust(wspace=0.04, hspace=0.14)
    fig.savefig(OUT / "examples.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["charts", "images"]
    if "charts" in what:
        p = per_patient()
        reproduction(p)
        patients(p)
        ablation(p)
        tradeoff(p)
        statistics(p)
    if "images" in what:
        images()
