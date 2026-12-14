"""Figures of the official benchmark, from tuning.csv, test.csv and the example slices.

    .venv/Scripts/python -B src/visualisation/plot_benchmark.py
"""
import collections
import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[2] / "output" / "convexadam"
FIG = OUT.parent / "visualisations"
DEFAULTS = dict(mind_r=1, mind_d=2, grid_sp=6, disp_hw=4, lambda_weight=1.25, niter=80, smooth=0, adam_lr=0.5,
                use_mask=0, rigid=0)
SETS = {"resect-pre": "RESECT before resection", "resect-post": "RESECT after resection", "lungct": "Lung CT"}
UNIT = {"resect-pre": "landmark error, mm (lower is better)", "resect-post": "landmark error, mm (lower is better)",
        "lungct": "lung Dice (higher is better)"}
PART = {"test": "Test patient", "tuning": "Tuning patient (the setting was chosen on these)"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GREY, BLUE, ORANGE, AQUA, VIOLET = "#9c9c9c", "#257de0", "#f47230", "#00a888", "#6a4ce2"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "axes.axisbelow": True, "axes.titlesize": 10, "savefig.dpi": 170, "legend.frameon": False})


def read(name):
    with (OUT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def per_patient(rows):
    """{(set, impl, config, stage): {patient: score}}, T1 and FLAIR averaged."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["score"]:
            acc[r["set"], r["impl"], r["config"], r["stage"]][r["case"]].append(float(r["score"]))
    return {k: {c: st.mean(v) for c, v in d.items()} for k, d in acc.items()}


def save(fig, name, note):
    fig.text(0.01, -0.01, note, color=MUTED, fontsize=8, va="top")
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def test_comparison(test, selection):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (s, title) in zip(axes, SETS.items()):
        best = next(iter(selection[s]))
        bars = [("none", "identity", "no\nregistration", GREY), ("ours", "default", "ours\ndefault", BLUE),
                ("package", "default", "official\ndefault", ORANGE), ("ours", best, "ours\ntuned", BLUE),
                ("package", best, "official\ntuned", ORANGE)]
        for x, (impl, cfg, _, colour) in enumerate(bars):
            values = list(test[s, impl, cfg, "final"].values())
            ax.scatter(x + np.linspace(-.17, .17, len(values)), values, s=24, color=colour, alpha=.55,
                       edgecolors="white", linewidths=.8, zorder=3)
            mean = st.mean(values)
            ax.hlines(mean, x - .32, x + .32, color=colour, linewidth=3, zorder=4)
            ax.annotate(f"{mean:.3f}" if s == "lungct" else f"{mean:.2f}", (x, 1.01), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(bars)), [b[2] for b in bars], fontsize=8)
        ax.set_title(f"{title}: {len(values)} test patients", pad=20)
        ax.set_ylabel(UNIT[s])
    fig.tight_layout(w_pad=2)
    save(fig, "1_test_results.png", "Line and number: mean. Dots: one patient each. Tuned = the setting ranked first on the tuning patients.")


def per_step(test, selection):
    names = {"none": "none", "1_match": "match", "2_convex": "convex", "3_inverse": "inverse\nconsist.",
             "4_adam": "Adam", "5_rigid": "rigid fit", "6_smooth": "smooth"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (s, title) in zip(axes, SETS.items()):
        best = next(iter(selection[s]))
        for cfg, label, colour in (("default", "default settings", GREY), (best, "tuned settings", BLUE)):
            stages = [k for k in names if k == "none" or (s, "ours", cfg, k) in test]
            values = [st.mean(test[(s, "none", "identity", "final") if k == "none" else (s, "ours", cfg, k)].values())
                      for k in stages]
            ax.plot(range(len(stages)), values, marker="o", markersize=7, linewidth=2, color=colour, label=label)
            for x, v in enumerate(values):
                if cfg != "default":
                    ax.annotate(f"{v:.3f}" if s == "lungct" else f"{v:.2f}", (x, v), textcoords="offset points",
                                xytext=(0, -15 if s != "lungct" or x == 0 else 9), ha="center", fontsize=8)
            if cfg != "default":
                ax.set_xticks(range(len(stages)), [names[k] for k in stages], fontsize=8)
        ax.margins(y=.18)
        ax.set_title(title)
        ax.set_ylabel(UNIT[s])
    axes[0].legend()
    fig.tight_layout(w_pad=2)
    save(fig, "2_after_each_step.png", "Test patients, our implementation: mean score of the field as it stands after each step.")


def tuning_value(rows):
    """{(set, frozenset of full settings): mean score} for the non-random configs."""
    scores, out = per_patient(rows), {}
    for r in rows:
        if r["stage"] == "final" and r["impl"] == "ours" and not r["config"].startswith("random"):
            full = {**DEFAULTS, **json.loads(r["params"])}
            out[r["set"], frozenset(full.items())] = st.mean(scores[r["set"], "ours", r["config"], "final"].values())
    return out


def lookup(values, s, **changed):
    return values.get((s, frozenset({**DEFAULTS, **changed}.items())))


SWEEPS = {"disp_hw": ("search half-width (disp_hw)", [2, 3, 4, 6, 8]),
          "grid_sp": ("grid spacing (grid_sp)", [3, 4, 5, 6, 8]),
          "lambda_weight": ("smoothness weight (lambda)\n0 switches Adam off", [0, .5, 1.25, 2.5, 5]),
          "niter": ("Adam steps (niter)", [20, 40, 80, 160]),
          "adam_lr": ("Adam learning rate", [.25, .5, 1.0]),
          "mind_d": ("MIND neighbour distance", [1, 2, 3]),
          "mind_r": ("MIND patch radius", [1, 2, 3]),
          "smooth": ("output smoothing kernel", [0, 3, 5])}


def one_at_a_time(values):
    for file, sets, colours, ylabel in (
            ("3_settings_resect.png", ["resect-pre", "resect-post"], [AQUA, VIOLET], "landmark error, mm (lower is better)"),
            ("4_settings_lung.png", ["lungct"], [AQUA], "lung Dice (higher is better)")):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey=True)
        for ax, (key, (label, xs)) in zip(axes.flat, SWEEPS.items()):
            for s, colour in zip(sets, colours):
                ys = [lookup(values, s, **{key: x}) for x in xs]
                ax.plot(range(len(xs)), ys, marker="o", markersize=6, linewidth=2, color=colour, label=SETS[s])
                d = xs.index(DEFAULTS[key])
                ax.scatter([d], [ys[d]], s=130, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4)
            ax.set_xticks(range(len(xs)), [f"{x:g}" for x in xs])
            ax.set_title(label, fontsize=9)
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        if len(sets) > 1:
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.04))
        fig.tight_layout(h_pad=2)
        save(fig, file, "Tuning patients, one setting changed from the default at a time. Black ring: the default.")


def examples():
    def show(ax, image, aspect, title, **kw):
        ax.imshow(image.T, origin="lower", aspect=aspect[1] / aspect[0], interpolation="nearest",
                  **(kw or {"cmap": "gray"}))
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()

    def norm(x):
        top = np.percentile(x[x > x.min()], 99) if (x > x.min()).any() else 1
        return np.clip((x - x.min()) / (top - x.min()), 0, 1)

    for f in sorted((FIG / "slices").glob("*.npz")):
        d = np.load(f)
        part = "tuning" if str(d["part"]) == "tune" else "test"
        (FIG / "examples" / part).mkdir(parents=True, exist_ok=True)
        (lung_figure if str(d["dataset"]) == "lungct" else mri_us_figure)(d, show, norm, part)


def mri_us_figure(d, show, norm, part):
    fixed, before, after = (norm(d[k]) for k in ("fixed", "moving", "moved"))
    i, j = np.indices(fixed.shape)
    board = ((i // 24 + j // 24) % 2).astype(bool)
    seen = d["fixed"] > 0
    ys, xs = np.where(seen)
    box = np.s_[max(ys.min() - 15, 0):ys.max() + 15, max(xs.min() - 15, 0):xs.max() + 15]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.4))
    panels = [(fixed, "ultrasound (fixed)"), (before, "MRI, before"), (after, "MRI, after"),
              (np.where(board & seen, fixed, before), "checkerboard, before"),
              (np.where(board & seen, fixed, after), "checkerboard, after")]
    for ax, (img, title) in zip(axes, panels):
        show(ax, img[box], d["aspect"], title)
    mri = {"0001": "T1", "0002": "FLAIR"}[str(d["mod"])]
    fig.suptitle(f"{SETS[str(d['dataset'])]}, patient {d['case']}, {mri}: "
                 f"mean landmark error {float(d['before']):.2f} → {float(d['after']):.2f} mm")
    fig.tight_layout()
    save(fig, f"examples/{part}/{d['dataset']}_{d['case']}.png",
         f"{PART[part]}, one slice. Checkerboard squares alternate ultrasound and MRI.")


def lung_figure(d, show, norm, part):
    # same intensity window for all three, so the difference images compare like with like
    fixed, before, after = (np.clip(d[k] / 1200, 0, 1) for k in ("fixed", "moving", "moved"))
    diverge = LinearSegmentedColormap.from_list("d", ["#257de0", "#f2f2f2", "#ec4647"])
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
    show(axes[0], fixed, d["aspect"], "inhale (fixed), lung outline")
    show(axes[1], before, d["aspect"], "exhale, before")
    show(axes[2], after, d["aspect"], "exhale, after")
    for ax, img, title in ((axes[3], before, "difference, before"), (axes[4], after, "difference, after")):
        show(ax, img - fixed, d["aspect"], title, cmap=diverge, vmin=-.6, vmax=.6)
    for ax, label in ((axes[0], "fixed_label"), (axes[1], "moving_label"), (axes[2], "moved_label")):
        ax.contour(d["fixed_label"].T, [.5], colors=ORANGE, linewidths=1)
        if label != "fixed_label":
            ax.contour(d[label].T, [.5], colors="#00e0c0", linewidths=1)
    fig.suptitle(f"Lung CT, patient {d['case']}: lung Dice {float(d['before']):.3f} → {float(d['after']):.3f}")
    fig.tight_layout()
    save(fig, f"examples/{part}/lungct_{d['case']}.png",
         f"{PART[part]}, one slice. Orange: inhale lung outline, teal: exhale / registered outline. "
         "Grey in the difference = match.")


def main():
    FIG.mkdir(exist_ok=True)
    selection = json.loads((OUT / "selection.json").read_text())
    test, rows = per_patient(read("test.csv")), read("tuning.csv")
    values = tuning_value(rows)
    print("check default resect-pre", round(lookup(values, "resect-pre"), 3))
    test_comparison(test, selection)
    per_step(test, selection)
    one_at_a_time(values)
    examples()


if __name__ == "__main__":
    main()
