"""Interactive viewer: run our ConvexAdam on one patient and look at the image after every step.

    streamlit run src/visualisation/app.py        # from the repository root
"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import streamlit as st
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC / name) for name in ("common", "convex-adam-implementation", "benchmark", "visualisation")]

import datasets  # noqa: E402
import own_convexadam as ca  # noqa: E402
import paths  # noqa: E402
from example_slices import image, warp  # noqa: E402
from scoring import Scorer  # noqa: E402

BENCH = paths.RESULTS
SETS = {"resect-pre": "RESECT before resection", "resect-post": "RESECT after resection", "lungct": "Lung CT"}
STEPS = {"none": "no registration", "1_match": "1 matching", "2_convex": "2 convex", "3_inverse": "3 inverse consistency",
         "4_adam": "4 Adam", "5_rigid": "5 rigid fit", "6_smooth": "6 smoothing"}
MODS = {"0001": "T1", "0002": "FLAIR", "exp": "exhale"}
PLANES = {0: "side view (sagittal)", 1: "front view (coronal)", 2: "top view (axial)"}
CHOICES = dict(mind_r=[1, 2, 3], mind_d=[1, 2, 3], grid_sp=[3, 4, 5, 6, 8], disp_hw=[2, 3, 4, 5, 6, 8],
               lambda_weight=[0.0, 0.5, 0.75, 1.25, 2.0, 2.5, 3.0, 5.0], niter=[20, 40, 80, 160], smooth=[0, 3, 5],
               adam_lr=[0.25, 0.5, 1.0], use_mask=[0, 1], rigid=[0, 1])
ORANGE, CYAN = (244, 114, 48), (0, 224, 192)


# ---------- computing ----------
@st.cache_resource
def gpu():
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(13 * 2**30 / total, 0.85))
    return threading.Lock()                                  # one registration at a time


@st.cache_data
def load_cases(dataset):
    return datasets.load(dataset)


def to_bytes(x, low, high):
    return ((x - low) / (high - low)).clamp(0, 1).mul(255).round().byte().cpu().numpy()


@st.cache_resource(max_entries=3, show_spinner="Registering…")
def register(dataset, case_id, mod, cfg_json):
    """Images and, for every step, the warped moving image, displacement size, scores and landmark positions."""
    case, cfg = load_cases(dataset)[case_id], json.loads(cfg_json)
    with gpu():
        fixed, moving = image(case["fixed"]), image(case["moving"][mod])
        lung = "us" not in case
        labels, masks, points = (), None, None
        if lung:
            labels = (image(case["moving_label"][mod]) > 0, image(case["fixed_label"]) > 0)
            masks = (labels[1], labels[0])
            windows = [(0, 1200), (0, 1200)]                 # CT intensities are Hounsfield + 1000
        else:
            points = [torch.tensor(case[k], dtype=torch.float32, device="cuda") for k in ("us", "mri")]
            windows = [(float(v.min()), float(torch.quantile(v[v > v.min()][::17], 0.99))) for v in (fixed, moving)]
        spacing = torch.tensor(case["spacing"] if lung else [case["spacing"]] * 3, device="cuda")
        scorer = Scorer(case, fixed, *labels)
        steps = {}

        def record(name, u):
            if name != "none" and not name[0].isdigit():     # skip the per-iteration curve points
                return
            data = dict(moved=to_bytes(warp(moving, u), *windows[1]), scores=scorer(u),
                        magnitude=(u * spacing[:, None, None, None]).norm(dim=0).half().cpu().numpy())
            if lung:
                data["label"] = (warp(labels[0], u, "nearest") > 0.5).cpu().numpy()
            else:                                            # where each MRI point lands: solve x + u(x) = mri
                x = points[1]
                for _ in range(20):
                    x = points[1] - ca.sample(u, x.T[:, :, None, None])[:, :, 0, 0].T
                data["landmarks"] = x.cpu().numpy()
            steps[name] = data

        record("none", torch.zeros((3, *fixed.shape), device="cuda"))
        ca.register(fixed, moving, cfg, masks=masks, report=record)
        result = dict(fixed=to_bytes(fixed, *windows[0]), steps=steps, spacing=spacing.cpu().numpy(), lung=lung)
        if lung:
            result["fixed_label"] = labels[1].cpu().numpy()
        else:
            result["us_points"] = np.asarray(case["us"])
            seen = np.nonzero(fixed.cpu().numpy() > 0)
            result["box"] = [(max(int(a.min()) - 20, 0), int(a.max()) + 20) for a in seen]
        del fixed, moving, labels, scorer
        torch.cuda.empty_cache()
    return result


# ---------- drawing ----------
def cut(volume, axis, index, box):
    """One slice, cropped to the box, shown with the second remaining axis pointing up."""
    other = [a for a in range(3) if a != axis]
    plane = np.take(volume, index, axis=axis)[slice(*box[other[0]]), slice(*box[other[1]])]
    return plane.T[::-1]


def square_pixels(rgb, spacing, axis):
    across, up = (s for a, s in enumerate(spacing) if a != axis)
    unit = min(across, up)
    rows = np.linspace(0, rgb.shape[0] - 1, round(rgb.shape[0] * up / unit)).round().astype(int)
    cols = np.linspace(0, rgb.shape[1] - 1, round(rgb.shape[1] * across / unit)).round().astype(int)
    return rgb[rows][:, cols]


def gray(plane):
    return np.repeat(plane[..., None], 3, axis=2).copy()


def outline(rgb, mask, colour):
    inner = mask.copy()
    for axis in (0, 1):
        for step in (1, -1):
            inner &= np.roll(mask, step, axis)
    rgb[mask & ~inner] = colour


def crosses(rgb, points, axis, index, box, colour):
    """Landmarks within 4 voxels of the slice."""
    other = [a for a in range(3) if a != axis]
    height = rgb.shape[0]
    for p in points:
        if abs(p[axis] - index) > 4:
            continue
        x, y = int(round(p[other[0]] - box[other[0]][0])), height - 1 - int(round(p[other[1]] - box[other[1]][0]))
        for d in range(-4, 5):
            for row, col in ((y + d, x + d), (y - d, x + d)):
                if 0 <= row < height and 0 <= col < rgb.shape[1]:
                    rgb[row, col] = colour


def heat(rgb, magnitude, where, top):
    t = np.clip(magnitude / top, 0, 1)[..., None]
    colour = (1 - t) * np.array([37, 125, 224]) + t * np.array([236, 70, 71])
    rgb[where] = (0.55 * rgb[where] + 0.45 * colour[where]).astype(np.uint8)


def difference(a, b):
    d = (a.astype(float) - b.astype(float)) / 255 / 0.6
    red, blue = np.array([236, 70, 71]), np.array([37, 125, 224])
    t = np.clip(np.abs(d), 0, 1)[..., None]
    return ((1 - t) * 242 + t * np.where(d[..., None] > 0, red, blue)).astype(np.uint8)


def views(r, step, axis, index, box, show_points, show_heat, top):
    """{title: image} of one plane: fixed, moving before and after, and two comparisons."""
    fixed = cut(r["fixed"], axis, index, box)
    out = {}
    panel = gray(fixed)
    if r["lung"]:
        outline(panel, cut(r["fixed_label"], axis, index, box), ORANGE)
    elif show_points:
        crosses(panel, r["us_points"], axis, index, box, ORANGE)
    out["fixed"] = panel
    for title, name in (("moving, before", "none"), ("moving, after this step", step)):
        data = r["steps"][name]
        moved = cut(data["moved"], axis, index, box)
        panel = gray(moved)
        if show_heat and name != "none":
            heat(panel, cut(data["magnitude"], axis, index, box).astype(np.float32), moved > 0, top)
        if r["lung"]:
            outline(panel, cut(r["fixed_label"], axis, index, box), ORANGE)
            outline(panel, cut(data["label"], axis, index, box), CYAN)
        elif show_points:
            crosses(panel, r["us_points"], axis, index, box, ORANGE)
            crosses(panel, data["landmarks"], axis, index, box, CYAN)
        out[title] = panel
    for title, name in (("before", "none"), ("after this step", step)):
        moved = cut(r["steps"][name]["moved"], axis, index, box)
        if r["lung"]:
            out[f"difference, {title}"] = difference(moved, fixed)
        else:
            i, j = np.indices(fixed.shape)
            board = (((i // 20 + j // 20) % 2) == 0) & (fixed > 0)
            out[f"checkerboard, {title}"] = gray(np.where(board, fixed, moved))
    return {k: square_pixels(v, r["spacing"], axis) for k, v in out.items()}


# ---------- page ----------
def viewer():
    split = json.loads((BENCH / "split.json").read_text())
    selection = json.loads((BENCH / "selection.json").read_text())
    with st.sidebar:
        dataset = st.selectbox("Dataset", list(SETS), format_func=SETS.get)
        part = st.radio("Patients", ["test", "tune"], format_func={"test": "test", "tune": "tuning"}.get,
                        horizontal=True)
        case_id = st.selectbox("Patient", split[dataset][part])
        case = load_cases(dataset)[case_id]
        mod = st.selectbox("Moving image", list(case["moving"]), format_func=MODS.get)
        presets = {"chosen on tuning" if i == 0 else name: cfg for i, (name, cfg) in enumerate(selection[dataset].items())}
        presets = {"default": {}, **presets}
        preset = st.selectbox("Setting", list(presets), index=1)
        cfg = {**ca.DEFAULTS, **presets[preset]}
        if st.toggle("Change parameters"):
            for key, values in CHOICES.items():
                if dataset == "lungct" and key == "use_mask":
                    continue                                 # the lung mask is also the label being scored
                value = type(values[0])(cfg[key])
                cfg[key] = st.select_slider(key, sorted({*values, value}), value=value, key=f"{dataset}{preset}{key}")

    r = register(dataset, case_id, mod, json.dumps(cfg, sort_keys=True))
    lung, names = r["lung"], list(r["steps"])
    if part == "tune":
        st.info("Tuning patient: the settings were chosen on these, so their results look optimistic.")
    step = st.select_slider("Step", names, value=names[-1], format_func=STEPS.get)

    before, now = r["steps"]["none"]["scores"], r["steps"][step]["scores"]
    a, b, c = st.columns(3)
    a.metric("No registration", f"{before['score']:.3f} Dice" if lung else f"{before['score']:.2f} mm")
    delta = now["score"] - before["score"]
    b.metric(STEPS[step], f"{now['score']:.3f} Dice" if lung else f"{now['score']:.2f} mm",
             f"{delta:+.3f}" if lung else f"{delta:+.2f} mm", delta_color="normal" if lung else "inverse")
    c.metric("Folded voxels", f"{now['folded_pct']:.2f} %")

    shape = r["fixed"].shape
    box = [(0, s) for s in shape] if lung else [(lo, min(hi, s)) for (lo, hi), s in zip(r["box"], shape)]
    mid = [s // 2 for s in shape] if lung else [int(v) for v in np.median(r["us_points"], axis=0).round()]
    if lung:                                                 # the middle side slice misses the lungs
        mid[0] = int(r["fixed_label"].sum(axis=(1, 2)).argmax())
    x, y, z = st.columns(3)
    show_points = False if lung else x.checkbox("Landmarks", True)
    show_heat = y.checkbox("Displacement size", False)
    flip = z.checkbox("Flip before/after in one image", False)
    top = max(float(np.percentile(r["steps"][step]["magnitude"][::4, ::4, ::4].astype(np.float32), 99)), 1.0)

    columns = st.columns(3)
    index = {}
    for axis, column in zip((2, 1, 0), columns):
        index[axis] = column.slider(f"Slice, {PLANES[axis]}", box[axis][0], box[axis][1] - 1,
                                    int(np.clip(mid[axis], box[axis][0], box[axis][1] - 1)),
                                    key=f"{dataset}{case_id}{axis}")
    panels = {axis: views(r, step, axis, index[axis], box, show_points, show_heat, top) for axis in (2, 1, 0)}
    if flip:
        after = st.toggle("Show the registered image", True)
        title = "moving, after this step" if after else "moving, before"
        for axis, column in zip((2, 1, 0), columns):
            column.image(panels[axis][title], caption=title, width="stretch")
    else:
        for title in panels[2]:
            st.markdown(f"**{title}**")
            for axis, column in zip((2, 1, 0), st.columns(3)):
                column.image(panels[axis][title], width="stretch")
    legend = ["Orange: " + ("lung outline of the fixed image" if lung else "landmarks in the ultrasound"),
              "cyan: " + ("lung outline of the moving image" if lung else "the matching MRI landmarks")]
    if show_heat:
        legend.append(f"displacement: blue 0 mm, red {top:.1f} mm or more")
    st.caption("; ".join(legend) + ".")

    st.subheader("Score after each step")
    unit = "lung Dice" if lung else "landmark error, mm"
    st.table([{"step": STEPS[n], unit: round(d["scores"]["score"], 3),
               "folded %": round(d["scores"]["folded_pct"], 2)} for n, d in r["steps"].items()])


def gallery():
    part = st.radio("Patients", ["test", "tuning"], horizontal=True, key="gallery-part")
    dataset = st.selectbox("Dataset", list(SETS), format_func=SETS.get, key="gallery-set")
    files = sorted((paths.OUTPUT / "visualisations" / "examples" / part).glob(f"{dataset}_*.png"))
    if not files:
        st.warning("No images yet: run example_slices.py, then plot_benchmark.py.")
    for f in files:
        st.image(str(f), width="stretch")


st.set_page_config(page_title="ConvexAdam viewer", layout="wide")
st.title("ConvexAdam, step by step")
mode = st.sidebar.radio("View", ["One patient", "All patients"])
viewer() if mode == "One patient" else gallery()
