"""Our ConvexAdam, written from the method description (Siebert et al. 2021; MIND-SSC: Heinrich et al. 2013).

A volume is a (X, Y, Z) tensor. A displacement field u is (3, X, Y, Z) in voxels, channel i along array axis i,
and means: fixed(x) corresponds to moving(x + u(x)). `register` reports the field after every step.

The paper does not give most numbers. The choices below are ours:
  cost          mean squared feature difference, one 3^3 box filter, moving features padded by replication
  coupling      6 weights in geometric steps, relative to the typical spread of the cost (so feature-independent)
  smoothing     3^3 mean filter in the convex step; a [1 4 6 4 1] filter applied twice to the Adam parameters
  Adam grid     half resolution; data term = squared feature difference summed over channels
"""
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

DEFAULTS = dict(mind_r=1, mind_d=2, grid_sp=6, disp_hw=4, lambda_weight=1.25, niter=80, smooth=0, adam_lr=0.5,
                use_mask=0, rigid=0)
ADAM_GRID = 2
COUPLING = np.geomspace(0.01, 3.0, 6)
IC_ITERATIONS = 10


# ---------- resampling ----------
def _identity(shape, device):
    axes = [torch.arange(s, device=device, dtype=torch.float32) for s in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


def sample(volume, points, mode="bilinear", padding="border"):
    """Values of volume (C, X, Y, Z) at voxel coordinates points (3, x, y, z)."""
    size = torch.tensor(volume.shape[1:], device=points.device, dtype=torch.float32)
    grid = (2 * points / (size - 1).view(3, 1, 1, 1) - 1).flip(0).permute(1, 2, 3, 0)[None]
    return F.grid_sample(volume[None], grid, mode=mode, padding_mode=padding, align_corners=True)[0]


def resize_field(u, cell, shape, new_cell):
    """A field stored on cells of `cell` voxels, in voxel units, read on a grid of `new_cell` voxels per cell."""
    points = (_identity(shape, u.device) + 0.5) * (new_cell / cell) - 0.5
    return sample(u, points)


# ---------- 1. MIND-SSC ----------
def _box(x, radius):
    """Mean over a (2r+1)^3 neighbourhood of a (C, X, Y, Z) tensor."""
    x = F.pad(x[None], (radius,) * 6, mode="replicate")
    return F.avg_pool3d(x, 2 * radius + 1, stride=1)[0]


def mind_ssc(image, radius, distance):
    """12 channels: how similar the patches around pairs of the six neighbours of each voxel are."""
    offsets = [tuple(sign * distance * (i == axis) for i in range(3)) for axis in range(3) for sign in (1, -1)]
    pairs = [(a, b) for a, b in itertools.combinations(offsets, 2) if any(x + y for x, y in zip(a, b))]
    padded = F.pad(image[None, None], (distance,) * 6, mode="replicate")[0, 0]
    X, Y, Z = image.shape

    def shifted(o):
        i, j, k = (distance + v for v in o)
        return padded[i:i + X, j:j + Y, k:k + Z]

    out = torch.empty((len(pairs), X, Y, Z), device=image.device)
    for n, (a, b) in enumerate(pairs):
        out[n] = _box(((shifted(a) - shifted(b)) ** 2)[None], radius)[0]
    out -= out.amin(0, keepdim=True)
    variance = out.mean(0, keepdim=True)
    typical = variance.mean()
    variance.clamp_(typical * 1e-3 + 1e-12, typical * 1e3 + 1e-12)
    return torch.exp(out.div_(-variance)).half()


def fill_background(image, mask):
    """Outside the foreground, repeat the nearest foreground value, so the mask border is not seen as anatomy."""
    m = mask[::2, ::2, ::2].cpu().numpy()
    nearest = distance_transform_edt(~m, return_distances=False, return_indices=True)
    filled = image[::2, ::2, ::2].cpu().numpy()[tuple(nearest)]
    filled = F.interpolate(torch.from_numpy(filled)[None, None].to(image.device), size=image.shape,
                           mode="trilinear", align_corners=False)[0, 0]
    return torch.where(mask, image, filled)


# ---------- 2. discrete matching ----------
def cost_volume(fixed, moving, hw):
    """cost[n, x, y, z] = mismatch of the coarse features when the moving ones are shifted by displacement n."""
    _, X, Y, Z = fixed.shape
    padded = F.pad(moving[None].float(), (hw,) * 6, mode="replicate")[0].half()
    steps = range(2 * hw + 1)
    shifts = torch.tensor(list(itertools.product(steps, steps, steps)), device=fixed.device) - hw
    cost = torch.empty((len(shifts), X, Y, Z), dtype=torch.float16, device=fixed.device)
    for n, (i, j, k) in enumerate(itertools.product(steps, steps, steps)):
        difference = (fixed - padded[:, i:i + X, j:j + Y, k:k + Z]).float().pow(2).mean(0)
        cost[n] = _box(difference[None], 1)[0]
    return cost, shifts.float()


# ---------- 3. coupled convex optimisation ----------
def _best(cost, shifts, smooth=None, weight=0.0, chunk=64):
    """Per voxel: the shift minimising cost + weight * |shift - smooth|^2."""
    best_value = torch.full(cost.shape[1:], float("inf"), device=cost.device)
    best_index = torch.zeros(cost.shape[1:], dtype=torch.long, device=cost.device)
    for start in range(0, len(shifts), chunk):
        energy = cost[start:start + chunk].float()
        if smooth is not None:
            d = shifts[start:start + chunk]
            energy = energy + weight * (d.view(-1, 3, 1, 1, 1) - smooth[None]).pow(2).sum(1)
        value, index = energy.min(0)
        better = value < best_value
        best_value = torch.where(better, value, best_value)
        best_index = torch.where(better, index + start, best_index)
    return shifts[best_index].movedim(-1, 0)


def _spread(cost, chunk=64):
    """Median over voxels of (mean - minimum) cost, chunked so the volume is never copied to float32 whole."""
    total = torch.zeros(cost.shape[1:], device=cost.device)
    lowest = torch.full(cost.shape[1:], float("inf"), device=cost.device)
    for start in range(0, len(cost), chunk):
        part = cost[start:start + chunk].float()
        total += part.sum(0)
        lowest = torch.minimum(lowest, part.amin(0))
    return (total / len(cost) - lowest).median()


def coupled_convex(cost, shifts, report=None):
    """Alternate between a cheap-and-close discrete choice and smoothing it. Returns (raw match, smooth field)."""
    raw = _best(cost, shifts)
    smooth = _box(raw, 1)
    scale = _spread(cost)
    for k, factor in enumerate(COUPLING):
        smooth = _box(_best(cost, shifts, smooth, factor * scale), 1)
        if report:
            report(k + 1, smooth)
    return raw, smooth


# ---------- 4. inverse consistency ----------
def make_inverse_consistent(forward, backward):
    """Move both fields towards forward(x) = -backward(x + forward(x))."""
    grid = _identity(forward.shape[1:], forward.device)
    for _ in range(IC_ITERATIONS):
        forward, backward = (0.5 * (forward - sample(backward, grid + forward)),
                             0.5 * (backward - sample(forward, grid + backward)))
    return forward


# ---------- 5. Adam instance optimisation ----------
def _bspline_smooth(u):
    kernel = torch.tensor([1.0, 4, 6, 4, 1], device=u.device) / 16
    x = u[:, None]
    for _ in range(2):
        for axis in range(3):
            shape = [1, 1, 1, 1, 1]
            shape[axis + 2] = 5
            pad = [0] * 6
            pad[(2 - axis) * 2] = pad[(2 - axis) * 2 + 1] = 2
            x = F.conv3d(F.pad(x, pad, mode="replicate"), kernel.view(shape))
    return x[:, 0]


def adam_refine(fixed, moving, start, lambda_weight, niter, lr, report=None):
    """fixed/moving: features on the half grid; start: field there, in half-grid voxels."""
    fixed, moving = fixed.float(), moving.float()
    parameters = start.clone().requires_grad_(True)
    optimiser = torch.optim.Adam([parameters], lr=lr)
    grid = _identity(fixed.shape[1:], fixed.device)
    for step in range(niter):
        u = _bspline_smooth(parameters)
        data = (sample(moving, grid + u) - fixed).pow(2).sum(0).mean()
        roughness = sum(u.diff(dim=axis).pow(2).mean() for axis in (1, 2, 3))
        loss = data + lambda_weight * roughness
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if report and (step + 1) % 20 == 0:
            report(step + 1, u.detach())
    with torch.no_grad():
        return _bspline_smooth(parameters.detach())


# ---------- extras ----------
def rigid_fit(u, foreground, rounds=10):
    """Rigid transform through the field at foreground points, refitted on the best-fitting half each round."""
    p = torch.nonzero(foreground[::4, ::4, ::4]).float() * 4
    index = p.long()
    q = p + u[:, index[:, 0], index[:, 1], index[:, 2]].T
    keep = torch.ones(len(p), dtype=torch.bool, device=p.device)
    for _ in range(rounds):
        pc, qc = p[keep].mean(0), q[keep].mean(0)
        U, _, Vt = torch.linalg.svd(((p[keep] - pc).double().T @ (q[keep] - qc).double()))
        flip = torch.ones(3, dtype=torch.float64, device=p.device)
        flip[2] = torch.sign(torch.det(U @ Vt))
        R = (U @ torch.diag(flip) @ Vt).float()
        residual = ((p - pc) @ R + qc - q).norm(dim=1)
        keep = residual <= residual.median()
    grid = _identity(u.shape[1:], u.device).movedim(0, -1)
    return ((grid - pc) @ R + qc - grid).movedim(-1, 0)


# ---------- the whole method ----------
def register(fixed, moving, cfg, masks=None, report=None):
    """Returns the field at full resolution. report(name, field) is called after every step."""
    cfg = {**DEFAULTS, **cfg}
    fixed, moving = fixed.float(), moving.float()
    shape = fixed.shape
    masks = masks or (fixed > 0, moving > 0)
    g, hw = int(cfg["grid_sp"]), int(cfg["disp_hw"])
    coarse_shape = tuple(s // g for s in shape)

    def emit(name, field, cell):
        if report:
            with torch.no_grad():
                report(name, field if cell == 1 else resize_field(field, cell, shape, 1))

    with torch.no_grad():
        images = (fixed, moving)
        if cfg["use_mask"]:
            images = tuple(fill_background(i, m) for i, m in zip(images, masks))
        fine = [mind_ssc(i, int(cfg["mind_r"]), int(cfg["mind_d"])) for i in images]
        half = [F.avg_pool3d(f[None].float(), ADAM_GRID)[0].half() for f in fine]
        coarse = [F.avg_pool3d(f[None].float(), g)[0].half() for f in fine]
        del fine, images

        cost, shifts = cost_volume(coarse[0], coarse[1], hw)
        raw, forward = coupled_convex(cost, shifts, lambda k, u: emit(f"convex_{k}", u * g, g))
        emit("1_match", raw * g, g)
        emit("2_convex", forward * g, g)
        del cost
        cost, shifts = cost_volume(coarse[1], coarse[0], hw)
        _, backward = coupled_convex(cost, shifts)
        del cost
        consistent = make_inverse_consistent(forward, backward) * g
        emit("3_inverse", consistent, g)
        field = resize_field(consistent, g, half[0].shape[1:], ADAM_GRID)
    cell = ADAM_GRID
    if cfg["niter"] > 0 and cfg["lambda_weight"] > 0:
        field = ADAM_GRID * adam_refine(half[0], half[1], field / ADAM_GRID, cfg["lambda_weight"], int(cfg["niter"]),
                                        cfg["adam_lr"],
                                        lambda s, u: emit(f"adam_{s:03d}", u * ADAM_GRID, ADAM_GRID))
        emit("4_adam", field, cell)
    with torch.no_grad():
        field = resize_field(field, cell, shape, 1)
        if cfg["rigid"]:
            field = rigid_fit(field, masks[0])
            emit("5_rigid", field, 1)
        if cfg["smooth"]:
            for _ in range(3):
                field = _box(field, int(cfg["smooth"]) // 2)
            emit("6_smooth", field, 1)
    return field
