"""MCBO and MCPO, the authors' code unmodified (implementations/_upstream), called from here.

One replacement: `correlate`, the cost volume. The authors build it from an unfolded copy of the moving features,
which does not fit MCPO's finest level in 16 GB. Here the same volume is filled one displacement at a time.
Every field is returned as (3, X, Y, Z) on the GPU, in voxels: fixed(x) corresponds to moving(x + u(x)).
"""
import contextlib
import importlib.util
import io
import random

import numpy as np
import torch
import torch.nn.functional as F

import paths

# MCPO: the defaults of its script. MCBO: the defaults of MCBO_t1.py.
MCPO = dict(mind_r=3, mind_d=3, lambda_weight=1.25, grid_sp=6, disp_hw=6, selected_niter=20, selected_smooth=5,
            grid_sp_adam=2, ic=True, use_mask=True)
MCBO = dict(mind_r=1, mind_d=2, lambda_weight=1.25, disp_hw=4, selected_niter=15, selected_smooth=5,
            grid_sp_adam=2, ic=True)
MCBO_LEVELS = (4, 6, 2, 1)                       # grid spacing; 1 is the level split into 8 sub-volumes
PAPER_WEIGHTS = {1: 0.10, 2: 0.27, 4: 0.27, 6: 0.36}
CODE_WEIGHTS = {1: 0.10, 2: 0.36, 4: 0.27, 6: 0.27}      # what MCBO_t1.py applies when there is one contrast


def correlate_lowmem(fix, mov, hw, grid_sp, shape, ch=12):
    """Same values and index order as the authors' `correlate`."""
    X, Y, Z = (int(s) // grid_sp for s in shape)
    K = 2 * hw + 1
    with torch.no_grad():
        padded = F.pad(mov, (hw,) * 6)[0]
        ssd = torch.empty((K ** 3, X, Y, Z), dtype=fix.dtype, device=fix.device)
        for k in range(K):
            for j in range(K):
                for i in range(K):
                    d = (fix[0] - padded[:, i:i + X, j:j + Y, k:k + Z]).pow(2).sum(0)[None, None]
                    for _ in range(2):
                        d = F.avg_pool3d(d, 3, stride=1, padding=1)
                    ssd[k * K * K + j * K + i] = d[0, 0]
        return ssd, torch.argmin(ssd, 0)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.correlate = correlate_lowmem
    return module


mcpo = _load("mcpo", paths.UPSTREAM / "MCPO" / "MCPO_p4_6543.py")
mcbo = _load("mcbo", paths.UPSTREAM / "MCBO" / "MCBO_t1.py")


def _field(x, shape):
    """The authors return either (1, 3, X, Y, Z) tensors or (X, Y, Z, 3) arrays."""
    x = torch.as_tensor(x if torch.is_tensor(x) else np.asarray(x, np.float32)).float().cuda()
    return x[0] if x.ndim == 5 else x.movedim(-1, 0)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def as_field(start):
    return _field(start, None)


def mcpo_rigid(fix, mov):
    """fix, mov: file names. Returns (field, the array the refinement starts from)."""
    _, start = _quiet(mcpo.convex_adam_nofu, fix, mov, result_path=".", **MCPO)
    return _field(start, None), start


def mcpo_pyramid(a, b, grids=(6, 5, 4, 3), rigid=True, ic=True, use_mask=True, mind_r=3, mind_d=3):
    """MCPO's pyramid with its parts switchable: the authors' four copies of one level written as a loop, every
    step their own function. With the defaults it gives the field of `mcpo_rigid` (checked in 02_ablation.py).

    a, b: the images as CPU tensors. grids: grid spacing per level. rigid: replace each level's field by its
    least-trimmed rigid fit before the next level; without it the deformable field is carried on.
    Returns the array the refinement starts from, (X, Y, Z, 3) in voxels.
    """
    a, b = a.float(), b.float()
    H, W, D = a.shape
    hw = MCPO["disp_hw"]
    warp = mcpo.registerSTModel([H, W, D], "nearest").cuda()
    identity = F.affine_grid(torch.eye(3, 4).cuda().unsqueeze(0), (1, 1, H, W, D), align_corners=False)
    mesh = F.affine_grid(hw * torch.eye(3, 4).cuda().half().unsqueeze(0), (1, 1) + (2 * hw + 1,) * 3,
                         align_corners=True).permute(0, 4, 1, 2, 3).reshape(3, -1, 1)
    size = torch.tensor([H - 1, W - 1, D - 1]).float().cuda().view(1, 1, 1, 1, 3)
    mask_a = mcpo.get_mask(a) if use_mask else None
    moving, field = b, None
    for level, g in enumerate(grids):
        mask_b = mcpo.get_mask(moving) if use_mask else None
        with torch.no_grad():
            feat_a, feat_b = mcpo.extract_features(a, moving, mind_r, mind_d, use_mask, mask_a, mask_b)
            small_a, small_b = F.avg_pool3d(feat_a, g, stride=g), F.avg_pool3d(feat_b, g, stride=g)
        del feat_a, feat_b
        channels = small_a.shape[1]
        soft = mcpo.coupled_convex_mean(*mcpo.correlate(small_a, small_b, hw, g, (H, W, D), channels), mesh, g,
                                        (H, W, D))
        if ic:
            scale = torch.tensor([H // g - 1, W // g - 1, D // g - 1]).view(1, 3, 1, 1, 1).cuda().half() / 2
            back = mcpo.coupled_convex_mean(*mcpo.correlate(small_b, small_a, hw, g, (H, W, D), channels), mesh, g,
                                            (H, W, D))
            soft, _ = mcpo.inverse_consistency((soft / scale).flip(1), (back / scale).flip(1), iter=15)
            soft = soft.flip(1) * scale
        step = F.interpolate(soft * g, size=(H, W, D), mode="trilinear", align_corners=False)
        step = step if field is None else field + step
        if rigid:
            moved = step.float().permute(0, 2, 3, 4, 1) / size.view(1, 1, 1, 1, 3) * 2
            points = F.affine_grid(torch.eye(3, 4).unsqueeze(0).cuda(), (1, 1, H // g, W // g, D // g),
                                   align_corners=False)
            inside = F.avg_pool3d((a > 0).cuda().float()[None, None], g, stride=g) > 0.5
            points = points.reshape(-1, 3)[torch.nonzero(inside.reshape(-1)), :].reshape(1, -1, 1, 1, 3)
            pairs = []
            for grid in (identity, identity + moved.flip(4)):
                p = F.grid_sample(grid.permute(0, 4, 1, 2, 3), points).squeeze().t()
                pairs.append(torch.cat((p, torch.ones(p.shape[0], 1).cuda()), 1))
            R = mcpo.least_trimmed_rigid(*pairs, 15)
            step = F.affine_grid(R[:3].unsqueeze(0), (1, 1, H, W, D), align_corners=False) - identity
            step = (step.flip(-1) * size / 2).permute(0, 4, 1, 2, 3)
        field = step
        if level + 1 < len(grids):
            moving = warp(b.cuda()[None, None], field).squeeze()
    return field[0].half().cpu().numpy().transpose(1, 2, 3, 0).astype(float)


class _NoMI(torch.nn.Module):
    def forward(self, x, y):
        return x.sum() * 0


def mcpo_deform(a, b, start, mi=True, **changes):
    """a, b: the images as CPU tensors. mi=False replaces the mutual-information loss by zero.
    changes: settings of the refinement to override (selected_niter, use_mask, mind_r, mind_d)."""
    torch.manual_seed(0)                    # the patches the loss is computed on are drawn at random
    np.random.seed(0)
    random.seed(0)
    keep = {k: v for k, v in MCPO.items() if k not in ("grid_sp", "disp_hw", "ic")}
    keep.update(changes)
    original = mcpo.GmiLoss_soft
    mcpo.GmiLoss_soft = original if mi else _NoMI
    try:
        return _field(_quiet(mcpo.global_block_adam_nofu, a, b, start, **keep), None)
    finally:
        mcpo.GmiLoss_soft = original


def mcbo_levels(fix, mov, a, b):
    """The four fields MCBO fuses, by grid spacing."""
    out = {g: _field(_quiet(mcbo.convex_adam, fix, mov, grid_sp=g, result_path=".", **MCBO)[0], None)
           for g in MCBO_LEVELS[:3]}
    out[1] = _field(_quiet(mcbo.convex_adam_pyramid, a, b, grid_sp=1, **MCBO)[1], None)
    return out


def fuse(levels, weights):
    """Weighted sum of the level fields; weights are renormalised to the levels that are given."""
    total = sum(weights[g] for g in levels)
    return sum(weights[g] / total * u for g, u in levels.items())
