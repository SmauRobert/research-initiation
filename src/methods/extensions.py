"""Run 3: changes to MCPO. The authors' code stays unmodified; parts are swapped in from here.

anatomix    its features in place of MIND-SSC, everywhere MCPO computes MIND
hybrid      MCPO's rigid pyramid, then our tuned ConvexAdam on the aligned pair
mcpo_mi     the refinement with a mutual-information loss that does depend on the displacement
"""
import contextlib
import hashlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

import own_convexadam as ca
import paths
import successors
from successors import MCPO, mcpo

sys.path.insert(0, str(paths.UPSTREAM / "anatomix"))


# ---- anatomix ---------------------------------------------------------------

OVERLAP = 0.5
_model, _cache = None, {}


def _anatomix(img):
    """Features of one volume (1, 1, X, Y, Z), following the authors' ConvexAdam script:
    min-max to [0, 1], 128^3 sliding windows, Gaussian weighting. Window overlap 0.5 instead of their 0.8,
    which needs about 8 times as many windows."""
    global _model
    from anatomix.model.network import Unet
    from monai.inferers import sliding_window_inference
    if _model is None:
        _model = Unet(3, 1, 16, 4, ngf=16, norm="batch", interp="nearest", pooling="Max")
        _model.load_state_dict(torch.load(paths.UPSTREAM / "anatomix" / "model-weights" / "anatomix.pth",
                                          map_location="cpu"), strict=True)
        _model.cuda().eval()
    key = hashlib.sha1(img[..., ::2, ::2, ::2].cpu().numpy().tobytes()).hexdigest()
    if key in _cache:
        _cache[key] = _cache.pop(key)                # most recently used last
    else:                                            # the fixed image is the same at every level
        if len(_cache) >= 6:                         # 0.5 GB of RAM each
            del _cache[next(iter(_cache))]
        x = img.float().cuda()
        x = (x - x.min()) / (x.max() - x.min())
        with torch.no_grad():
            _cache[key] = sliding_window_inference(x, (128,) * 3, 2, _model, overlap=OVERLAP, mode="gaussian",
                                                   sigma_scale=0.25).half().cpu()
    return _cache[key].cuda()


def clear_cache():
    _cache.clear()


@contextlib.contextmanager
def anatomix_features(normalise, with_mind=False):
    """While active, MCPO gets anatomix features wherever it asks for MIND-SSC. Background filling stays.
    normalise: scale every voxel's feature vector to unit length.
    with_mind: keep MIND-SSC and put 0.1 * anatomix next to it, the scale of the authors' ConvexAdam script."""
    original = mcpo.MINDSSC

    def features(img, radius=2, dilation=2):
        out = _anatomix(img).float()
        out = F.normalize(out, dim=1) if normalise else out
        if with_mind:
            return torch.cat([original(img, radius, dilation).float(), 0.1 * out], 1)
        return out
    mcpo.MINDSSC = features
    try:
        yield
    finally:
        mcpo.MINDSSC = original


# ---- hybrid -----------------------------------------------------------------

def hybrid(a, b, start, cfg):
    """a, b: images as CPU tensors. start: MCPO's pyramid output. b is warped by it, our ConvexAdam registers the
    warped image to a, and the two fields are composed."""
    u1 = successors.as_field(start)
    fixed, moving = a.cuda().float(), b.cuda().float()
    grid = ca._identity(fixed.shape, fixed.device)
    warped = ca.sample(moving[None], grid + u1, "bilinear", "zeros")[0]
    u2 = ca.register(fixed, warped, cfg)
    return u2 + ca.sample(u1, grid + u2)


# ---- mutual information -----------------------------------------------------

def mutual_information(x, y, bins=32):
    """x, y: 1-D intensities in [0, 1]. Joint histogram with Gaussian Parzen windows, so it has a gradient."""
    centres = torch.linspace(0, 1, bins, device=x.device)
    wx, wy = (torch.exp(-0.5 * ((v[:, None] - centres) * (bins - 1)) ** 2) for v in (x, y))
    wx, wy = wx / wx.sum(1, keepdim=True), wy / wy.sum(1, keepdim=True)
    joint = wx.t() @ wy / x.numel()
    independent = joint.sum(1, keepdim=True) * joint.sum(0, keepdim=True)
    return (joint * torch.log((joint + 1e-10) / (independent + 1e-10))).sum()


def mcpo_mi(a, b, start, weight):
    """MCPO's refinement (global_block_adam_nofu) with `weight` * mutual information of the warped moving image.

    The released loss cannot act for two reasons besides its formula: the image it warps with 'nearest' has no
    gradient, and the grid it builds for that warp leaves the image essentially unmoved. Here the moving image is
    sampled trilinearly at the same places as the features. weight=0 gives `mcpo_deform(mi=False)`.
    """
    torch.manual_seed(0)
    successors.random.seed(0)
    r, d, sp = MCPO["mind_r"], MCPO["mind_d"], MCPO["grid_sp_adam"]
    a, b = a.float(), b.float()
    H, W, D = a.shape
    h, w, z = H // sp, W // sp, D // sp
    with torch.no_grad():
        feat_a, feat_b = mcpo.extract_features(a, b, r, d, True, mcpo.get_mask(a), mcpo.get_mask(b))
        patch_a = torch.cat([F.avg_pool3d(feat_a, sp, stride=sp)] * 2, 1)
        patch_b = torch.cat([F.avg_pool3d(feat_b, sp, stride=sp)] * 2, 1)
        del feat_a, feat_b
        low_a, low_b = (F.interpolate(v[None, None].cuda(), size=(h, w, z), mode="trilinear", align_corners=False)
                        for v in (a, b))
        low_a, low_b = low_a / low_a.max(), low_b / low_b.max()
    field = torch.tensor(start, dtype=torch.float32, device="cuda")[None].permute(0, 4, 1, 2, 3)
    low = F.interpolate(field, size=(h, w, z), mode="trilinear", align_corners=False)
    net = torch.nn.Sequential(torch.nn.Conv3d(3, 1, (h, w, z), bias=False))
    net[0].weight.data[:] = low.float().cpu().data / sp
    net.cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=1)
    grid0 = F.affine_grid(torch.eye(3, 4).unsqueeze(0).cuda(), (1, 1, h, w, z), align_corners=False)
    scale = torch.tensor([(h - 1) / 2, (w - 1) / 2, (z - 1) / 2]).cuda().unsqueeze(0)
    for _ in range(MCPO["selected_niter"]):
        optimizer.zero_grad()
        sample = net[0].weight
        for _ in range(3):
            sample = F.avg_pool3d(sample, 3, stride=1, padding=1)
        sample = sample.permute(0, 2, 3, 4, 1)
        smooth = sum((torch.diff(sample, dim=k) ** 2).mean() for k in (1, 2, 3))
        grid = grid0.view(-1, 3).float() + (sample.reshape(-1, 3) / scale).flip(1).float()
        moved = F.grid_sample(patch_b.float(), grid.view(1, h, w, z, 3), align_corners=False, mode="bilinear")
        loss = ((moved - patch_a).pow(2).mean(1) * 15).mean() + MCPO["lambda_weight"] * smooth
        if weight:
            blocks = mcpo.block_filtering_and_sampling(low_a[0, 0], 3)
            at = mcpo.sample_block_coord(blocks, [h, w, z], 3, 200).cuda()
            flat = at[:, 0] * w * z + at[:, 1] * z + at[:, 2]
            y = F.grid_sample(low_b, grid[flat].view(1, -1, 1, 1, 3), align_corners=False, mode="bilinear")
            loss = loss - weight * mutual_information(low_a[0, 0].reshape(-1)[flat], y.reshape(-1))
        loss.backward()
        optimizer.step()
    out = F.interpolate(sample.detach().permute(0, 4, 1, 2, 3) * sp, size=(H, W, D), mode="trilinear",
                        align_corners=False)
    for _ in range(3 if MCPO["selected_smooth"] in (3, 5) else 0):
        k = MCPO["selected_smooth"]
        out = F.avg_pool3d(out, k, padding=k // 2, stride=1)
    return successors.as_field(out[0].half().cpu().numpy().transpose(1, 2, 3, 0).astype(float))
