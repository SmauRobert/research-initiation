"""ConvexAdam from the authors' package (unmodified), plus the foreground-mask and rigid-fit switches."""
import sys

import nibabel as nib
import numpy as np
import torch

import paths


def load(f):
    return torch.from_numpy(nib.load(f).get_fdata(dtype=np.float32))


def convexadam(fix, mov, cfg, work=None, masks=None):
    """The authors' package. Extra switches on top of it: use_mask (mask files are written to `work`) and rigid."""
    sys.path.insert(0, str(paths.UPSTREAM / "convexAdam" / "src"))
    from convexAdam.convex_adam_MIND import convex_adam_pt

    cfg = dict(cfg)
    rigid, use_mask = cfg.pop("rigid", 0), cfg.pop("use_mask", 0)
    a, b = load(fix), load(mov)
    if use_mask:
        work.mkdir(parents=True, exist_ok=True)
        files = []
        for tag, image, given in (("fix", a, masks and masks[0]), ("mov", b, masks and masks[1])):
            mask = load(given) > 0 if given else image > 0
            nib.save(nib.Nifti1Image(mask.numpy().astype(np.uint8), np.eye(4)), work / f"mask-{tag}.nii.gz")
            files.append(work / f"mask-{tag}.nii.gz")
        cfg.update(use_mask=True, path_fixed_mask=files[0], path_moving_mask=files[1])
    disp = convex_adam_pt(a, b, **cfg)
    return rigid_fit(disp, a) if rigid else disp


def rigid_fit(disp, fixed):
    """Least-trimmed rigid transform through the field at every 4th foreground voxel, returned as a dense field."""
    from convexAdam.convex_adam_utils import least_trimmed_rigid

    u = torch.from_numpy(np.asarray(disp, np.float32)).cuda()
    idx = torch.nonzero(fixed[::4, ::4, ::4] > 0).cuda() * 4
    p = idx.float()
    q = p + u[idx[:, 0], idx[:, 1], idx[:, 2]]
    centre = p.mean(0)                                   # centred coordinates keep the SVD well conditioned
    ones = torch.ones(len(p), 1, device=p.device)
    T = least_trimmed_rigid(torch.cat((p - centre, ones), 1), torch.cat((q - centre, ones), 1), iter=15)
    grid = torch.stack(torch.meshgrid(*[torch.arange(s, device="cuda").float() for s in u.shape[:3]],
                                      indexing="ij"), -1) - centre
    return (grid @ T[:3, :3].T + T[:3, 3] - grid).cpu().numpy()
