"""Scores of one displacement field, computed the same way for every implementation."""
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

import own_convexadam as ca


def jacobian_stats(u, mask):
    """Folding (% of voxels with det <= 0) and SDlogJ (std of log(det + 3), the Learn2Reg convention), in mask."""
    g = u[:, ::2, ::2, ::2]
    cut = [s - 1 for s in g.shape[1:]]
    J = torch.stack([g.diff(dim=a + 1)[:, :cut[0], :cut[1], :cut[2]] / 2 for a in range(3)])
    J[0, 0] += 1
    J[1, 1] += 1
    J[2, 2] += 1
    det = (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
           + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
    det = det[mask[::2, ::2, ::2][:cut[0], :cut[1], :cut[2]]]
    return float((det <= 0).float().mean() * 100), float((det + 3).clamp(1e-9, 1e9).log().std())


def hd95(a, b, spacing):
    sa, sb = (m & ~binary_erosion(m) for m in (a, b))
    d = np.concatenate([distance_transform_edt(~sb, spacing)[sa], distance_transform_edt(~sa, spacing)[sb]])
    return float(np.percentile(d, 95))


class Scorer:
    """Built once per image pair. Call with a field (3, X, Y, Z) on the GPU."""

    def __init__(self, case, fixed, moving_label=None, fixed_label=None):
        self.case = case
        self.landmarks = "us" in case
        if self.landmarks:
            self.fix = torch.tensor(case["us"], dtype=torch.float32, device="cuda")
            self.mov = torch.tensor(case["mri"], dtype=torch.float32, device="cuda")
            self.mask = fixed > 0
        else:
            self.fixed_label, self.moving_label = fixed_label, moving_label
            self.mask = fixed_label

    def __call__(self, u, surface=False, plausibility=True):
        out = {}
        if self.landmarks:
            points = self.fix.T[:, :, None, None]
            moved = self.fix + ca.sample(u, points)[:, :, 0, 0].T
            error = (moved - self.mov).norm(dim=1) * self.case["spacing"]
            out.update(score=float(error.mean()), worst_mm=float(error.max()))
        else:
            grid = ca._identity(u.shape[1:], u.device)
            warped = ca.sample(self.moving_label.float()[None], grid + u, "nearest", "zeros")[0] > 0.5
            overlap = 2 * (warped & self.fixed_label).sum() / (warped.sum() + self.fixed_label.sum())
            out.update(score=float(overlap))
            if surface:
                out["hd95_mm"] = hd95(self.fixed_label.cpu().numpy(), warped.cpu().numpy(), self.case["spacing"])
        if plausibility:
            out["folded_pct"], out["sdlogj"] = jacobian_stats(u, self.mask)
        return out
