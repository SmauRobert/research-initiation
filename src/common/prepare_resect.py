"""RESECT -> one 256^3 grid at 0.5 mm per patient: US (fixed, 0000), T1 (0001), FLAIR (0002).

The grid is axis-aligned in world space and centred on the ultrasound's bounding box. Files are named
ReMIND2Reg_<case>_<mod>.nii.gz (the naming of the Learn2Reg ReMIND2Reg task).
Usage: python prepare_resect.py [before|after]   (ultrasound before or after resection)
landmarks.json holds, per case, the MRI and ultrasound points as voxel coordinates of that grid.
"""
import json
import re
import sys

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

import paths

SIZE, SPACING = 256, 0.5


def read_tag(f):
    """MNI tag file of an MRI-beforeUS pair: each row is x y z (MRI) x y z (US) in world mm."""
    text = f.read_text().split("Points =")[1]
    rows = [[float(v) for v in re.findall(r"-?\d+\.?\d*", line.split('"')[0])] for line in text.splitlines()]
    return np.array([r for r in rows if len(r) == 6])


def resample(src, affine):
    """Trilinear resampling of `src` onto the target grid given by `affine` (slab by slab to save RAM)."""
    data = src.get_fdata(dtype=np.float32)
    to_src = np.linalg.inv(src.affine) @ affine
    out = np.zeros((SIZE, SIZE, SIZE), np.float32)
    j, k = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    for i in range(SIZE):
        ijk = np.stack([np.full_like(j, i), j, k]).reshape(3, -1)
        xyz = to_src[:3, :3] @ ijk + to_src[:3, 3:]
        out[i] = map_coordinates(data, xyz, order=1, cval=0).reshape(SIZE, SIZE)
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16)


def main(stage="before"):
    folder = {"before": paths.RESECT, "after": paths.RESECT_AFTER}[stage]
    folder.mkdir(parents=True, exist_ok=True)
    landmarks = {}
    for case_dir in sorted(paths.RESECT_RAW.glob("Case*"), key=lambda p: int(p.name[4:])):
        n, case = case_dir.name[4:], f"{int(case_dir.name[4:]):04d}"
        tag = case_dir / "Landmarks" / f"Case{n}-MRI-{stage}US.tag"
        if not tag.exists():          # before: case 11 has no landmarks, so 22 cases remain
            continue
        us = nib.load(case_dir / "US" / f"Case{n}-US-{stage}.nii.gz")
        corners = np.array([[i, j, k, 1] for i in (0, us.shape[0] - 1) for j in (0, us.shape[1] - 1)
                            for k in (0, us.shape[2] - 1)])
        world = (us.affine @ corners.T)[:3]
        affine = np.diag([SPACING, SPACING, SPACING, 1.0])
        affine[:3, 3] = (world.max(1) + world.min(1)) / 2 - SPACING * (SIZE - 1) / 2
        sources = {"0000": us}
        for mod, name in (("0001", "T1"), ("0002", "FLAIR")):
            f = case_dir / "MRI" / f"Case{n}-{name}.nii.gz"
            if f.exists():
                sources[mod] = nib.load(f)
        for mod, src in sources.items():
            out = folder / f"ReMIND2Reg_{case}_{mod}.nii.gz"
            if not out.exists():
                nib.save(nib.Nifti1Image(resample(src, affine), affine), out)
        pts = read_tag(tag)
        to_vox = np.linalg.inv(affine)
        mri, usp = (pts[:, c] @ to_vox[:3, :3].T + to_vox[:3, 3] for c in (slice(0, 3), slice(3, 6)))
        outside = int(((usp < 0) | (usp > SIZE - 1)).any(1).sum())
        landmarks[case] = {"mri": mri.round(3).tolist(), "us": usp.round(3).tolist(), "spacing": SPACING,
                           "mods": sorted(m for m in sources if m != "0000")}
        print(case, "mods", sorted(sources), "landmarks", len(pts), "outside grid", outside,
              "initial TRE mm", round(float(np.linalg.norm(mri - usp, axis=1).mean() * SPACING), 2), flush=True)
    (folder / "landmarks.json").write_text(json.dumps(landmarks))


if __name__ == "__main__":
    main(*sys.argv[1:])
