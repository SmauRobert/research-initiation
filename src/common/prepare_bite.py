"""BITE groups 2 and 4 -> the same 256^3, 0.5 mm grid per patient as RESECT (US fixed, T1 moving).

group2: MR and ultrasound before resection (landmarks of all experts pooled, `_all.tag`).
group4: MR before surgery and ultrasound after resection.
Each tag row is x y z (MRI) x y z (US) in world mm. Ultrasound intensities are 0..1 in the MINC files and are
scaled to 0..255 before rounding.
Usage: python prepare_bite.py
"""
import json

import nibabel as nib
import numpy as np

import paths
from prepare_resect import SIZE, SPACING, read_tag, resample


def files(stage, folder):
    case = folder.name
    if stage == "pre":
        return folder / f"{case}_mr_tal.mnc", next(folder.glob("*_us_tal.mnc")), folder / f"{case}_all.tag"
    return folder / "3D" / "MR.mnc", folder / "3D" / "US3DT.mnc", folder / "3D" / "Tags.tag"


def main():
    for stage, raw, out in (("pre", paths.BITE_RAW_PRE, paths.BITE_PRE), ("post", paths.BITE_RAW_POST, paths.BITE_POST)):
        out.mkdir(parents=True, exist_ok=True)
        landmarks = {}
        for folder in sorted(p for p in raw.iterdir() if p.is_dir()):
            mr_file, us_file, tag = files(stage, folder)
            mr, us = nib.load(mr_file), nib.load(us_file)
            corners = np.array([[i, j, k, 1] for i in (0, us.shape[0] - 1) for j in (0, us.shape[1] - 1)
                                for k in (0, us.shape[2] - 1)])
            world = (us.affine @ corners.T)[:3]
            affine = np.diag([SPACING, SPACING, SPACING, 1.0])
            affine[:3, 3] = (world.max(1) + world.min(1)) / 2 - SPACING * (SIZE - 1) / 2
            scaled_us = nib.Nifti1Image((us.get_fdata(dtype=np.float32) * 255).astype(np.float32), us.affine)
            case = f"{int(folder.name):04d}"
            for mod, src in (("0000", scaled_us), ("0001", mr)):
                target = out / f"ReMIND2Reg_{case}_{mod}.nii.gz"
                if not target.exists():
                    nib.save(nib.Nifti1Image(resample(src, affine), affine), target)
            points = read_tag(tag)
            to_vox = np.linalg.inv(affine)
            mri, usp = (points[:, c] @ to_vox[:3, :3].T + to_vox[:3, 3] for c in (slice(0, 3), slice(3, 6)))
            outside = int(((usp < 0) | (usp > SIZE - 1)).any(1).sum())
            landmarks[case] = {"mri": mri.round(3).tolist(), "us": usp.round(3).tolist(), "spacing": SPACING,
                               "mods": ["0001"]}
            print(stage, case, "landmarks", len(points), "outside grid", outside, "initial TRE mm",
                  round(float(np.linalg.norm(mri - usp, axis=1).mean() * SPACING), 2), flush=True)
        (out / "landmarks.json").write_text(json.dumps(landmarks))


if __name__ == "__main__":
    main()
