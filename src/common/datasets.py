"""The pairs of every benchmark dataset in one form: {case: {"moving": {mod: file}, "fixed": file, ...}}.

Landmark sets carry "us"/"mri" (fixed/moving voxel points) and one "spacing"; label sets carry
"fixed_label", "moving_label" {mod: file} and the voxel "spacing" per axis.
"""
import json

import nibabel as nib

import paths

NAMES = ("resect-pre", "resect-post", "lungct")


def load(name):
    if name.startswith(("resect", "bite")):
        folder = {"resect-pre": paths.RESECT, "resect-post": paths.RESECT_AFTER,
                  "bite-pre": paths.BITE_PRE, "bite-post": paths.BITE_POST}[name]
        cases = json.loads((folder / "landmarks.json").read_text())
        for case, c in cases.items():
            c["fixed"] = str(folder / f"ReMIND2Reg_{case}_0000.nii.gz")
            c["moving"] = {m: str(folder / f"ReMIND2Reg_{case}_{m}.nii.gz") for m in c.pop("mods")}
        return cases
    if name == "lungct":              # fixed = inspiration, moving = expiration
        cases = {}
        for f in sorted((paths.LUNGCT / "scans").glob("*_insp.nii.gz")):
            case = f.name.split("_")[1]
            other = f.name.replace("_insp", "_exp")
            masks = paths.LUNGCT / "lungMasks"
            cases[case] = {"fixed": str(f), "moving": {"exp": str(f.with_name(other))},
                           "fixed_label": str(masks / f.name), "moving_label": {"exp": str(masks / other)},
                           "spacing": [float(z) for z in nib.load(f).header.get_zooms()[:3]]}
        return cases
    if name == "abdomenmrct":         # fixed = MRI, moving = CT; labels 1..4 = liver, spleen, both kidneys
        cases = {}
        for f in sorted(paths.ABDOMEN.glob("*_0000.nii.gz")):
            case = f.name.split("_")[1]
            other = f.name.replace("_0000", "_0001")
            labels = paths.ABDOMEN_RAW / "labelsTr"
            cases[case] = {"fixed": str(f), "moving": {"ct": str(f.with_name(other))},
                           "fixed_label": str(labels / f.name), "moving_label": {"ct": str(labels / other)},
                           "spacing": [float(z) for z in nib.load(f).header.get_zooms()[:3]]}
        return cases
    raise ValueError(f"unknown dataset {name!r}; known: {NAMES}")
