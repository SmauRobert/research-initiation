"""AbdomenMRCT: the 8 subjects with paired MRI (fixed) and CT (moving) and 4 organ labels.

Both images get zero background, the convention of the ultrasound sets: outside the provided body mask is 0, and
CT is shifted by +1024 HU so that air is 0.
Usage: python prepare_abdomen.py
"""
import json

import nibabel as nib
import numpy as np

import paths


def main():
    paths.ABDOMEN.mkdir(parents=True, exist_ok=True)
    meta = json.loads((paths.ABDOMEN_RAW / "AbdomenMRCT_dataset.json").read_text())
    for pair in meta["training_paired_images"]:
        for key, shift in (("0", 0.0), ("1", 1024.0)):
            source = paths.ABDOMEN_RAW / pair[key]
            if not source.exists():          # the json names some CT files "A0005"; the files have no "A"
                source = source.with_name(source.name.replace("_A", "_"))
            image = nib.load(source)
            mask = nib.load(source.parent.parent / "masksTr" / source.name).get_fdata() > 0
            data = np.clip(image.get_fdata(dtype=np.float32) + shift, 0, None) * mask
            nib.save(nib.Nifti1Image(data.astype(np.float32), image.affine), paths.ABDOMEN / source.name)
            print(source.name, float(data.max()), flush=True)


if __name__ == "__main__":
    main()
