"""The one split of the official benchmark: seed 221022, by patient, written once to output/convexadam/split.json.

RESECT: 7 patients for testing, drawn from the 22 with pre-resection landmarks; the same patients are the test
patients after resection. Lung CT: 6 of 20 pairs.
"""
import json

import numpy as np

import datasets
import paths

SEED = 221022
OUT = paths.RESULTS


def load():
    f = OUT / "split.json"
    if f.exists():
        return json.loads(f.read_text())
    rng = np.random.default_rng(SEED)
    pre, post, lung = (datasets.load(n) for n in datasets.NAMES)
    resect_test = sorted(rng.choice(sorted(pre), 7, replace=False).tolist())
    lung_test = sorted(rng.choice(sorted(lung), 6, replace=False).tolist())
    split = {name: {"tune": sorted(set(cases) - set(test)), "test": sorted(set(cases) & set(test))}
             for name, cases, test in (("resect-pre", pre, resect_test), ("resect-post", post, resect_test),
                                       ("lungct", lung, lung_test))}
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(split, indent=1))
    return split
