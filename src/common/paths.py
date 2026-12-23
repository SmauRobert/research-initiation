"""Single source of truth for the folder layout.

    data/                              datasets (gitignored)
    implementations/_upstream/         authors' ConvexAdam, unmodified (gitignored)
    src/common/                        datasets, patient split, RAM/GPU guard, these paths
    src/convex-adam-implementation/    our ConvexAdam and the wrapper of the authors' one
    src/benchmark/                     the benchmark, its metrics, report and figures
    output/convexadam/                 split, scores, selected settings
    output/visualisations/             figures and before/after images
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
UPSTREAM = ROOT / "implementations" / "_upstream"
RESECT_RAW = DATA / "resect" / "RESECT" / "NIFTI"
RESECT = DATA / "resect" / "prepared"
RESECT_AFTER = DATA / "resect" / "prepared-after"
LUNGCT = DATA / "lungct" / "training"
BITE_RAW_PRE = DATA / "bite" / "group2" / "group2"
BITE_RAW_POST = DATA / "bite" / "group4" / "group4"
BITE_PRE = DATA / "bite" / "prepared-pre"
BITE_POST = DATA / "bite" / "prepared-post"
ABDOMEN_RAW = DATA / "abdomenmrct" / "AbdomenMRCT"
ABDOMEN = DATA / "abdomenmrct" / "prepared"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "convexadam"                 # split, scores and selected settings
PAUSE = ROOT / "PAUSE"
