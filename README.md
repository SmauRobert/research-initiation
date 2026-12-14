# ConvexAdam benchmark on multimodal and lung registration

Research initiation project of **Smau George Robert** and **Florea Robert Andrei** (Master 1).
Our own implementation of [ConvexAdam](https://github.com/multimodallearning/convexAdam) (MIND-SSC features, coupled
convex optimisation, Adam refinement), tuned on tuning patients and tested once next to the authors' package
(seed 221022, 16 GB GPU).

Results: [figures](output/visualisations), [effect sizes](output/convexadam/effects.txt) and the Streamlit app.

## Layout
```
src/common/                        datasets, patient split (split.py), RAM/GPU guard, paths, RESECT preparation
src/convex-adam-implementation/    own_convexadam.py (ours), methods.py (wrapper of the authors' package)
src/benchmark/convexadam_benchmark.py   the benchmark
src/benchmark/                     also its metrics, selection rule and effect sizes
src/visualisation/                 figures, example images and the Streamlit app
data/                              datasets (not committed)
implementations/_upstream/         the authors' code (not committed)
output/convexadam/                 split, per-run scores (tuning.csv, test.csv), selected settings, effect sizes
output/visualisations/             figures and before/after images of every patient
paper/                             the paper draft
```

## Setup
1. `.venv` at the repository root with the packages in `pyproject.toml` (PyTorch cu128).
2. Clone the authors' code into `implementations/_upstream/convexAdam` (commit `b229e52e44b114e2040a503334c92269750c16b2`).
3. Data:
   - [RESECT](https://doi.org/10.11582/2017.00004) (CC BY 4.0; Xiao et al. 2017): the NIfTI `T1`, `FLAIR`, `US-before`,
     `US-after` and both landmark `.tag` files under `data/resect/RESECT/NIFTI/`, then
     `python src/common/prepare_resect.py before` and `python src/common/prepare_resect.py after`.
   - [Learn2Reg 2020 lung CT](https://zenodo.org/records/3835682) (CC BY 4.0): unzip `training.zip` into `data/lungct/`.

## Running (from the repository root)
```bash
python src/benchmark/convexadam_benchmark.py   # resumable; skips recorded runs; a PAUSE file here halts it
python src/benchmark/effects.py                # reliability of each setting's effect
python src/visualisation/example_slices.py     # slices of every tuning and test patient
python src/visualisation/plot_benchmark.py     # figures and before/after images
streamlit run src/visualisation/app.py         # interactive viewer, http://localhost:8501
```
