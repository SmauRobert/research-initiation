# Multimodal 3D registration: ConvexAdam, MCBO and MCPO

Deep Learning and Generative AI (Master 1), project component 1.
**Smau George Robert** and **Florea Robert Andrei**.

**Start with the paper: [report/main.pdf](report/main.pdf)** (4 pages).

We reproduce three registration methods that need no training on brain MRI–ultrasound and abdominal CT–MRI, remove
MCPO's parts one at a time, and try four changes to it.

## Where to look

| Component 1 item        | In the paper | Code and raw results                                                                                                                     |
| ----------------------- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Problem and method      | I, II        | [successors.py](src/methods/successors.py)                                                                                               |
| Summaries of the papers | II           |                                                                                                                                          |
| Data and protocol       | III          | [src/common](src/common)                                                                                                                 |
| Reproduction            | IV           | [01_reproduce.py](src/benchmark/01_reproduce.py), [results](output/01_reproduce/results.csv)                                             |
| Ablation                | V            | [02_ablation.py](src/benchmark/02_ablation.py), [results](output/02_ablation/results.csv)                                                |
| Extensions              | VI           | [extensions.py](src/methods/extensions.py), [03_extension.py](src/benchmark/03_extension.py), [results](output/03_extension/results.csv) |
| Next steps              | VII          |                                                                                                                                          |

## Main results

Landmark error in mm (lower is better); Dice for the abdomen (higher is better).

| Method              | RESECT pre | RESECT post | BITE pre | BITE post | Abdomen  |
| ------------------- | ---------- | ----------- | -------- | --------- | -------- |
| No registration     | 5.37       | 5.92        | 4.18     | 5.93      | 0.37     |
| ConvexAdam, default | 5.43       | 5.93        | 3.10     | 5.43      | 0.78     |
| ConvexAdam, tuned   | 2.76       | 3.22        | 2.46     | 3.66      | 0.59     |
| MCBO                | 4.15       | 5.24        | 3.19     | 4.26      | 0.65     |
| MCPO                | **1.94**   | **2.45**    | **2.45** | **2.97**  | **0.81** |

MCPO has the best mean on every set, but its lead over tuned ConvexAdam is statistically significant only on BITE
post-resection.

## Layout

```
report/                 the paper (LaTeX, figures, PDF)
src/benchmark/          the three runs (01_, 02_, 03_) and their shared loop and metrics
src/methods/            calls into the authors' MCBO and MCPO code, and our changes
src/common/             dataset preparation and loading
src/visualisation/      report_figures.py makes the paper's figures and tests
output/0*/              one row per patient and method (results.csv), and the run log
output/convexadam/      earlier ConvexAdam tuning; the runs read the patient split and tuned setting from it
```

The files not listed here (`convexadam_benchmark.py`, `effects.py`, `own_convexadam.py`, the Streamlit app,
`output/visualisations/`) belong to that earlier tuning study.

## Running it

Everything runs from the repository root, on an NVIDIA GPU with 16 GB.

**1. Environment.** Python 3.13 and a `.venv` with the packages in [pyproject.toml](pyproject.toml) (PyTorch cu128).

**2. Authors' code**, cloned into `implementations/_upstream/`:

| Folder       | Repository                                                                        |
| ------------ | --------------------------------------------------------------------------------- |
| `convexAdam` | [multimodallearning/convexAdam](https://github.com/multimodallearning/convexAdam) |
| `MCBO`       | [wjiazheng/MCBO](https://github.com/wjiazheng/MCBO)                               |
| `MCPO`       | [wjiazheng/MCPO](https://github.com/wjiazheng/MCPO)                               |
| `anatomix`   | [neel-dey/anatomix](https://github.com/neel-dey/anatomix)                         |

**3. Data**, under `data/`:

| Dataset              | Download                                                                                         | Expected folder                                        |
| -------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------ |
| RESECT               | [doi.org/10.11582/2017.00004](https://doi.org/10.11582/2017.00004)                               | `data/resect/RESECT/NIFTI/`                            |
| BITE, groups 2 and 4 | [BITE database](https://nist.mni.mcgill.ca/bite-brain-images-of-tumors-for-evaluation-database/) | `data/bite/group2/group2/`, `data/bite/group4/group4/` |
| AbdomenMRCT          | [Learn2Reg](https://learn2reg.grand-challenge.org/)                                              | `data/abdomenmrct/AbdomenMRCT/`                        |

```bash
python src/common/prepare_resect.py before
python src/common/prepare_resect.py after
python src/common/prepare_bite.py
python src/common/prepare_abdomen.py
```

**4. Runs.**

```bash
python src/benchmark/01_reproduce.py
python src/benchmark/02_ablation.py
python src/benchmark/03_extension.py
python src/visualisation/report_figures.py
```

The runs skip whatever their `results.csv` already holds, so move those files away to recompute from scratch.
`python src/visualisation/report_figures.py charts` redraws the charts and tests from the committed results.
