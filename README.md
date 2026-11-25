# Research Initiation – Learn2Reg medical image registration

Research repository of **Smau George Robert** and **Florea Robert Andrei** (Master 1, research initiation).
It holds our literature research, notes, implementations and experiments on the **Learn2Reg** challenge series, with the focus on the **2026 tasks**:

- **PSMAReg** – longitudinal whole-body PSMA PET/CT registration with lesion-biomarker preservation
- **Learn2Breath** – inspiration/expiration chest-CT registration with large volume change (COPD)

Earlier editions (2020-2025) are covered as history: *how we got here*.

> Status (2026-11-25): research phase. No results reproduced yet. Next step: validate prior methods and test improvements within our hardware limits.

## Where to start
| If you want… | Read |
|---|---|
| What registration is, main method families, metrics | [docs/01-registration-primer.md](docs/01-registration-primer.md) |
| Learn2Reg 2020-2025: tasks, metrics, ranking, results, lessons | [docs/02-learn2reg-history.md](docs/02-learn2reg-history.md) |
| PSMAReg 2026: task, data, leaderboard, papers, code, gotchas | [docs/03-psmareg-2026.md](docs/03-psmareg-2026.md) |
| Learn2Breath 2026: task, data, leaderboard, official materials | [docs/04-learn2breath-2026.md](docs/04-learn2breath-2026.md) |
| Catalogue of tools, repos and historic implementations | [docs/05-tools-and-baselines.md](docs/05-tools-and-baselines.md) |
| Our machine and what we can/can't reproduce | [docs/06-environment-and-constraints.md](docs/06-environment-and-constraints.md) |
| Experiments to run, improvements, questions for the teacher, open items | [docs/07-research-directions.md](docs/07-research-directions.md) |
| **All tasks 2020-2026: every submission with write-up/code – method, hardware to reproduce, results** | [docs/08-submissions-table.md](docs/08-submissions-table.md) |
| Digest of the 8 PDFs we obtained manually (TMI paper, 2022 and 2024 slides, 2026 official design document) | [docs/09-local-pdf-sources.md](docs/09-local-pdf-sources.md) |

## Key findings so far (one screen)
1. **Registration** = finding a deformation that aligns a moving image to a fixed one; every method trades accuracy against regularity (no folding).
2. **Hybrid methods win**: learned features + optimisation (ConvexAdam 2021 overall winner; PSMAReg 2026 winner = anatomix features + FireANTs + lesion-volume constraints, no task-specific training).
3. **Dataset size decides whether deep learning wins** (LUMIR: yes; ReMIND2Reg: the classical NiftyReg baseline beat all participants).
4. **2026 ranking is multi-criteria**: accuracy, biomarker preservation (MTV/TLG), regularity (%NDV) – Learning baselines gain DSC but wreck lesion volume.
5. **PSMAReg** has public write-ups/code for ranks 1, 4, 5, 8; **Learn2Breath** has none.
6. Several heavy pipelines (winner ~42 GB VRAM, trainings of days on H100/4×4090) **exceed our 16 GB GPU**, so we focus on inference-only and training-light work.

## Repository layout
```
README.md                  <- this file (entry point)
docs/                      research notes, split by topic (see table above)
paper/                     LaTeX short paper (IEEEtran); build: latexmk -pdf main.tex
implementations/           external code we clone/adapt (one folder per method) - see its README
experiments/               our runs: configs, scripts, logs, results - see its README
```

## Conventions
- **Docs**: one topic per file in `docs/`, numbered; every doc starts with back/next links and states sources and dates. Facts we could not verify are marked *unverified* – keep that habit.
- **Implementations**: do not copy third-party code blindly; record upstream URL, commit hash and license in `implementations/<name>/README.md`. Large data/weights are never committed.
- **Experiments**: one folder per experiment `experiments/NNN-short-name/` with a README (question, setup, commands, results, conclusion) – template in [experiments/README.md](experiments/README.md).
- **Numbers**: always cite where a number comes from (paper table, repo CSV, our own run) and its protocol (validation vs hidden test, surrogate labels, etc.).

## Paper
`paper/main.tex` is a short IEEEtran introduction to Learn2Reg written as our shared understanding of the field. It is being reworked to focus on the 2026 tasks (history as background) and to be shorter; detailed material lives in `docs/`.

## References (primary sources)
- Learn2Reg site: https://learn2reg.grand-challenge.org/ (blocked automated access; read manually)
- Hering et al., Learn2Reg 2020-21 overview: https://arxiv.org/abs/2112.04489
- Hansen et al., Learn2Reg 2024 overview: https://arxiv.org/abs/2509.01217
- Chen et al., LUMIR: https://arxiv.org/abs/2505.24160 · critique: https://arxiv.org/abs/2512.15505
- PSMAReg official repo: https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA
- Learn2Breath official repo: https://github.com/MFaizyabAli/Learn2Reg26_L2B
- Participant papers: https://arxiv.org/abs/2610.18804 · https://arxiv.org/abs/2610.21451 · https://arxiv.org/abs/2611.25761
- Full link catalogue: [docs/05-tools-and-baselines.md](docs/05-tools-and-baselines.md)
