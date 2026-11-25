# 2. Learn2Reg – history (2020 → 2025)

Back to [README](../README.md) · Previous: [primer](01-registration-primer.md) · Next: [PSMAReg 2026](03-psmareg-2026.md)

Learn2Reg is a recurring MICCAI challenge benchmarking registration across anatomies, modalities and annotation types, comparing learning-based and classical methods on equal footing. Organisers (2020-24): Hering, Hansen, Dalca, Heinrich and others. 2026 is organised by Junyu Chen (JHU) and colleagues.

> The official site learn2reg.grand-challenge.org blocked automated reading (HTTP 403). The 2022, 2023 and 2025 editions are only partly documented here (via later papers and the LUMIR repos).

## Editions and tasks
| Year | Tasks (verified from papers/repos) | Source |
|---|---|---|
| 2020-21 | CuRIOUS (MR→US brain), Hippocampus MR, Abdomen CT-CT, Abdomen MR-CT (2021), OASIS brain (2021), Lung CT | [Hering et al. arXiv 2112.04489](https://arxiv.org/abs/2112.04489) |
| 2022-24 | NLST thoracic CT (introduced 2022, extended 2023) | [arXiv 2509.01217](https://arxiv.org/abs/2509.01217) |
| 2023 | ThoraxCBCT (OncoReg spin-off) | [arXiv 2503.23179](https://arxiv.org/abs/2503.23179) |
| 2024 | ReMIND2Reg (MR→iUS), LUMIR (unsupervised brain MR), COMULISglobe (2D histology), NLST | [arXiv 2509.01217](https://arxiv.org/abs/2509.01217) |
| 2025 | LUMIR25, ReMIND2Reg25 | [LUMIR25 repo](https://github.com/JHU-MedImage-Reg/LUMIR25_L2R25) |
| 2026 | **PSMAReg**, **Learn2Breath** | see [03](03-psmareg-2026.md), [04](04-learn2breath-2026.md) |

## Datasets 2020-21 (Table I of Hering et al.)
| Dataset | Modality | Anatomy | Setting | Train/Test | Annotations | Size / voxel |
|---|---|---|---|---|---|---|
| CuRIOUS | MR T1/FLAIR → US | brain glioma | intra-patient | 22 / 10 | 9-18 landmarks/case | 256²×288, 0.5 mm |
| Hippocampus | MR T1 | brain | inter-patient | 263 / 131 | 2 labels | 64³, 1 mm |
| Abdomen CT-CT | CT | abdomen | inter-patient | 30 / 20 | 13 organs | 192×160×256, 2 mm |
| Abdomen MR-CT | MR/CT | kidney, liver… | intra-patient | 8 / 8 pairs | 4 train / 9 test labels | 192×160×192, 2 mm |
| OASIS | MR T1 | brain | inter-patient | 416 / 39 | 35 labels | 160×192×224, 1 mm |
| Lung CT | CT insp/exp | lung | intra-patient | 20 / 10 | 100 landmarks (test) | 192²×208 |

## Metrics and ranking (2020-21 scheme)
DSC, DSC30, HD95, TRE, TRE30, SDlogJ, runtime (not ranked). Per metric: pairwise one-sided Wilcoxon signed-rank (p<0.05) → number of wins → rank score in [0.1, 1]; task score = geometric mean over metrics; methods in ≥4 tasks enter the overall ranking. 2026 extends this with Holm correction, bootstrap CIs and weighted component scores (see 03/04).

## Results 2021 (rank scores, from Hering et al.)
| Method | CuRIOUS | Hippocampus | CT-CT | MR-CT | OASIS | Lung | Overall |
|---|---|---|---|---|---|---|---|
| ConvexAdam | 0.77 | 0.75 | **0.94** | **0.82** | 0.82 | 0.81 | **0.82** |
| LapIRN | 0.49 | **0.93** | 0.82 | 0.77 | **0.92** | 0.73 | 0.76 |
| MEVIS | 0.42 | 0.78 | 0.60 | 0.67 | 0.51 | 0.78 | 0.61 |
| corrField | **0.85** | 0.34 | 0.53 | 0.81 | 0.37 | **0.87** | 0.59 |
| NiftyReg | 0.56 | 0.37 | 0.36 | 0.55 | 0.36 | 0.51 | 0.44 |

Selected task results (initial → best): OASIS DSC 0.56 → 0.82 (LapIRN); Abdomen CT-CT 0.28 → 0.69 (ConvexAdam, Estienne); Lung TRE 10.24 → 1.75 mm (corrField); CuRIOUS TRE 6.38 → 2.84 mm (corrField).

Team repos in the original resource list (2021): Bailiang (OASIS, `task3`), ConvexAdam, corrField, Estienne, Gunnarsson, Imperial (iSTN), LapIRN, Multi-brain, NiftyReg, PDD-Net, Winter. Links in [05-tools-and-baselines.md](05-tools-and-baselines.md).

**2021 findings:** hybrid DL+optimisation methods led; learning from labels helped mainly inter-patient tasks; smoother fields tended to be more accurate; one network shared across tasks (Gunnarsson) was worse than task-specific ones; no architecture was clearly superior. Biggest limitation per the organisers: test-structure labels were available for training (ConvexAdam on CT-CT: DSC 69% with 13 labels, 55% with 4, 45% with none).

## 2024
Overview: [Hansen et al., MELBA 2025, arXiv 2509.01217](https://arxiv.org/abs/2509.01217).
- **LUMIR** (unsupervised brain MR; 3,384 train, 590 test; metrics DSC/HD95/TRE/NDV): SITReg won (DSC 0.785, HD95 3.04, TRE 3.09, NDV 0.0025%), then MadeForLife, LYU1, next-gen-nn; best optimisation baseline FireANTs-Greedy ranked 12th; ANTs SyN 20th. Deep learning won because of the large training set. Paper: [Chen et al., arXiv 2505.24160](https://arxiv.org/abs/2505.24160); independent critique of its zero-shot claims: [LUMirage, arXiv 2512.15505](https://arxiv.org/abs/2512.15505).
- **ReMIND2Reg** (MR→iUS, 99 train/10 test): the organisers' classical NiftyReg baseline (TRE 2.87 mm) beat every participant (best: junyi-wang 4.42 mm; next_gen_nn 3.71 mm with ConvexAdam-based MCBO).
- **COMULISglobe** (2D histology): winner VROC (TRE 2.64 px).
- **Lesson:** dataset size decides whether DL wins; small multimodal tasks favour classical/optimisation methods.

## 2025
- LUMIR25 (harder validation, only LUMIR data allowed) and ReMIND2Reg25. ReMIND2Reg25 winner: [MCPO](https://github.com/wjiazheng/MCPO) (next-gen-nn; ConvexAdam/MCBO-based), method paper arXiv 2602.06288.

## Take-aways used by the 2026 entries
1. Hybrid pipelines (learned features + optimisation) are the robust choice.
2. Regularity (NDV) is now a first-class ranking component.
3. Test-time instance optimisation buys accuracy but costs time budget.
4. Pretrained / foundation features transfer (anatomix, uniGradICON, SynthMorph).
5. Beware label leakage and automatic-label bias (SLANT in LUMIR).

Local PDFs (the four 2024 workshop decks, the TMI paper, the 2022 slides, the 2026 design document) have now been read: see [09-local-pdf-sources.md](09-local-pdf-sources.md). 2022 (NLST winners xi/Birmingham and VROC, shared 0.707) and the 2024 participation numbers come from there.
