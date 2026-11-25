# 8. Submissions table – all Learn2Reg tasks 2020-2026

Back to [README](../README.md) · Related: [history](02-learn2reg-history.md) · [PSMAReg](03-psmareg-2026.md) · [Learn2Breath](04-learn2breath-2026.md) · [our hardware](06-environment-and-constraints.md)

Goal: for every task, every submission for which we found a write-up or implementation, with **hardware needed to reproduce**, **method (broad)** and **results**. Used to decide what to work on.

## How to read this file
- **Hardware** = only what the sources state. "not stated" is the usual answer: most papers do not report GPU/VRAM/training time. Never assume.
- **Results** are copied from the cited table; metrics differ per task (DSC ↑, HD95 mm ↓, TRE mm ↓, SDlogJ/%NDV ↓, rank score ↑). Validation and test numbers are labelled.
- **Evidence**: *full* = full text read; *abs* = abstract/README only; *snippet* = search snippet. All pages were read through a summarising fetcher, so exact numbers should be re-checked before citing.
- Our machine for reference: RTX 5060 Ti **16 GB**, 32 GB RAM, Ryzen 5 5600X, WSL2 available ([06](06-environment-and-constraints.md)).
- Not read anywhere here: learn2reg.grand-challenge.org (HTTP 403), most Springer LNCS chapters. Eight PDFs obtained manually (TMI paper, 2022 slides, 2024 slides, 2026 design document) are digested in [09-local-pdf-sources.md](09-local-pdf-sources.md) and folded in below.

---------------------------------------------------------------------

## 0. Information-availability summary (to choose what to work on)

| Edition / task | Teams with public write-up or code | Hardware stated for reproduction? | Our feasibility (16 GB) |
|---|---|---|---|
| 2020-21 six tasks (Hering et al.) | ~15 of 21 have a ref or repo; repos: ConvexAdam, LapIRN, PDD-Net, corrField, NiftyReg, Estienne, Gunnarsson, Imperial, Multi-brain, Winter, Bailiang | only the common runtime machine (Xeon 4210R + Quadro RTX 8000); no per-team VRAM | small 3D volumes (64³-192×160×256): most are feasible |
| 2022 | ranking only (organiser slides, [09](09-local-pdf-sources.md)); no team paper/code identified except team repos of known groups (VROC, Fourier-Net/xi, ConvexAdam, LapIRN) | none | – |
| 2023 NLST / ThoraxCBCT / OncoReg | Fourier-Net, DINO-Reg, LapIRNv2 repo, MONAI notebook, VoxelMorph++ | RTX 4000 SFF Ada 20 GB (OncoReg paper, whose runs unclear) | likely |
| 2024 LUMIR | SITReg, next-gen-nn (EOIR), MadeForLife (GroupMorph), VROC, TimH, DutchMasters, lukasf, Bailiang, baselines | CPU runtimes for all; GPU only for next-gen-nn (A6000), SITReg (4×A100/H100 training; 0.37 s, 3.4 GB inference), TransMorph etc. | inference yes; training of SITReg no |
| 2024 ReMIND2Reg | NiftyReg baseline, MCBO, VROC, junyi-wang, (SamPLe-like) | junyi-wang: RTX 3090 | optimisation-based ones feasible |
| 2024 COMULISglobe | VROC, lWM (arXiv 2409.15931), baselines | lWM: RTX A6000, ~40 s init | likely |
| 2025 LUMIR25 | 3 arXiv papers (2602.06292, 2510.23079, 2603.26393) | A100/H100 (training), RTX 5090 32 GB (refinement < 10 GB) | inference/refinement maybe |
| 2025 ReMIND2Reg25 | MCPO (code, MIT) | RTX 3090 | **feasible** (optimisation-based) |
| 2026 PSMAReg | 4 with code/paper (winner, AdaptReg, koegl, mbeguin) | AdaptReg ≥16 GB (peak ≈13 GB); koegl H100 train / A6000 inference; winner ~42 GB | AdaptReg inference fits; koegl probably; winner no |
| 2026 Learn2Breath | none (only organiser baseline) | – | baseline feasible |

---------------------------------------------------------------------

## 1. Learn2Reg 2020-2021 (Hering et al., [arXiv 2112.04489](https://arxiv.org/abs/2112.04489))

**Hardware (all teams):** runtime was measured by the organisers on one machine: CPU Xeon Silver 4210R, GPU Quadro RTX 8000 (48 GB); start = first scan loaded, stop = field written. The paper states that the challenge design set **no computational constraints** and gives **no per-team GPU/VRAM/training time**. RT values below are in seconds (as implied by the text).
**Ranking:** Wilcoxon-based rank score 0.1-1 (higher is better).

### 1.1 Teams (method, tasks, code)
| Team | Method (broad) | Tasks | Code / write-up | Evidence |
|---|---|---|---|---|
| ConvexAdam | UNet semantic features (label-supervised for inter-patient tasks) or MIND; dense discretised correlation + convex optimisation; Adam instance refinement; diffusion regulariser, inverse consistency | all 6 | https://github.com/multimodallearning/convexAdam ; [arXiv 2112.03053](https://arxiv.org/abs/2112.03053) | full |
| LapIRN | Laplacian-pyramid network; 2021 version conditional on regulariser weight; instance optimisation only for CuRIOUS and Lung | all 6 | https://github.com/cwmok/Conditional_LapIRN ; Mok & Chung MICCAI 2020/2021 | full |
| corrField (baseline) | sparse correspondences on Förstner keypoints, exact message passing on a spanning tree, MIND-SSC; unsupervised, conventional | all 6 | https://grand-challenge.org/algorithms/corrfield/ ; Heinrich et al. MICCAI 2015 | full |
| NiftyReg (baseline) | B-spline FFD with bending and Jacobian penalties, NCC (CuRIOUS) or MIND; conventional | all 6 | https://github.com/KCL-BMEIS/niftyreg ; Modat 2010 | full |
| PDD-Net (baseline) | deformable-conv features → 6D dissimilarity tensor, mean-field inference + approximate min-convolutions | CuRIOUS, Hipp., CT-CT, Lung | https://github.com/multimodallearning/pdd_net ; Heinrich MICCAI 2019 | full |
| MEVIS | mostly conventional: coarse-to-fine Gaussian pyramid, L-BFGS per level, task-specific costs; Hippocampus uses weakly-supervised UNet | all 6 | Häger et al. 2020; Hering et al. 2021 (no code found) | full |
| Estienne | symmetric diffeomorphic STN, embedding merging; label pre-training with extra public data | Hipp., CT-CT | https://github.com/TheoEst/abdominal_registration ; Estienne et al. 2020 | full |
| Gunnarsson | PWC-Net-inspired pyramid, cost volumes; one network for 4 tasks | CuRIOUS, Hipp., CT-CT, Lung | https://github.com/ngunnar/learning-a-deformable-registration-pyramid | full |
| Imperial (iSTN) | image-and-spatial transformer networks; structure-guided + similarity losses | MR-CT, OASIS, Lung | https://github.com/biomedia-mira/istn ; Lee et al. 2019 | full |
| Multi-brain | groupwise unsupervised Bayesian model, Gauss-Newton; no pre-processing | MR-CT, OASIS, Lung | https://github.com/WTCN-computational-anatomy-group/mb ; Brudfors 2020 | full |
| Bailiang | DeepRegNet (MONAI) with LNCC, MIND-SSC, Dice, diffusion; DVF summed over decoder levels | OASIS | https://github.com/BailiangJ/learn2reg2021_task3 | full |
| Winter | conventional for Lung; attention-based DL for MR-CT and OASIS; two-step MR-CT with ROI-mask alignment | MR-CT, OASIS, Lung | https://github.com/WinterPan2017/ADLReg | full |
| PIMed | multi-slice segmentation network → maps; NCC loss; residual VoxelMorph with weak supervision (OASIS); geodesic density regression (Lung) | CT-CT, MR-CT, OASIS, Lung | Shao et al. MedIA 2021 (no code found) | full |
| 3Idiots | VoxelMorph-style, hybrid loss SSD+MI+Dice+L1, patch-wise training | OASIS | Han et al. arXiv 2021 (no code found) | full |
| Driver | dual-encoder UNet, fusion modules, rigid transform network, MI/LNCC, weak labels | MR-CT, OASIS, Lung | Lv et al. arXiv 2021 | full |
| Epicure | iterative Elastix, NCC + bending energy | Lung | Fourcade et al. 2020 | full |
| LaTIM | iterative vector-valued directional image representations in Elastix | MR-CT, OASIS, Lung | Jaouen et al. arXiv 2021 | full |
| Lifshitz | 3D ARFlow extension, multi-resolution warping, correlation, TV regulariser | Lung | Lifshitz & Raviv arXiv 2021 | full |
| Thorley | coarse-to-fine SAD, third-order diffusion regulariser, ADMM; post-processing UNet | OASIS | Thorley et al. MICCAI 2021 | full |
| Joutard | weakly-supervised CNN, features + coordinates, feature-distribution matching | CT-CT | no write-up found | full |
| lWM | Hippocampus: sequential field composition; OASIS: image pyramid UNet with residual blocks; MIND, Dice, inverse-consistency, diffusion | Hipp., OASIS | no write-up found | full |
| VoxelMorph (reference) | U-Net, similarity + smoothness | OASIS, Lung (subset) | https://github.com/voxelmorph/voxelmorph | full |

(Individual team papers' own hardware statements: see §1.3 if the follow-up search returned any.)

### 1.2 Results per task (test; columns as noted; RT in s)
Initial (unregistered) in the header line of each table.

**CuRIOUS** (initial TRE 6.38 / TRE30 12.00) – TRE / TRE30 / SDlogJ / RT / rank
| Team | TRE | TRE30 | SDlogJ | RT | Rank |
|---|---|---|---|---|---|
| corrField | 2.84 | 5.29 | 0.00 | 2.70 | 0.85 |
| PDD-Net | 3.08 | 6.28 | 0.00 | 8.21 | 0.83 |
| ConvexAdam | 3.31 | 5.82 | 0.00 | 1.33 | 0.77 |
| NiftyReg | 4.09 | 7.85 | 0.00 | 23.1 | 0.56 |
| LapIRN | 5.67 | 11.1 | 0.00 | 34.8 | 0.49 |
| MEVIS | 6.55 | 10.4 | 0.00 | 57.8 | 0.42 |
| Gunnarsson | 7.1 | 10.1 | 0.14 | 42.2 | 0.19 |

**Hippocampus MR** (initial DSC 0.55 / DSC30 0.36 / HD95 3.91) – DSC / DSC30 / HD95 / SDlogJ / RT / rank
| Team | DSC | DSC30 | HD95 | SDlogJ | RT | Rank |
|---|---|---|---|---|---|---|
| LapIRN | 0.88 | 0.86 | 1.30 | 0.05 | 1.03 | 0.93 |
| MEVIS | 0.85 | 0.84 | 1.55 | 0.05 | 0.59 | 0.78 |
| ConvexAdam | 0.84 | 0.83 | 1.85 | 0.07 | 0.48 | 0.75 |
| lWM | 0.79 | 0.76 | 2.20 | 0.08 | 0.80 | 0.63 |
| Estienne | 0.85 | 0.84 | 1.51 | 0.09 | 1.46 | 0.62 |
| PDD-Net | 0.78 | 0.76 | 2.23 | 0.07 | 0.35 | 0.58 |
| NiftyReg | 0.76 | 0.72 | 2.72 | 0.09 | 4.75 | 0.37 |
| corrField | 0.72 | 0.68 | 2.89 | 0.05 | 1.20 | 0.34 |
| Gunnarsson | 0.74 | 0.67 | 2.82 | 0.16 | 22.0 | 0.25 |

**Abdomen CT-CT** (initial 0.28 / 0.04 / 21.78)
| Team | DSC | DSC30 | HD95 | SDlogJ | RT | Rank |
|---|---|---|---|---|---|---|
| ConvexAdam | 0.69 | 0.45 | 11.03 | 0.06 | 2.75 | 0.94 |
| LapIRN | 0.67 | 0.47 | 12.51 | 0.12 | 3.80 | 0.82 |
| Estienne | 0.69 | 0.51 | 11.77 | 0.18 | 8.23 | 0.67 |
| MEVIS | 0.51 | 0.24 | 18.21 | 0.14 | 3.49 | 0.60 |
| corrField | 0.49 | 0.24 | 17.22 | 0.28 | 5.40 | 0.53 |
| PIMed | 0.49 | 0.23 | 15.75 | 0.05 | – | 0.49 |
| PDD-Net | 0.49 | 0.24 | 17.75 | 0.41 | 6.06 | 0.44 |
| Joutard | 0.40 | 0.13 | 17.25 | 0.05 | 3.67 | 0.42 |
| NiftyReg | 0.45 | 0.20 | 20.70 | 0.36 | 17.1 | 0.36 |
| Gunnarsson | 0.43 | 0.17 | 18.55 | 0.13 | 31.5 | 0.33 |

**Abdomen MR-CT** (initial DSC 0.33 / DSC9 0.22 / HD95 48.65)
| Team | DSC | DSC9 | HD95 | SDlogJ | RT | Rank |
|---|---|---|---|---|---|---|
| ConvexAdam | 0.75 | 0.73 | 24.92 | 0.09 | 1.30 | 0.82 |
| corrField | 0.76 | 0.73 | 23.35 | 0.10 | 2.13 | 0.81 |
| LapIRN | 0.76 | 0.69 | 22.81 | 0.12 | 1.50 | 0.77 |
| PIMed | 0.78 | 0.68 | 21.99 | 0.07 | 59.2 | 0.75 |
| MEVIS | 0.71 | 0.65 | 27.94 | 0.15 | 14.7 | 0.67 |
| Driver | 0.76 | 0.55 | 27.02 | 0.13 | 1.95 | 0.63 |
| NiftyReg | 0.65 | 0.55 | 33.09 | 0.12 | 11.0 | 0.55 |
| LaTIM | 0.54 | 0.49 | 41.17 | 0.13 | – | 0.39 |
| Winter | 0.55 | 0.41 | 35.51 | 0.85 | 2.79 | 0.31 |
| Imperial | 0.51 | 0.41 | 48.60 | 0.11 | 278 | 0.30 |
| Multi-brain | 0.54 | 0.44 | 38.21 | 0.48 | – | 0.30 |

**OASIS** (initial 0.56 / 0.27 / 3.86)
| Team | DSC | DSC30 | HD95 | SDlogJ | RT | Rank |
|---|---|---|---|---|---|---|
| LapIRN | 0.82 | 0.66 | 1.67 | 0.07 | 1.21 | 0.92 |
| ConvexAdam | 0.81 | 0.64 | 1.63 | 0.07 | 3.10 | 0.82 |
| lWM | 0.79 | 0.61 | 1.84 | 0.05 | 2.55 | 0.79 |
| Driver | 0.80 | 0.62 | 1.77 | 0.08 | 2.02 | 0.75 |
| PIMed | 0.78 | 0.58 | 1.86 | 0.06 | 3.47 | 0.71 |
| 3Idiots | 0.80 | 0.63 | 1.82 | 0.08 | 1.46 | 0.70 |
| Winter | 0.77 | 0.57 | 2.16 | 0.08 | 2.56 | 0.55 |
| MEVIS | 0.77 | 0.57 | 2.09 | 0.07 | 10.4 | 0.51 |
| Multi-brain | 0.78 | 0.59 | 1.92 | 0.57 | – | 0.38 |
| corrField | 0.74 | 0.51 | 2.36 | 0.08 | 5.14 | 0.37 |
| Thorley | 0.77 | 0.60 | 2.21 | 0.31 | – | 0.37 |
| NiftyReg | 0.73 | 0.51 | 2.37 | 0.06 | 5.00 | 0.36 |
| Bailiang | 0.67 | 0.42 | 2.74 | 0.04 | 1.38 | 0.33 |
| LaTIM | 0.74 | 0.52 | 2.31 | 0.08 | – | 0.32 |
| Imperial | 0.76 | 0.57 | 2.43 | 0.19 | 2610 | 0.29 |
(VoxelMorph baseline: mean Dice 76.88%, 7th-10th on DSC.)

**Lung CT** (initial TRE 10.24 / TRE30 16.80)
| Team | TRE | TRE30 | SDlogJ | RT | Rank |
|---|---|---|---|---|---|
| corrField | 1.75 | 2.48 | 0.05 | 2.91 | 0.87 |
| ConvexAdam | 1.79 | 2.70 | 0.06 | 1.82 | 0.81 |
| MEVIS | 1.68 | 2.37 | 0.08 | 95.4 | 0.78 |
| LapIRN | 1.98 | 2.95 | 0.06 | 10.3 | 0.73 |
| PDD-Net | 2.46 | 3.81 | 0.04 | 4.22 | 0.62 |
| LaTIM | 1.83 | 2.50 | 0.05 | – | 0.62 |
| Lifshitz | 2.26 | 3.01 | 0.07 | 2.90 | 0.61 |
| Imperial | 1.81 | 2.54 | 0.11 | 300 | 0.57 |
| PIMed | 2.34 | 3.27 | 0.04 | 623 | 0.55 |
| NiftyReg | 2.70 | 5.28 | 0.10 | 42.2 | 0.51 |
| Driver | 2.66 | 3.50 | 0.10 | 2.66 | 0.44 |
| Winter | 7.41 | 10.11 | 0.09 | 12.0 | 0.40 |
| Epicure | 6.55 | 10.29 | 0.07 | – | 0.29 |
| Multi-brain | 6.61 | 8.75 | 0.08 | – | 0.27 |
| Gunnarsson | 9.00 | 11.27 | 0.12 | 30.9 | 0.21 |
(VoxelMorph baseline TRE 7.51 mm, 13th; DIRLab transfer: MEVIS 1.22, ConvexAdam 1.31, corrField 1.34, LapIRN 1.98 mm.)

### 1.3 Hardware stated in the teams' own papers/repos (only 5 teams state any)
Everything else (ConvexAdam, corrField, PDD-Net, NiftyReg, MEVIS, Imperial, Gunnarsson, Winter, Bailiang, Multi-brain, PIMed, LaTIM, Epicure, Lifshitz, Thorley, lWM, Joutard): **not stated** in anything we could read.
| Team | Own write-up | Hardware stated (quote/paraphrase) | Notes |
|---|---|---|---|
| Estienne (2020 Tasks 3, 4) | [arXiv 2010.10897](https://arxiv.org/abs/2010.10897) (full text) | Task 3: 2× Tesla V100 16 GB, 300 epochs ≈ 12 h; Task 4: 2× GTX 1080 12 GB, 600 epochs ≈ 20 h; inference 6.21 s (Task 3) / 1.43 s (Task 4); ≈ 20 M parameters | pretrained models on Zenodo; repos abdominal_registration, hippocampus_registration; no license shown |
| 3Idiots (2021 OASIS) | [arXiv 2110.15027](https://arxiv.org/abs/2110.15027) (full text) | RTX 3090; 13 GB (training) / 11 GB (testing) GPU memory; Adam lr 1e-6, 200 000 steps, batch 1, 128³ patches; no wall-clock time | no code link; test Dice 80.47%, HD 1.80 mm, SDlogJ 0.082; ranked 5th on brain task |
| Driver (2021) | [arXiv 2109.12384](https://arxiv.org/abs/2109.12384) (journal paper, TMI 2022; short L2R report not found) | RTX 3090 + Xeon Gold 5220R; VRAM/time not stated; "≈ 1 s per 3D pair" inference (general claim) | code: OldDriverJinx/Progressvie-and-Coarse-to-fine-Registration-Network (TensorFlow 1.15.4, license unchecked) |
| LapIRN (2020) | MICCAI 2020 [arXiv 2006.16148](https://arxiv.org/abs/2006.16148); L2R 2020 chapter (LNCS 12587, text mirror); 2021 chapter not readable | 2020: RTX 2080 Ti, nothing else; repos tested on GTX 1080 Ti (LapIRN) and TITAN RTX (Conditional LapIRN) | MIT licence; 2021 conditional paper [arXiv 2106.12673](https://arxiv.org/abs/2106.12673) not opened; a snippet claiming "1st in 2021" conflicts with the overview (ConvexAdam 1st) |
| ConvexAdam (2021) | [arXiv 2112.03053](https://arxiv.org/abs/2112.03053) (full text) + TMI 2024 extension | **not stated**; "highly parallelisable on a GPU"; README: hyper-parameter search ≈ 1 h or less | Apache-2.0, `pip install convexAdam`; in the 2021 workshop paper: Task 1 Dice 75.4, Task 2 TRE 1.85, Task 3 Dice 79.9 |
| Imperial (2021) | ISTN [arXiv 1907.09200](https://arxiv.org/abs/1907.09200) (method paper only) | not stated | slowest runtimes of the field (RT 278 s, 2610 s on OASIS, 300 s on Lung); Apache-2.0 |
| Gunnarsson (2020) | MICCAI 2020 workshops (LNCS 12587), paper unread | not stated; README example uses `-gpus 0,1,2`, TensorFlow 2.0.2 | MIT; lowest ranks of the field |
| Winter (2021) | none; README only | not stated | no licence shown; attention U-Net; AdamReg-style Lung variant |
| PDD-Net (baseline) | MICCAI 2019/2020 papers | not stated | Apache-2.0 |
| Multi-brain (2021) | none for L2R; MATLAB + SPM12 | not stated | GPL-3.0 |
| MEVIS | LNCS 12587 abstract only (RegLib, proprietary Fraunhofer library per overview, unconfirmed) | not stated | no code found |

Verification (2026-11-25): tables III-VIII above were compared cell by cell with the TMI journal PDF (rendered images) and match. Overall rank scores (Table IX, teams with ≥ 4 tasks): ConvexAdam 0.82, LapIRN 0.76, MEVIS 0.61, corrField 0.59, NiftyReg 0.44, PIMed 0.35, PDD-Net 0.34, Gunnarsson 0.19 (intra-patient: ConvexAdam 0.80, corrField 0.84, LapIRN 0.65; inter-patient: LapIRN 0.89, ConvexAdam 0.83, MEVIS 0.62). Details in [09 §1](09-local-pdf-sources.md).

---------------------------------------------------------------------

## 2. Learn2Reg 2022

| Item | Status |
|---|---|
| Tasks | Task 1 NLST (new; 100 train pairs at release, >500 extended with automatic keypoints, 10 val, 25 test pairs with ≥ 100 manual landmarks); Task 2 continuation of 2021 (restructured); Task 3 "hidden" type-3 challenge on H1 lung / H2 abdomen MR / H3 brain (Docker train+inference, NVIDIA A100-80 on the organiser side) – source: organiser slides (Großbröhmer & Heinrich, MICCAI 2022 workshop) |
| Teams, methods | 9 teams on NLST (list below); no team papers or hardware found |
| Hardware | none stated by teams; organisers used an A100-80 for the hidden task |

**Task 1 NLST final test ranking** (all-rank score over KP-TRE, LM-TRE, SDlogJ, runtime; source: slides, see [09 §2](09-local-pdf-sources.md)):
| Rank | Team | Score | Method / code (what we know) |
|---|---|---|---|
| 1 (shared) | xi – Xi Jia, Jinming Duan (Univ. Birmingham), Docker | 0.707 | Fourier-Net family (band-limited displacement) – https://github.com/xi-jia/Fourier-Net (identification as the 2022 entry is an inference) |
| 1 (shared) | VROC – Sentker, Madesta, Werner (UKE Hamburg), displacement fields | 0.707 | variational registration, NCC/NGF + Demons forces – https://github.com/IPMI-ICNS-UKE/vroc |
| 3 | fraunhoferMEVIS (Docker) | 0.656 | MEVIS conventional pipeline (no code found) |
| 4 | cwmokab (Tony Mok) | 0.646 | LapIRN family – https://github.com/cwmok/LapIRN |
| 5 | convexAdam (Hanna Siebert) | 0.578 | ConvexAdam – https://github.com/multimodallearning/convexAdam |
| 6 | corrfield (organiser baseline) | 0.503 | https://grand-challenge.org/algorithms/corrfield/ |
| 7 | BDAV_USYD (Mingyuan Meng) | 0.400 | not found |
| 8 | yihaoliu (Yihao Liu) | 0.252 | not found |
| 9 | Sunnybrook-Waterloo (Vignesh Sivan) | 0.147 | not found |

Hidden Task 3: 4 participating teams; successful submissions H1 lung 4/4, H2 abdomen 1/3, H3 brain 1/3; organiser baselines (`l2r_git` self-configuring, deedsBCV, corrField, zero field) all ran on every hidden task. Interim DSC figures are in [09 §2](09-local-pdf-sources.md) (column-to-task mapping unverified). Per-team 2022 results of Task 2 and the final Task 3 ranking were **not** in the slides. Candidate sources: LNCS 2022 workshop proceedings and the grand-challenge leaderboards (open manually).

---------------------------------------------------------------------

## 3. Learn2Reg 2023

Design document (Zenodo 7844799, plan dated April 2023): Task 1 NLST thoracic registration (110 train / 22 val in phase 1; hidden 1300 train / >100 val / >200 test via Docker in phase 2); Task 2 multi-task continuation (Abdomen MR-CT, Lung CT, OASIS); Task 3 self-configuring meta-learning on hidden datasets. ThoraxCBCT (OncoReg spin-off) also ran in 2023. Only **NLST** and **ThoraxCBCT/OncoReg** results were found; Task 2/3 results: not found.

### 3.1 NLST (results table from the 2024 overview, arXiv 2509.01217). Initial TRE 10.40 mm
| Team | Method (broad) | Hardware stated | TRE mm / SDlogJ / rank | Code / write-up | Evidence |
|---|---|---|---|---|---|
| LapIRNv2 | conditional Laplacian-pyramid network (Mok & Chung 2021); challenge-specific details not given | not stated | 1.441 / 0.042 / 0.800 | https://github.com/cwmok/Conditional_LapIRN (not confirmed as the exact entry) | full (overview) |
| corrfield (baseline) | symmetric regularised keypoint correspondence | not stated | 1.638 / 0.038 / 0.670 | grand-challenge algorithm page | full |
| Birmingham | Fourier-Net / Fourier-Net+ (band-limited displacement); NLST submission = average of LKU-Net and cascaded Fourier-Net+ | not stated (no GPU named in README) | 1.425 / 0.045 / 0.553 | https://github.com/xi-jia/Fourier-Net ; [arXiv 2307.02997](https://arxiv.org/abs/2307.02997) | abs/snippet |
| UKE | not described | not stated | 2.435 / 0.062 / 0.489 | none found | – |
| MONAI (baseline) | lightweight learning-based pairwise registration | not stated | 2.042 / 0.039 / 0.452 | https://github.com/Project-MONAI/tutorials/blob/main/3d_registration/learn2reg_nlst_paired_lung_ct.ipynb | full |
| UCLA | not described | not stated | 2.934 / 0.071 / 0.352 | none found | – |

Top-4 nodule TRE 1.135-1.434 mm; top methods ran in "several seconds" (no hardware given).

### 3.2 ThoraxCBCT (test; Heyer et al., [arXiv 2503.23179](https://arxiv.org/abs/2503.23179)). Initial TRE 11.91 / DSC 29.04
Hardware sentence in the paper: "All trainable models were trained and evaluated on an NVIDIA RTX 4000 SFF Ada Generation GPU with 20 GB" (unclear whose runs).
| Team | Method (broad) | TRE / TRE30 / DSC % / HD95 / SDlogJ | Rank | Code | Evidence |
|---|---|---|---|---|---|
| ConvexAdam* (baseline) | feature-based convex + Adam | 4.93 / 4.98 / 68.40 / 38.00 / 0.10 | 0.710 | https://github.com/multimodallearning/convexAdam | summariser |
| SynDeeds (winner) | Deeds on fixed image after learned residual restoration module | 6.01 / 5.67 / 70.16 / 22.97 / 0.15 | 0.705 | not found | summariser |
| NiftyReg* | FFD | 4.90 / 4.51 / 62.11 / 43.41 / 0.05 | 0.577 | – | summariser |
| DeedsBCV* | discrete optimisation | 8.76 / 7.38 / 69.00 / 22.38 / 0.16 | 0.537 | https://github.com/mattiaspaul/deedsBCV | summariser |
| Fourier-Net (Birmingham) | Fourier-Net, NCC + bending + keypoint-mask Dice, 700 instance-opt. steps/pair | 4.03 / 3.85 / 61.91 / 47.80 / 0.07 | 0.535 | https://github.com/xi-jia/Fourier-Net | summariser |
| SSKJLBW | single-shot unsupervised, GroupRegNet-based, 128×128×64 input, ~3 min/case | 5.80 / 7.44 / 69.45 / 17.60 / 0.26 | 0.515 | not found | summariser |
| VoxelMorph++* | heatmap displacement prediction, keypoint self-supervision, MIND IO | 13.06 / 16.75 / 46.28 / 33.34 / 0.12 | 0.357 | https://github.com/mattiaspaul/VoxelMorphPlusPlus (snippet) | snippet |

### 3.3 OncoReg (hidden UKSH cohort, 3-fold CV). Initial TRE 6.41 / DSC 43.38
| Team | Method (broad) | TRE / TRE30 / DSC % / HD95 / SDlogJ | Runtime (s) | Rank |
|---|---|---|---|---|
| TimH (ConstrICON, late) | inverse-consistent registration, FBCT cropped to CBCT field of view | 5.30 / 6.31 / 63.21 / 6.92 / 0.039 | N/A | 0.73 |
| DINO-Reg Ensemble (official winner) | frozen DINOv2 slice features → PCA → ConvexAdam; second round with MIND | 3.94 / 7.63 / 63.89 / 31.12 / 0.062 | >300 | 0.67 |
| VoxelMorph++ | see above | 4.66 / 8.45 / 62.36 / 26.86 / 0.081 | <60 | 0.60 |
| ConvexAdam | baseline | 4.16 / 7.89 / 60.13 / 31.03 / 0.066 | <5 | 0.60 |
| DINO-Reg | single round | 4.53 / 8.46 / 57.64 / 81.83 / 0.039 | >300 | 0.57 |
| SynDeeds | – | 4.51 / 7.93 / 59.93 / 28.29 / 0.100 | N/A | 0.52 |
| MONAI SegResNet | – | 4.78 / 8.97 / 53.63 / 32.37 / 0.048 | N/A | 0.46 |
| Fourier-Net | – | 6.01 / 10.52 / 60.67 / 23.53 / 0.103 | >300 | 0.44 |
| DeedsBCV | – | 7.99 / 12.28 / 58.33 / 22.33 / 0.154 | <15 | 0.34 |
| NiftyReg | – | 7.98 / 12.38 / 37.30 / 32.71 / 0.061 | <60 | 0.31 |

DINO-Reg paper: MICCAI 2024, [arXiv 2402.15687](https://arxiv.org/abs/2402.15687) (Song, Xu, Yan; code not found). Notes: the Birmingham README claims a 2nd prize (OncoReg 2024) that does not match this table (unresolved). Whether TimH or DINO-Reg Ensemble is "winner" – the summariser reported both; check the original.

---------------------------------------------------------------------

## 4. Learn2Reg 2024

Local slide decks (Heyer; next-gen-nn; VROC; Wodzinski) add participation numbers, dataset sizes and method details, summarised in [09 §3](09-local-pdf-sources.md); where slide numbers differ from the overview paper (COMULIS ranks, LUMIR podium cards) the paper is followed here and the difference is noted there. next-gen-nn's LUMIR entry (EOIR) used an **NVIDIA A6000**, 200 epochs, Adam 4e-4 (their slides). VROC: case-wise hyper-parameter optimisation with NCC as surrogate loss (slides).

Overview: Hansen et al., [arXiv 2509.01217](https://arxiv.org/abs/2509.01217) (MELBA 2025). The overview reports **no hardware or per-pair runtime** for any task. LUMIR paper ([arXiv 2505.24160](https://arxiv.org/abs/2505.24160)) reports **CPU** runtimes (Intel Xeon Silver 4410Y, 535 GB RAM, mean of 10 runs incl. I/O); it says most methods run in about 30 s or less on GPU.

### 4.1 LUMIR (unsupervised inter-subject brain T1 MRI; 590 test images). Initial: TRE 4.38, DSC 0.555, HD95 4.91
| Team (overview rank score) | Method (broad) | Hardware stated | TRE / DSC / HD95 / %NDV | CPU time (s) | Code / write-up | Evidence |
|---|---|---|---|---|---|---|
| honkamj, 0.814 | SITReg: multi-resolution, symmetric, inverse-consistent, topology-preserving by construction; LNCC + gradient penalty; fine-tuned with group-consistency loss | training: 4 GPUs (A100/H100 recommended), fine-tune needs a multiple of 3 GPUs ("very memory hungry"); inference (OASIS, RTX 3090): 0.37 s, 3.4 GB, 1.2 M params | 3.09 / 0.785 / 3.04 / 0.0025 | 51.70 | https://github.com/honkamj/SITReg ; [arXiv 2303.10211](https://arxiv.org/abs/2303.10211) (no pretrained weights mentioned) | full (README + paper partially) |
| next_gen_nn, 0.781 | cascaded conv backbone, co-attention, large-kernel conv, image-guided bilateral filtering; NCC + gradient smoothness (weights 1, 6); 200 epochs, Adam 4e-4, bs 1 | "Nvidia A6000 server" (VRAM not stated); training time not reported | 3.12 / 0.777 / 3.28 / 0.0001 | 16.50 | [arXiv 2409.00917](https://arxiv.org/abs/2409.00917) ; code github.com/XiangChen1994/EOIR (listed in LUMIR paper) | full (abs+summary) |
| MadeForLife, 0.737 | GroupMorph: grouping update modules + contextual fusion, shared dual encoder | not found | 3.07 / 0.778 / 3.29 / 0.0121 | 8.79 | https://github.com/TVayne/GroupMorph | abs |
| zhuoyuanw210, 0.723 | dual-stream pyramid encoder with ModeTv2 motion-decomposition transformer decoder | not found (GPU-only) | 3.14 / 0.773 / 3.23 / 0.0045 | – | ModeTv2: [arXiv 2403.16526](https://arxiv.org/abs/2403.16526), https://github.com/ZAX130/ModeTv2 (underlying method) | abs |
| LYU1, 0.722 | shared encoder + auxiliary decoder, five-scale fusion pyramid | not found | 3.13 / 0.778 / 3.25 / 0.0150 | 15.86 | none found | – |
| DutchMasters, 0.702 | instance optimisation of uniGradICON with gradient projection to resolve similarity/regulariser conflict; AMSGrad 2e-5, 50-100 steps | not found | 3.11 / 0.770 / 3.26 / 0.0030 | 1458.44 | [arXiv 2410.15767](https://arxiv.org/abs/2410.15767) | abs |
| lukasf, 0.561 | fine-tunes pretrained TransMorph (200 epochs, FAdam, LNCC + 0.5·gradient correlation) | not found | 3.14 / 0.764 / 3.42 / 0.2761 | 4.62 | [arXiv 2412.20822](https://arxiv.org/abs/2412.20822) | abs |
| Bailiang, 0.526 | dual-stream encoders, coarse-to-fine, correlation layers, progressive composition | no GPU in README | 3.16 / 0.774 / 3.33 / 0.0222 | 14.93 | https://github.com/BailiangJ/rethink-reg ; [arXiv 2407.19274](https://arxiv.org/abs/2407.19274) (whether = LUMIR entry: unconfirmed) | abs |
| TimH, 0.487 | ConstrICON multi-step consistent operator, three residual U-Nets, SVFs; LNCC + Jacobian + bending | not found | 3.19 / 0.730 / 3.57 / 0.0000 | 9.41 | https://github.com/timH6502/MultiStepConsistent-LUMIRReg | README only |
| LoRA-FT, 0.384 | LoRA fine-tuning of uniGradICON, no labels | not found | 3.24 / 0.736 / 3.73 / 0.0033 | 18.20 | none found | – |
| VROC, 0.351 | classical: multi-Otsu label maps, NCC forces then Demons forces, whole-image NCC | not found | 3.23 / 0.760 / 3.63 / 0.0475 | 152.70 | https://github.com/IPMI-ICNS-UKE/vroc | README |

Baselines (organisers, CPU s): uniGradICONiso rank 0.668 (1265.9), VFA 0.667 (13.97), TransMorph 0.518 (8.00), deedsBCV 0.423 (43.34), uniGradICON 0.402 (16.69), SynthMorph 0.361 (28.62), ANTsSyN 0.265 (988.7), VoxelMorph 0.157 (4.11); FireANTs-Greedy 61.24 s, SyN 2289.42 s (LUMIR paper ranks them 12th and 16th). Note: the LUMIR paper and the overview use different ranking schemes (e.g. VROC 13th vs 17th), cite one consistently.

### 4.2 ReMIND2Reg 2024 (MR→iUS; 5 test teams). Initial TRE 4.81 / TRE30 7.50
| Team | Method (broad) | Hardware stated | TRE / TRE30 / rank | Code / write-up | Evidence |
|---|---|---|---|---|---|
| niftyreg* (baseline) | symmetric block matching + least-trimmed-squares | not found | 2.87 / 4.54 / 0.962 | https://github.com/KCL-BMEIS/niftyreg | full |
| junyi-wang | 3D CycleGAN style transfer (US→T1-like) + NiftyReg affine + pretrained SynthMorph | RTX 3090 GPUs (VRAM not stated); CycleGAN 400 epochs on 97 subjects | 4.42 / 6.01 / 0.805 | [arXiv 2508.05240](https://arxiv.org/abs/2508.05240) (code not found) | abs |
| VROC | smoothing + clipping, global NCC variational registration, then NGF refinement | not found | 3.63 / 6.24 / 0.661 | https://github.com/IPMI-ICNS-UKE/vroc | README |
| next_gen_nn | MCBO: MIND-SSC pyramid + coupled convex optimisation + Adam smoothing; fusion over ceT1/T2 | not reported | 3.71 / 6.49 / 0.661 | [arXiv 2409.05040](https://arxiv.org/abs/2409.05040) ; https://github.com/wjiazheng/MCBO | abs |
| IGRTS | higher-order MRF on Gabor attribute vectors, topology via Jacobians, QPBO | not found | 4.94 / 7.42 / 0.325 | none found | – |
| SamPLe | 3D SIFT keypoints + Siamese CNN descriptors (trained), least-squares fit | not found | 14.73 / 17.51 / 0.100 | possibly [arXiv 2507.18551](https://arxiv.org/abs/2507.18551) / github.com/morozovdd/crosskey (later version, 2.39 mm; identity low-medium confidence) | snippet |

### 4.3 COMULISglobe SHG/BF (2D histology; 5 test teams). Initial TRE 69.6 / TRE30 102 px
| Team | Method (broad) | Hardware stated | TRE / TRE30 / rank | Code / write-up |
|---|---|---|---|---|
| VROC | handcrafted preprocessing + affine, U-Net SHG-like synthesis, NCC + Demons multi-resolution | not found | 2.64 / 2.86 / 0.90 | https://github.com/IPMI-ICNS-UKE/vroc |
| next_gen_nn | COMIR-adapted modality-invariant backbone, XFeat prealignment, MI selection, ConvexAdam-style fine-tuning | not found | 2.93 / 3.18 / 0.77 | (MCBO paper covers a different COMULIS task) |
| greedy* (baseline) | affine Greedy, CPU | CPU | 3.03 / 3.29 / 0.77 | https://github.com/hansenlasse/L2R-COMULIS-baseline-greedy |
| lWM | SuperPoint + SuperGlue affine init with rotation/scale search, multilevel instance-optimised deformable registration with local MI | RTX A6000; initial alignment ≈ 40 s/case; deformable time not reported | 3.10 / 3.42 / 0.46 | [arXiv 2409.15931](https://arxiv.org/abs/2409.15931) (Wodzinski & Müller; identity medium), DeeperHistReg arXiv 2404.14434 |
| globalign* (baseline) | frequency-domain cross-mutual-information (global rigid) | not found | 3.21 / 3.64 / 0.28 | https://github.com/MIDA-group/globalign |

### 4.4 NLST
Carried over; see 3.1.

---------------------------------------------------------------------

## 5. Learn2Reg 2025

Only two tasks found: **LUMIR25** and **ReMIND2Reg25**. Final test leaderboards: **not found** (site 403; LUMIR25 README ranking is an image). Springer proceedings LNCS 16254 (11 of 38 papers) could not be read.

### 5.1 LUMIR25 (zero-shot extension of LUMIR: out-of-domain and multi-modal T1/T2 validation)
| Team | Method (broad) | Hardware stated | Results | Code / write-up | Evidence |
|---|---|---|---|---|---|
| Liu et al. (Hengjie Liu, Ke Sheng …) | LUMIR24-style pyramids + MIND-based multimodal loss, intensity randomisation as augmentation, lightweight instance-specific optimisation of feature encoders; trained only on T1w | not found | claims **1st overall on LUMIR25 test** (abstract); numbers not read | [arXiv 2602.06292](https://arxiv.org/abs/2602.06292); code not found (a snippet link to BailiangJ/rethink-reg is unverified) | abs |
| Honkamaa & Marttinen (honkamj) | SITReg on MIND features, augmentations (noise, blur, inversion, gamma), NDV + group-consistency losses, ensemble of 5 | A100 and H100; group-consistency needs 3 GPUs per model; VRAM/time not reported | validation: baseline Dice (in/out/multi-modal) 77.7/76.2/28.4 → full 78.3/76.5/74.5; TRE 2.24; HD95 2.95; NDV 0.0015; "first on leaderboard two weeks before closing" | [arXiv 2510.23079](https://arxiv.org/abs/2510.23079) ; https://github.com/honkamj/SITReg (backbone) | full |
| Zhang, Zhao, Tao (TU Delft) | frozen VFA + Brain-ID contrast-invariant images when modality gap detected; three small U-Nets for residuals; 50-step Adam instance optimisation, LNCC + diffusion | RTX 5090 32 GB; refinement < 10 GB; no training/inference time (target ≈ 1 min/pair) | validation Dice: overall 0.7601 (in-domain 0.7756, out 0.7617, multi-modal 0.7430), NDV 0.0896; abstract ranks: 2nd multi-modal, 3rd out-of-domain, 4th overall | [arXiv 2603.26393](https://arxiv.org/abs/2603.26393); code "after test-phase evaluation" | full |
| Organiser baselines | SynthMorph, ConvexAdam (scripts), SynthSR+VFA (scripts) | – | validation (Zhang et al. table): VFA-SynthSR 0.7536, MultiGradICON 0.7429, SynthMorph 0.7012, ConvexAdam-MIND 0.6732, zero 0.5416 | https://github.com/JHU-MedImage-Reg/LUMIR25_L2R25 | full |

### 5.2 ReMIND2Reg25 (preoperative ceT1/T2 → post-resection iUS; 99 train, 5 val, 10 test patients; metrics TRE, TRE30, runtime on A100 40 GB)
| Team | Method (broad) | Hardware stated | Results | Code / write-up | Evidence |
|---|---|---|---|---|---|
| next-gen-nn (MCPO) – **1st** | MIND-SSC pyramid, dense-correlation SSD cost volumes, weight-balanced coupled convex optimisation with inverse-consistency, least-squares affine fit; optional 20-iteration Adam refinement with stochastic patch-MI loss (rigid and deform variants) | single RTX 3090 for instance optimisation; VRAM, per-case time not reported; no training (unsupervised optimisation) | validation TRE: initial 3.746; MCBO 2.367; MCPO-rigid **1.790**; MCPO-deform 2.766; Resect dataset: MCPO-deform 1.798; test: normalised score 0.911/1.0, 1st by narrow margin | https://github.com/wjiazheng/MCPO (MIT, one script) ; [arXiv 2602.06288](https://arxiv.org/abs/2602.06288) | full |
| NGF-driven approach; Gabor neighbourhood descriptor (LNCS chapters) | titles only from snippets | – | – | not found | snippet |
| Baselines in organiser repo | ConvexAdam, NiftyReg | – | numbers not found | https://github.com/ReubenDo/ReMIND2Reg | abs |

---------------------------------------------------------------------

## 6. Learn2Reg 2026

### 6.1 PSMAReg (longitudinal whole-body PSMA PET/CT, 16 test teams; see [03](03-psmareg-2026.md) for full leaderboard and metrics)
| Team (rank, score) | Method (broad) | Hardware stated | Results (CT DSC / CT HD95 / PET DSC / MTV% / TLG% / NDV%) | Code / write-up | Weights/container | Evidence |
|---|---|---|---|---|---|---|
| neeldey (1, 71.4) | no task training; FireANTs stage 1 on CT+PET+anatomix+MIND-SSC features with lesion-volume loss; stage 2 residual with organ Dice/Chamfer/region losses, LION lesions; FFT volume projection; fold repair | ~90 s/pair limit on H100 80 GB; local runs on RTX PRO 6000 96 GB; **≈42 GB peak** per pair on 1 GPU (L40S 163 s); 2 GPUs 42+8 GB; 4 GPUs 38/22/31/9 GB; Linux + nvcc | 0.830 / 4.6 / 0.610 / 1.78 / 1.39 / 0.0008 | [arXiv 2610.18804](https://arxiv.org/abs/2610.18804); https://github.com/neel-dey/reps-for-reg (MIT + Apache-2.0) | weights downloaded by CLI (anatomix, TotalSegmentator, LION); no container found | full |
| MIAgent / heyufan1995 (2, 37.3) | not described | – | 0.832 / 4.9 / 0.628 / 5.37 / 5.35 / 0.0032 | none found | – | – |
| tinymilky (3, 35.6) | not described | – | 0.832 / 4.6 / 0.598 / 3.41 / 3.24 / 0.0009 | none found | – | – |
| shishuyue – AdaptReg (4, 33.4) | frozen uniGradICON + per-voxel FiLM adapters conditioned on TotalSegmentator features (CT only); 4·Dice + 0.1·GradICON IC + 6·lesion-volume loss; ANTs rigid pre-reg | **inference: 1 GPU ≥16 GB, measured peak ≈13 GB**, RAM 32 GB, RTX 3090 ≈25-30 s/pair; **training: 4× RTX 4090, ≈34 h (paper); training GPU not stated in README** | 0.816 / 5.6 / 0.598 / 4.02 / 3.46 / 0.0273 | [arXiv 2611.25761](https://arxiv.org/abs/2611.25761); https://github.com/shishuyue/AdaptReg (Apache-2.0; Dockerfile, torch 2.1.2 / CUDA 12.1; deps nnunetv2 2.1, numpy 1.24.4, antspyx 0.6.3) | checkpoint "see Releases" (Releases page empty when read); base weights uniGradICON + TotalSegmentator Dataset291 must be fetched | full |
| koegl (5, 31.2) | ANTs affine → 3-level LapIRN (CT+PET inputs) → instance optimisation of residual SVF; MTV/TLG/Jacobian/bone-rigidity/NDV losses | training: one H100 80 GB, 2 d 6 h 7 min; inference ≈21 s/pair on RTX A6000 (README: ≥24 GB); container ≤90 s/pair on H100 | 0.813 / 5.9 / 0.591 / 3.52 / 4.21 / 0.0180 | [arXiv 2610.21451](https://arxiv.org/abs/2610.21451); https://github.com/koegl/psmareg (MIT) | weights in GitHub release (3.6 MB + 219 MB); Docker `ghcr.io/koegl/psmareg:v1.0.0` | full |
| lukasf98 (6, 28.1) | not described | – | 0.782 / 5.0 / 0.584 / 1.97 / 1.98 / 0.0010 | none found | – | – |
| abakei (7, 26.9) | not described | – | 0.822 / 5.0 / 0.607 / 6.54 / 7.99 / 0.0085 | none found | – | – |
| mbeguin (8, 26.6) | diffeomorphic CT+PET cascade; stages A/B/C synthetic-deformation pretraining, then fine-tuning; losses: LNCC/MIND-SSC/NCC, soft Dice on CT labels, PET MSE (capped, hot-region), lesion occupancy + translation + strain losses, smoothness | "a CUDA GPU", torch 2.8.0 + cu126; GPU model, VRAM, times **not stated**; Python 3.10-3.12 | 0.805 / 5.7 / 0.589 / 3.15 / 3.42 / 0.0055 | https://github.com/MarinaBeguin/psmareg (no LICENSE) ; paper link (ResearchGate) unreadable | none; train from scratch (250 fine-tune epochs; bs 1; lr 1e-5) | README + source |
| jbgeb, adidukre, longlai0000, bailiangj, housheng, dutchmasters, royxue07, kavehsfv (9-16) | not described | – | see [03](03-psmareg-2026.md) | none found | – | – |
| (related) XiangcenWu – FDG→PSMA | Swin-V2, CT-guided spatially-varying regulariser (not a challenge entry) | not stated | see [arXiv 2604.22905](https://arxiv.org/abs/2604.22905) | https://github.com/XiangcenWu/psma_gen (no README, no license, no weights found) | – | partial |

Organiser baselines: ConvexAdam, TransMorph (±IO), VoxelMorph (±IO), affine, identity – numbers in [03](03-psmareg-2026.md); ConvexAdam baseline ≈ 15 s/pair on GPU.

### 6.2 Learn2Breath (inspiration/expiration chest CT, large volume change; 16 test teams)
Public write-ups/code for participants: **none found**. Rows are leaderboard only (final score; lobe DSC; fissure HD95 mm; %NDV); full CSV columns in the repo (e.g. costophrenic ASD/HD95).
| Team | Final | Lobe DSC | Fissure ASD / HD95 | Costophrenic ASD / HD95 | %NDV | Method / code |
|---|---|---|---|---|---|---|
| jbgeb_VROC | 81.09 | 0.9349 | 1.92 / 8.86 | 1.16 / 4.59 | 0.0058 | not found |
| hengjieliu96 | 78.09 | 0.9443 | 3.02 / 13.33 | 1.04 / 5.14 | 0.0000 | not found |
| vjaouen_LaTIM | 71.74 | 0.9552 | 2.29 / 12.55 | 0.36 / 2.04 | 0.1907 | not found |
| hemoyang1999 | 67.56 | 0.9099 | 5.23 / 18.60 | 1.18 / 6.18 | 0.0000 | not found |
| UzL | 66.87 | 0.9358 | 2.57 / 11.65 | 1.72 / 6.99 | 0.0310 | not found |
| AI4Viaevum | 62.87 | 0.9071 | 6.89 / 21.08 | 1.06 / 6.30 | 0.0001 | not found |
| dslee | 53.73 | 0.8953 | 8.66 / 22.72 | 0.64 / 3.97 | 0.0510 | not found |
| songtaowei | 53.52 | 0.8865 | 2.91 / 14.54 | 9.57 / 31.22 | 0.0475 | not found |
| aryapmenon | 39.83 | 0.8306 | 7.56 / 29.53 | 12.03 / 41.90 | 0.0131 | not found |
| bailiangj | 39.83 | 0.8375 | 7.54 / 29.43 | 12.62 / 44.41 | 0.0026 | not found |
| fuhao_gxxx123 | 38.50 | 0.9026 | 5.44 / 22.87 | 5.29 / 23.53 | 2.5949 | not found |
| ali_raza | 22.89 | 0.7863 | 8.53 / 31.54 | 14.02 / 47.94 | 0.0959 | not found |
| zeybekoglu | 22.14 | 0.8251 | 13.38 / 47.44 | 0.96 / 4.97 | 0.2874 | not found |
| innoventures | 18.84 | 0.7332 | 10.85 / 34.54 | 19.49 / 54.87 | 0.0022 | not found |
| dutchmasters | 16.19 | 0.7734 | 11.62 / 32.91 | 14.58 / 49.08 | 0.3241 | not found |
| nacheng | 9.46 | 0.6779 | 11.17 / 29.14 | 20.67 / 49.76 | 7.1449 | not found |

Only the organiser baseline (ANTs affine + ConvexAdam-MIND SVF; https://github.com/MFaizyabAli/Learn2Reg26_L2B) is runnable; its H100 runtime is not reported.

---------------------------------------------------------------------

## 7. What this table tells us about choosing a focus
(Our interpretation, to be discussed with the teacher.)
1. **Best documented and reproducible on 16 GB:** ReMIND2Reg25/24 (MCPO/MCBO: open code, optimisation-based, RTX 3090) and the 2026 PSMAReg entries with explicit memory numbers (AdaptReg ≈13 GB peak; koegl on a 24 GB card).
2. **Richest comparative evidence per task:** 2021 six tasks (all methods compared by the same ranking with runtimes), LUMIR 2024 (11 teams + baselines, CPU runtimes).
3. **Poorly documented:** 2022 (nothing), 2023 Tasks 2-3, 2025 final leaderboards, all Learn2Breath participants, PSMAReg ranks 2, 3, 6, 7, 9-16.
4. **Hardware reporting is the weakest column everywhere**: only a handful of papers state GPU model, almost none state VRAM or training time. Any reproduction budget has to be estimated by running code, not read from papers.
5. Data access is a gating factor: public ReMIND2Reg (TCIA, CC BY 4.0), LUMIR training data (OpenBHB-derived, ~51 GB), NLST via the challenge; PSMAReg/Learn2Breath download route still unclear.
