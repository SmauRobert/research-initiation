# 9. Local PDF sources (read 2026-11-25)

Back to [README](../README.md) · Related: [submissions table](08-submissions-table.md) · [history](02-learn2reg-history.md) · [PSMAReg](03-psmareg-2026.md) · [Learn2Breath](04-learn2breath-2026.md)

Eight PDFs that George downloaded manually (they are **not** committed to the repo). All were read in full with `pdftotext`; where a table was an image (journal paper) it was rendered and read visually. Slides contain little text, so slide-derived numbers were checked for consistency only where a second source exists.

| # | File | What it is | Used for |
|---|---|---|---|
| 1 | `HeringA2023Learn2Reg.pdf` | Hering et al., IEEE TMI 42(3), 2023 – Learn2Reg 2020-21 overview (17 p.) | verification of all 2020-21 result tables |
| 2 | `L2R_MICCAI_Mattias_final.pdf` | Slides, Großbröhmer & Heinrich, "Results of Learn2Reg 2022" (MICCAI 2022 workshop) | 2022 NLST results (previously "not found") |
| 3 | `L2R_Task3.pdf` | Slides, Großbröhmer, "Type 3 medical image registration challenge – learnings, pitfalls" | 2022 hidden-task design and lessons |
| 4 | `WBIR_24_L2R.pdf` | Master-seminar slides, W. Heyer, "Participation Learn2Reg 2024" (28 p.) | 2024 participation numbers, dataset sizes, podium tables |
| 5 | `WBIR_Presentation_nextgennn.pdf` | Poster/slides, team next-gen-nn (WBIR 2024) | method details for ReMIND2Reg, LUMIR, SHG-BF |
| 6 | `l2r_2024_5min_talk_VROC.pdf` | 5-min talk, team VROC (UKE Hamburg), WBIR 2024 | VROC method (all 2024 tasks) |
| 7 | `wbir2024_mw_l2r_comulis.pdf` | Slides, M. Wodzinski & H. Müller, COMULISglobe SHG/BF | method of the 3rd-place team |
| 8 | `271-Learn2Reg_2026-04-22T16-18-19-1.pdf` | MICCAI/BIAS "Structured description of the challenge design" for Learn2Reg 2026 (46 p., 2026-04-22) | official plan of PSMAReg and Learn2Breath |

> Note: the Read tool of the agent reported these files as password-protected. They are **not encrypted** (`pdfinfo`: Encrypted = no); the error was a tool problem. Text extraction with poppler worked without any password.

## 1. Learn2Reg 2020-21 overview (TMI paper)
- All six result tables (III-VIII) in [08 §1.2](08-submissions-table.md) were compared with the journal PDF and **match** (the earlier "misaligned rows" worry is resolved).
- **Table IX – overall rank scores** (teams with ≥ 4 tasks): ConvexAdam **0.82** (intra 0.80 / inter 0.83), LapIRN 0.76 (0.65 / 0.89), MEVIS 0.61 (0.61 / 0.62), corrField 0.59 (0.84 / 0.41), NiftyReg 0.44, PIMed 0.35, PDD-Net 0.34, Gunnarsson 0.19. corrField is the best *intra-patient* method, LapIRN the best *inter-patient* method.
- Runtime machine: Xeon Silver 4210R + Quadro RTX 8000; the design set **no** computational limits.
- Extra experiments: ConvexAdam on Abdomen CT-CT with 13 / 4 / 0 training labels → DSC 69 % / 55 % / 45 % (label bias; unseen neighbours still improve, e.g. esophagus +16 pts). DIRLab-4DCT transfer without re-tuning: MEVIS 1.22, ConvexAdam 1.31, corrField 1.34, LapIRN 1.98 mm (LapIRN identical on L2R lung and DIRLab).
- Lung CT 2020: only MEVIS reached TRE < 2 mm (1.72); 2021 (keypoints supplied for training): six teams < 2 mm.
- Lessons stated by the authors: a segmentation network whose output is used in the *cost function* of an optimisation (ConvexAdam) generalised better than feeding labels into a registration network; Dice loss on selected structures can overfit those structures; multimodal metrics (MIND/NGF/MI) are essential; keypoints + DL + instance optimisation work for lung.

## 2. Learn2Reg 2022 (slides 2 and 3) – the edition we previously had nothing for
**Structure**: Task 1 NLST (new; 100 train pairs + keypoints at release, extended > 500 pairs with automatic keypoints, 10 validation pairs, 25 test pairs with ≥ 100 manual landmarks each); Task 2 = continuation of the 2021 tasks, restructured to the hidden-task layout; Task 3 = "hidden" (type-3) challenge on **H1 lung (keypoints), H2 abdomen MR (labels), H3 brain (labels)**, run as Docker train+inference on an NVIDIA **A100-80**.
**NLST preprocessing** (organisers): convert/resample, nnU-Net lung masks, intensity-based rigid pre-alignment, automatic keypoint correspondences.
**Participants (Task 1)**: BDAV_USYD (M. Meng), yihaoliu (Yihao Liu), FraunhoferMEVIS (D. Budelmann), VROC (T. Sentker), Sunnybrook-Waterloo (V. Sivan), xi (Xi Jia), convexAdam (H. Siebert), cwmokab (T. Mok), corrfield (baseline).
**Final test ranking (all-rank score; metrics KP-TRE, LM-TRE, SDlogJ, runtime)**:

| Rank | Team | All-rank score |
|---|---|---|
| 1 (shared) | **xi** (Xi Jia, Jinming Duan, Univ. Birmingham) – docker | 0.707 |
| 1 (shared) | **VROC** (Sentker, Madesta, Werner, UKE Hamburg) – displacement fields | 0.707 |
| 3 | fraunhoferMEVIS (docker) | 0.656 |
| 4 | cwmokab | 0.646 |
| 5 | convexAdam | 0.578 |
| 6 | corrfield (baseline) | 0.503 |
| 7 | BDAV_USYD | 0.400 |
| 8 | yihaoliu | 0.252 |
| 9 | Sunnybrook-Waterloo | 0.147 |

The slide's TRE/runtime table was scrambled in extraction, so no TRE values are reported here; take them from the slides themselves or [arXiv 2509.01217](https://arxiv.org/abs/2509.01217) (which has the 2023 numbers).
**Hidden Task 3 (interim, organiser baselines)**: on the two hidden sub-tasks shown, a self-configuring baseline `l2r_git` (organisers; training + inference) reached mean DSC ≈ 52.0 % / 64.9 %, deedsBCV ≈ 50.5 % / 52.9 %, corrField ≈ 41.1 % / 42.5 %, zero field ≈ 34.9 % / 32.2 %; an unnamed leader row showed 63.8 % / 73.8 %. Which sub-task each column is, and who the leader is, cannot be confirmed from the extraction – *unverified*.
**Success rates** (4 teams in hidden task): H1 lung 4/4 successful submissions; H2 and H3 only 1 of 3 each; ≈ 40 % failure overall (CUDA incompatibility, missing checkpoints/inference scripts, hard-coded filenames, long training, storage blow-up, Docker permissions).
**Organiser lessons** (useful for us as a checklist when reproducing): require ≤ 1 h inference, documentation for install/train/infer, runtimes/storage independent of dataset size, a code check / snapshot evaluation before the deadline, more time, and communicate metrics early.

## 3. Learn2Reg 2024 (slides 4-7)
**Participation** (Heyer): validation-phase teams – ReMIND2Reg 13 (+2 baselines), LUMIR 18 (+1), COMULISglobe SHG-BF 8 (+1), 3D-CLEM 2 (+1); test-phase teams – 5 (+1), 12 (+8), 3, 1 (entries in validation: 134 / 253 / 124 / 24 as printed).
**Data facts**:
- ReMIND2Reg: 158 training pairs (unlabelled US/MR), 10 validation, ~40 test (stated "TBC"); fixed = post-resection iUS, moving = ceT1 and T2.
- LUMIR: 3,384 training subjects, validation 40 patients (38 pairs, 10 with landmarks), 590 test subjects; images 160×224×192 at 1 mm; sources OpenBHB, Taha et al. fiducials, OASIS.
- COMULISglobe SHG-BF: 2D, 156 / 10 / 40 images (train/val/test), cropped to 834×834 px; 3D-CLEM: 30 / 10 / 20 patches of 32×256×256, pre-rigidly aligned.
**Podiums as printed on the slides** (prize 250 / 150 / 100 $): ReMIND2Reg 1 junyi_wang (TRE 4.42, rank 0.805), shared 2 VROC and next-gen-nn (3.63 / 3.71, 0.661), organiser NiftyReg baseline 2.87 and rank 0.962 beats everyone; LUMIR 1 honkamj (SITReg, rank 0.773 on the card), 2 next-gen-nn, 3 MadeForLife; COMULISglobe 1 VROC (TRE 2.65, rank 0.815), 2 next-gen-nn (2.94, 0.634), 3 M. Wodzinski (3.11, 0.280).
**Discrepancies to remember** (not resolved): (a) the COMULIS ranks on the slides (0.815/0.634/0.280) differ from the overview paper's (0.90/0.77/0.46 in [08 §4.3](08-submissions-table.md)) – probably baselines included or not; (b) the LUMIR podium cards show different rank values (0.773/0.768/0.681) than the full list on a later slide (0.814/0.781/0.737 …), and in that list the third place is user "lieweaver" with the same TRE as MadeForLife – the cards seem to be an earlier ranking; our [08 §4.1](08-submissions-table.md) follows the overview paper.
**LUMIR full list on the slide**: 21 rows incl. baselines (deedsBCV, uniGradICON, SynthMorph, ANTsSyN, VoxelMorph, ZeroDisplacement 4.38 TRE), consistent with the ranking order already tabulated.

**Method details gained**
- **VROC** (UKE Hamburg; code github.com/IPMI-ICNS-UKE/vroc): fully differentiable *variational* registration, DL and classical parts combinable; pipeline = (1) task-specific preprocessing (Gaussian smoothing, modality mapping), (2) optional affine/rigid with NCC/NGF/MSE, (3) deformable with NCC/Demons forces, (4) **case-wise automatic hyper-parameter optimisation** using NCC as surrogate loss. ReMIND2Reg: smoothing + iUS intensity clipping, global NCC then NGF fine-tuning. SHG-BF: U-Net maps BF → SHG space, rigid with extensive hyper-parameter search (smoothing σ, step size), global NCC. 3D-CLEM: smoothing/clipping/[0,1] scaling, global variance-based loss then NGF. No hardware or timings in the slides.
- **next-gen-nn** (Hunan Univ., Cornell, Vanderbilt): ReMIND2Reg = **MCBO** (ConvexAdam-based multilevel correlation-balanced optimisation, max-fusion over ceT1/T2, level weights 0.10/0.27/0.27/0.36, smoothing kernel 5, 15 iterations; code github.com/wjiazheng/MCBO). LUMIR = **EOIR** (convolutional encoder + cascaded refinement, large-kernel, co-attention, large-channel; Adam 4e-4, 200 epochs, **NVIDIA A6000**; code github.com/XiangChen1994/EOIR). SHG-BF = COMIR-style cross-modal feature extractor + XFeat pre-alignment + MI as loss and selection criterion + ConvexAdam fine-tuning; code github.com/JackyWang22/Neon_ShgBf.
- **Wodzinski & Müller** (SHG/BF 3rd place): RegWSI pipeline from DeeperHistReg (github.com/MWod/DeeperHistReg); preprocessing H&E → HSV hue image → [0,1] → 5×5 median; SHG → [0,1] → 5×5 median; feature-based initial alignment with SuperPoint/SuperGlue (generalise to H&E and SHG without retraining), then intensity-based instance optimisation. Discussion points worth quoting to the teacher: feature-based methods resist missing correspondences better than intensity-based iterative ones; landmark annotation error is unclear when intensity distributions differ (Greedy baseline looked misaligned but scored lower error).

## 4. Learn2Reg 2026 official design document (file 8, 2026-04-22)
This is the **proposal/plan** (MICCAI BIAS structured description); the final execution differs in places, so always cross-check with the official repos ([03](03-psmareg-2026.md), [04](04-learn2breath-2026.md)).

### Common
- Hosted as an off-site challenge on grand-challenge.org (plan); half-day MICCAI 2026 slot; top-10 validation teams give short talks before test results; LNCS proceedings; **open call** after the conference (PSMAReg), so **late submissions may be possible** – ask the organisers.
- Participation: fully automatic; private data allowed but must be reported; organisers may participate but cannot win prizes; test phase requires an arXiv method description + Docker container with pre-trained models and **training code**, preferably rootless; up to 2 authors per team on the joint paper.
- Timeline planned: registration/train/val release March 2026, validation phase from April, test phase August 2026.
- Planned baselines for PSMAReg: VoxelMorph, TransMorph, VFA, ANTs, NiftyReg, Deeds ("lightweight configurations for whole-body volumes with standard GPU resources"). The organiser ConvexAdam baseline in the repos is what actually shipped.
- Organisers (PSMAReg): Junyu Chen, M. Faizyab Ali Chaudhary, Yihao Liu, Shuwen Wei, Harrison Bai, Yong Du, Jing Tang, Adam Alessio, Alessa Hering, Aaron Carass; with the SNMMI Physics, Instrumentation and Data Sciences Council.
- Licence of the data: CC BY-SA (PSMAReg).

### PSMAReg – what the design document adds
- Data origin: **autoPET III** (Ingrisch et al., Zenodo 10.5281/zenodo.10990932): 597 scans, 378 patients, 164 patients with ≥ 2 scans; mean age 71.2 ± 8.2.
- **Training 131 + validation 33 sequential cases** (8:2 split of the 164), plus **214 single-time-point patients** for training only (population-based/pretraining schemes).
- **Test: internal JHU cohort, 131 sequential cases = 262 scans from 131 patients**, mean age 72.6 ± 8.7; run only on organiser machines (IRB CIR00349673). This conflicts with the repo README (85 patients → 80 kept → 160 pairs "both directions") and the "~200 pairs" in other READMEs – the true test size is unresolved; plausible reconciliation (unverified): different counting of directions or later exclusions.
- Scanners: Siemens Biograph mCT/64/Horizon, GE Discovery 690/RX/IQ.
- Provided labels: autoPET lesion masks on PET; TotalSegmentator organs (117 labels) on low-dose CT. Test labels (hidden): manual lesions + PSMA-avid organs on PET (salivary and lacrimal glands, kidneys, liver, spleen, small bowel, bladder) + CT organs.
- Planned metrics: DSC and HD95 (CT organs and PET organs separately), NDV, MTV bias, TLG bias (definitions identical to [03](03-psmareg-2026.md)). The plan's ranking text is generic (Wilcoxon wins → rank score 0.1-1 → geometric mean); the repo's weighted version (accuracy 0.4 / biomarker 0.4 / regularity 0.2) is the final one.

### Learn2Breath – plan vs what shipped
| Item | Design document (plan, April 2026) | Official repo / results (see [04](04-learn2breath-2026.md)) |
|---|---|---|
| Data | **COPDGene only**: ~1,000 pairs with the largest volume change; ~800 train, ~20 val, 50-100 test | NLST train/val; hidden COPDGene test (≥ 2 L change), ~200 pairs |
| Resolution | probably 1 mm isotropic; HU clipped [-1024, 1024] → [-1, 1]; global affine pre-alignment planned | 224×192×224 at 1.5 mm, unnormalised HU, baseline does its own ANTs affine |
| Learning | "unsupervised" – only image pairs for training | no restriction visible; baseline is optimisation |
| Metrics | lobar DSC, **fissure PRAUC** (FissureNet segmentation, PRAUC 0.98), lung-mask Dice (+ surface distance), costophrenic ASSD, folding %, **runtime** | lobar DSC, fissure **ASD/HD95**, folding %NDV, costophrenic ASD/HD95; no runtime in the score |
| Ranking | Wilcoxon wins → 0.1-1 → geometric mean | one-sided Wilcoxon + Holm, 4-component geometric mean |
| Clinical motivation | DIR-derived biomarkers (lung function decline, mortality), early obstructive disease; inspiration = reference space | same |
| Raw data access | COPDGene images "available to researchers on application" (Data Coordinating Center); fissure/lobe labels generated for the challenge and never public | only through the challenge |

Consequence for us: do **not** rely on the plan for data sizes or metrics – use the repo values, and keep the plan only as motivation text. COPDGene itself is application-gated, so reproducing the *hidden test* is impossible; only validation-style experiments are.

## 5. What these PDFs changed in our conclusions
1. 2022 is no longer empty, but still has **no team code/hardware**; only the ranking and the organiser's self-configuring baseline `l2r_git`.
2. The 2020-21 numbers we tabulated are now **verified against the journal PDF** (no need for the Birmingham copy).
3. VROC, next-gen-nn and Wodzinski methods are now documented well enough to compare, but **hardware remains unknown** except next-gen-nn's A6000 for LUMIR.
4. The 2026 design document gives the training-set sizes for PSMAReg (131 + 33 + 214) that we can use to plan experiments, and reveals that **Learn2Breath's public repo differs substantially from the plan** – a point to raise with the teacher/organisers.
5. Still **not available** to us: the 2022 Task 3 per-team results, the LNCS 2020/2021/2025 chapters, all Learn2Breath participant papers, hardware for most teams.
