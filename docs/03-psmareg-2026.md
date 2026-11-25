# 3. PSMAReg (Learn2Reg 2026, Task 1)

Back to [README](../README.md) · Previous: [history](02-learn2reg-history.md) · Next: [Learn2Breath](04-learn2breath-2026.md)

*Compiled 2026-11-25 from the organiser repo and participant papers. The challenge website itself (learn2reg.grand-challenge.org) could not be read (HTTP 403).*

## Task
Longitudinal whole-body **PSMA PET/CT** of prostate-cancer patients. Warp the **follow-up** (moving) scan onto the **baseline** (fixed) scan so organs align **while the lesion burden measured on PET is preserved** (registration must not shrink/grow tumours). Organiser: Junyu Chen (JHU), run with SNMMI. Venue: MICCAI 2026. Hosted on Codabench ([competition page](https://www.codabench.org/competitions/15724/)).

## Data
- Train/val: autoPET-III PSMA cohort (LMU Munich): 378 patients, 166 with longitudinal studies (202 training pairs in the winner's paper; other teams report 146 paired patients / 299 pairs – splits differ).
- Common grid 2.7344×2.7344×3.27 mm, 192×192×288 voxels; TotalSegmentator organ labels (117 classes), expert lesion masks. No landmarks.
- Test (hidden): independent JHU cohort, 85 patients → 80 kept (5 excluded) = 160 pairs (both directions). Some READMEs say "~200 pairs" – inconsistent. The official design document (April 2026, [09 §4](09-local-pdf-sources.md)) states a third figure: **131 sequential cases = 262 scans from 131 JHU patients**, and gives the training/validation sizes: 131 + 33 sequential cases (from 164 autoPET patients) + 214 single-time-point patients (training only).
- Public source dataset: PSMA-PET-CT-Lesions on TCIA, DOI [10.7937/r7ep-3x37](https://doi.org/10.7937/r7ep-3x37); autoPET-III site: https://autopet-iii.grand-challenge.org/
- File naming: `PSMARegPSMA_XXXX_0000_00.nii.gz` (fixed CT), `_0001_00` (fixed PET), `_0000_01` (moving CT), `_0001_01` (moving PET). Output `disp_<subject>_00_<subject>_01.nii.gz`, float32 `(3,X,Y,Z)`, voxel units, mapping moving→fixed.

## Metrics and ranking
Seven metrics, each averaged over both directions per patient:
- Accuracy: CT organ DSC (mean of TotalSegmentator and VISTA3D labels), CT HD95, PET organ DSC, PET HD95 (13 physiological-uptake groups).
- Biomarker: |ΔMTV| and |ΔTLG| of warped lesion masks.
- Regularity: %NDV inside the body (changes < 0.005% treated as equal).

Ranking: one-sided Wilcoxon per ordered pair, Holm-adjusted over 240 comparisons → score = (methods beaten + 1)/16; accuracy = mean of 4, biomarker = mean of MTV/TLG; **final = 100 · acc^0.4 · bio^0.4 · reg^0.2**; biomarker and regularity capped by accuracy; **gate**: must significantly beat the ConvexAdam baseline on ≥2 of 4 accuracy metrics or biomarker/regularity set to 1/16; 1,000 bootstrap resamples for rank CIs.

## Test-phase leaderboard (organiser `ranking_table.csv`, released 2026-10-09)
| # | Team | Score | CT DSC | CT HD95 | PET DSC | MTV % | TLG % | %NDV | Public work |
|---|---|---|---|---|---|---|---|---|---|
| 1 | neeldey | 71.4 | 0.830 | 4.6 | 0.610 | 1.78 | 1.39 | 0.0008 | paper + code |
| 2 | MIAgent (heyufan1995) | 37.3 | 0.832 | 4.9 | 0.628 | 5.37 | 5.35 | 0.0032 | – |
| 3 | tinymilky | 35.6 | 0.832 | 4.6 | 0.598 | 3.41 | 3.24 | 0.0009 | – |
| 4 | shishuyue | 33.4 | 0.816 | 5.6 | 0.598 | 4.02 | 3.46 | 0.0273 | paper + code (AdaptReg) |
| 5 | koegl | 31.2 | 0.813 | 5.9 | 0.591 | 3.52 | 4.21 | 0.0180 | paper + code + Docker |
| 6 | lukasf98 | 28.1 | 0.782 | 5.0 | 0.584 | 1.97 | 1.98 | 0.0010 | – |
| 7 | abakei | 26.9 | 0.822 | 5.0 | 0.607 | 6.54 | 7.99 | 0.0085 | – |
| 8 | mbeguin | 26.6 | 0.805 | 5.7 | 0.589 | 3.15 | 3.42 | 0.0055 | code |
| 9 | jbgeb | 25.9 | 0.790 | 5.7 | 0.603 | 3.37 | 3.97 | 0.0000 | – |
| 10 | adidukre | 25.8 | 0.793 | 5.1 | 0.597 | 4.61 | 5.47 | 0.0038 | – |
| 11 | longlai0000 | 25.0 | 0.788 | 6.6 | 0.596 | 1.26 | 1.53 | 0.0016 | – |
| 12 | bailiangj | 19.9 | 0.789 | 5.6 | 0.604 | 5.03 | 6.71 | 0.0012 | – |
| 13 | housheng | 18.1 | 0.838 | 4.8 | 0.604 | 6.62 | 6.49 | 0.1355 | – |
| 14 | dutchmasters | 13.1 | 0.775 | 5.4 | 0.595 | 7.75 | 10.73 | 0.0633 | – |
| 15 | royxue07 | 8.2 | 0.694 | 6.2 | 0.584 | 7.01 | 9.26 | 0.0369 | failed gate |
| 16 | kavehsfv | 6.2 | 0.638 | 7.3 | 0.563 | 5.44 | 4.98 | 0.0000 | failed gate |

Only rank 1 is statistically certain; ranks 3-13 overlap in the bootstrap. MTV/TLG are medians; others means.

**Organiser baselines** (not ranked): ConvexAdam 0.735 / HD95 6.4 / MTV 2.76 / NDV 0; TransMorph+IO 0.800 / MTV 9.74 / NDV 0.0703; TransMorph 0.784 / MTV 10.09 / NDV 0.1074; VoxelMorph+IO 0.774 / MTV 4.83; VoxelMorph 0.682; affine only 0.616; identity 0.207. → Learning baselines gain accuracy but destroy lesion volume.

## Participant work
### 1st – Dey & Dalca, "Registration is a Representation Problem"
[arXiv 2610.18804](https://arxiv.org/abs/2610.18804) · code [neel-dey/reps-for-reg](https://github.com/neel-dey/reps-for-reg) (MIT + Apache-2.0)
- No task-specific training. **Stage 1:** FireANTs greedy on squared LNCC over stacked CT, PET, anatomix (32-d) and MIND-SSC channels + lesion-volume loss. **Stage 2:** residual field with generalised Dice + one-sided Chamfer + region loss on TotalSegmentator organs (117 classes) + LION lesion mask + anatomix LNCC. Post-hoc FFT volume projection on lesion components; background fold repair.
- Ablation (65 train pairs, CT DSC): tuned FireANTs CT+PET 0.686 → +anatomix+MIND-SSC 0.775 → stage 2 0.812; MTV error 15.6% → 3.0% with volume projection.
- Cost: ~90 s/pair budget on H100; ~42 GB/pair on one GPU (163 s on L40S). CUDA extension needs Linux + nvcc.
- Weights not bundled: `regrep download-weights` (anatomix via HuggingFace, TotalSegmentator, LION).
- Limitation: single diffeomorphic model cannot represent articulated limb motion (suggests polyrigid bones). Authors state coding agents helped build/tune the software.

### 4th – AdaptReg (Shi, Yuan, Tian)
[arXiv 2611.25761](https://arxiv.org/abs/2611.25761) · code `github.com/shishuyue/AdaptReg` (repo not yet read)
- Freeze **uniGradICON** (4-stage U-Net cascade); add dense per-voxel **FiLM adapters** on decoder skips, conditioned on first-stage TotalSegmentator features (CT only; PET unused).
- Loss `4·Dice + 0.1·GradICON-IC + 6·lesion-volume (det J − 1)²` with a *detached* lesion mask and warm-ups. 500 epochs, 4×RTX 4090, ~34 h, native 288×192×192; ANTs rigid pre-registration at inference.
- Val (20 pairs): DSC 0.7585 vs 0.7089 for uniGradICON + 50-step IO; MTV error 1.68% vs 5.77%. Test: CT DSC 0.816, MTV 4.02, TLG 3.46, **NDV 0.0273 (12× worse than validation)**.
- Weak points per the paper: single run, no ablation of the FiLM modulation itself, 175³ ablation only 150 epochs vs 500.

### 5th – koegl, "PET Quantification-Preserving Registration"
[arXiv 2610.21451](https://arxiv.org/abs/2610.21451) · code [koegl/psmareg](https://github.com/koegl/psmareg) (MIT) · Docker `ghcr.io/koegl/psmareg:v1.0.0`
- ANTs affine → 3-level **LapIRN** SVF (inputs: fixed CT/PET + moving CT/PET) → test-time **instance optimisation** of a residual SVF scored by DSC/HD95/MTV/TLG.
- Losses: LNCC (CT) + organ Dice + MTV, lesion-Jacobian, TLG, bone rigidity (Kabsch on 61 bones), smoothness, differentiable NDV. Model selection with a 0.4/0.4/0.2 composite.
- Training 60k/60k/120k steps on one H100 (2 d 6 h). Inference ~21 s/pair on RTX A6000 without IO. Weights are GitHub release assets (`psmareg_registration.pth` 3.6 MB; lesion nnU-Net 219 MB). Includes `train.py`, `inference.py`, `evaluate.py`, `split.json`.
- Own surrogate-label validation (20 cases): DSC 76.5% (no IO) → 81.0% (90 s IO, container) → 88.3% (unlimited). Shows how much the time limit costs.

### 8th – mbeguin
Code [MarinaBeguin/psmareg](https://github.com/MarinaBeguin/psmareg) (no LICENSE file → reuse rights unknown). Diffeomorphic CT+PET cascade; four-stage curriculum (synthetic-deformation pretraining A/B/C, then fine-tuning on real pairs); checkpoint picked on PET biomarker error. Losses not described in the README. No weights/Docker. Torch 2.8.0 + cu126. Paper: ResearchGate link in README (unopened).

### Related (not a challenge entry)
[CT-guided spatially-varying regularisation for whole-body PET registration, arXiv 2604.22905](https://arxiv.org/abs/2604.22905) – FDG→PSMA on a private cohort; code `XiangcenWu/psma_gen` (not opened). Gains inconsistent over the regulariser grid.

### Not found
No write-ups for teams 2, 3, 6, 7, 9-16.

## Official materials
Repo: https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA (MIT badge)
- `convexadam_psmareg_baseline/` – batch baseline (needs [MIR](https://github.com/junyuchen245/MIR), Python 3.8)
- `Test_Phase_Docker_Example/` – Docker template (base `anibali/pytorch:2.0.1-cuda11.8-ubuntu22.04`, `--network=none`, 60 GB RAM, `--gpus device=0`, ENTRYPOINT, five positional args: fixed CT, fixed PET, moving CT, moving PET, output)
- `psmareg_scoring_program/` – `scoring.py`, `utils.py`, `digital_diffeomorphism.py`, `surface_distance/`
- `PSMAReg_TestPhase_Results/` – README, `ranking_table.csv`, figures

Baseline commands:
```
python3.8 estimate_displacements.py --reference-dir <data> --output-dir ./outputs/ants_affine_convexadam --mir-src <MIR/src> --stage affine-convex --ants-transform Affine --affine-field-transform fwd --downsample-factor 2 --convex-grid-sp 4 --convex-niter 80 --convex-smooth 3 --dtype float32 --overwrite
python3.8 zip_submission.py --prediction-dir ./outputs/ants_affine_convexadam/predictions --zip-path ./outputs/ants_affine_convexadam/predictions.zip
python3.8 validate_submission.py --zip-path ./outputs/ants_affine_convexadam/predictions.zip --dataset-json <data>/PSMAReg_dataset.json
```

### Gotchas found in the official materials
1. Public `scoring.py` upsamples submitted fields ×2 (expects half resolution) while the Docker README requires full resolution; two baseline submissions had a factor-2 bug fixed by organisers → check expected shape before scoring.
2. `scoring.py` implements only 5 of the 7 test metrics (no PET organ DSC/HD95, no VISTA3D scores) → validation bundle, not the full test pipeline.
3. Its NDV body mask is crude (any voxel above the minimum).
4. Test-set size stated as ~200 and 160 pairs; required paper length stated differently across READMEs.

## Open questions
- Exact data download route for the training set (not in the repos; see Codabench / grand-challenge).
- Whether post-challenge Codabench submissions are still possible (needed for official scores of our own runs).
- Whether teams 2, 3, 6, 7, 9-16 will publish.
