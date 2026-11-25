# 4. Learn2Breath (Learn2Reg 2026, Task 2)

Back to [README](../README.md) · Previous: [PSMAReg](03-psmareg-2026.md) · Next: [tools & baselines](05-tools-and-baselines.md)

*Compiled 2026-11-25 from the organiser repo and a Zenodo description page. The challenge website could not be read (HTTP 403). No participant papers or code were found.*

## Task
Register the **expiration** chest CT (EXP, moving; FRC) to the **inspiration** CT (INSP, fixed; TLC) of the same patient, with **large lung-volume change**, to quantify structural change in obstructive pulmonary disease (COPD). Organiser contact: Muhammad Faizyab Ali Chaudhary. Data partner: COPDGene study. Hosted on Codabench; MICCAI 2026.

## Data
- Training/validation: **NLST** subjects (counts not stated in the repo; the grand-challenge snippet mentioned 200 train / 10 val pairs – unverified). How to download is **not stated** in the repo.
- Test (hidden): COPDGene, volume change ≥ 2 L; 200 pairs per the results README (a Docker README says a 225-subject target – inconsistent).
- Geometry: 224×192×224, 1.5 mm isotropic, float32 unnormalised HU, affine diag(1.5, 1.5, 1.5, 1).
- Output: single NIfTI displacement field `(3, 224, 192, 224)`, float32, voxel units on the fixed grid, mapping moving→fixed. Submission naming `disp_<subject>.nii.gz`.

## Metrics and ranking
Six metrics in four components per subject:
- **Lobar**: mean Dice over the 5 lobes.
- **Fissure**: ASD and HD95 between fissure masks.
- **Folding**: %NDV inside the fixed lung mask (≤ 0.005% counted as zero).
- **Costophrenic**: ASD and HD95 of lung boundary restricted to the caudal 25% × lateral 40% region of each lung.
(No TRE, no volume-change metric.)

Ranking: one-sided Wilcoxon over 200 subjects, Holm-adjusted over 240 comparisons; per-metric score = (beaten + 1)/16; **final = 100 · (lobar · fissure · folding · costophrenic)^0.25**; 1,000 bootstrap resamples. Bootstrap-overlap groups: places 4-5, 9-11, 12-13.

## Test-phase leaderboard (released 2026-10-16)
| # | Team | Final | Lobe DSC | Fissure HD95 mm | %NDV | Notes |
|---|---|---|---|---|---|---|
| 1 | jbgeb_VROC | 81.1 | 0.935 | 8.9 | 0.0058 | same user as PSMAReg 9th; VROC = Madesta/Sentker (2024: Demons-style forces, NCC/NGF) – team identity inferred |
| 2 | hengjieliu96 | 78.1 | 0.944 | 13.3 | 0.0000 | |
| 3 | vjaouen_LaTIM | 71.7 | 0.955 | 12.5 | 0.1907 | best lobe DSC, high NDV |
| 4 | hemoyang1999 | 67.6 | 0.910 | 18.6 | 0.0000 | |
| 5 | UzL | 66.9 | 0.936 | 11.7 | 0.0310 | possibly University of Lübeck – guess |
| 6 | AI4Viaevum | 62.9 | 0.907 | 21.1 | 0.0001 | |
| 7 | dslee | 53.7 | 0.895 | 22.7 | 0.0510 | |
| 8 | songtaowei | 53.5 | 0.886 | 14.5 | 0.0475 | |
| 9 | aryapmenon | 39.8 | 0.831 | 29.5 | 0.0131 | tied |
| 9 | bailiangj | 39.8 | 0.838 | 29.4 | 0.0026 | tied |
| 11 | fuhao_gxxx123 | 38.5 | 0.903 | 22.9 | 2.5949 | heavy folding |
| 12 | ali_raza | 22.9 | 0.786 | 31.5 | 0.0959 | |
| 13 | zeybekoglu | 22.1 | 0.825 | 47.4 | 0.2874 | |
| 14 | innoventures | 18.8 | 0.733 | 34.5 | 0.0022 | |
| 15 | dutchmasters | 16.2 | 0.773 | 32.9 | 0.3241 | |
| 16 | nacheng | 9.5 | 0.678 | 29.1 | 7.1449 | |

No separate baseline score is listed in the results README. ASD columns and `ranking_table.csv` not read.

## Official materials
Repo: https://github.com/MFaizyabAli/Learn2Reg26_L2B (MIT badge, no LICENSE file, 4 commits)
- `convexadam_l2b_baseline/` – ANTs affine + ConvexAdam-MIND (SVF). Steps: CT window [-1000, 200] HU → [0,1], ×2 downsample, no bed removal; ANTs affine; ConvexAdam-MIND; compose; upsample.
  ```
  python3 estimate_displacements.py --reference-dir <val_dir> --output-dir ./outputs/ants_affine_convexadam --mir-src <MIR/src> --stage affine-convex --ants-transform Affine --affine-field-transform fwd --downsample-factor 2 --convex-grid-sp 4 --convex-niter 80 --convex-smooth 3 --dtype float32 --overwrite
  python3 zip_submission.py --prediction-dir ./outputs/ants_affine_convexadam/predictions --zip-path ./outputs/ants_affine_convexadam/predictions.zip
  python3 validate_submission.py --zip-path ... --dataset-json <val_dir>/Learn2Breath_dataset.json
  ```
  Needs [MIR](https://github.com/junyuchen245/MIR).
- `Test_Phase_Docker_Example/` – Docker contract: `<image> <fixed_insp> <moving_exp> <output_disp>`, ENTRYPOINT, `--network=none --gpus device=0 --memory 60g --ipc=host`, reference hardware H100 80 GB. Submission zip: image tar.gz + README.txt + validation predictions.
- `Learn2Breath_TestPhase_Results/` – README, `ranking_table.csv`, figures.
- Zenodo challenge description (CC-BY-4.0): https://zenodo.org/records/19713712 – PDF text not extractable automatically; open manually.
- Referenced but missing from repo: `COPDGene_PROCESSING.md`.

## Plan versus what shipped (official design document, April 2026)
The MICCAI design document ([09 §4](09-local-pdf-sources.md)) describes a different setup: COPDGene only (~1,000 largest-volume-change pairs; ~800 train, ~20 val, 50-100 test), 1 mm isotropic, HU clipped to ±1024, "unsupervised" (images only), fissure **PRAUC** via FissureNet, lung-mask Dice, costophrenic ASSD, folding %, and **runtime** as a metric. The repo above instead uses NLST for training, 1.5 mm grids, fissure ASD/HD95 and no runtime term. Use the repo numbers; ask the organisers which is authoritative for data access (COPDGene is application-gated; fissure/lobe labels were generated for the challenge and are not public).

## Context
- The 2021 lung task (Radboud insp/exp CT, TRE) and NLST (2022-24) are different datasets; Learn2Breath is a new COPDGene-based benchmark focused on large volume change.
- NLST 2023 top results: LapIRNv2 TRE 1.44 mm, corrField 1.64 mm ([arXiv 2509.01217](https://arxiv.org/abs/2509.01217)).
- Lung-registration references from the earlier editions are in [02-learn2reg-history.md](02-learn2reg-history.md).

## Open questions
- NLST download route and training-set size.
- Whether any team will publish (none found); worth asking organisers/forum.
- Whether the lobe/fissure/costophrenic evaluation code is public (not found in the repo).
