# 7. Research directions, open questions and plan

Back to [README](../README.md) · Previous: [environment](06-environment-and-constraints.md)

*Directions are our proposals, not published findings. They are filtered by the hardware limits in [06](06-environment-and-constraints.md) (16 GB VRAM, 32 GB RAM, 130 GB disk).*

## A. Validate prior results (what we can realistically check)
| # | Experiment | Task | Why | Needs |
|---|---|---|---|---|
| V1 | Run the official ANTs affine + ConvexAdam-MIND baseline on validation data; compute metrics with the official scorer; compare with the organisers' published baseline numbers | PSMAReg, L2B | cheapest end-to-end check of data → field → score pipeline | data access, MIR, ANTsPy |
| V2 | koegl pretrained weights: inference without IO on validation pairs; compare with their reported surrogate-label numbers (DSC 76.5%, MTV 3.22%) and the leaderboard | PSMAReg | public weights + Docker, 21 s/pair on 24 GB | memory check on 16 GB |
| V3 | Measure how accuracy scales with instance-optimisation time (koegl: 76.5% → 81.0% → 88.3%) | PSMAReg | quantifies the time-limit penalty | V2 |
| V4 | Check the ×2 field-resolution handling in `scoring.py` against the Docker README | PSMAReg | known inconsistency in official materials | scorer |
| V5 | Re-implement the Learn2Breath metrics (lobe Dice, fissure ASD/HD95, costophrenic, NDV) if the evaluation code is not public | L2B | needed for any validation | lung/lobe labels |
| V6 | Anatomix + MIND-SSC stage-1 alignment alone (winner's first stage) on a few pairs; compare with the ablation (CT DSC 0.686 → 0.775) | PSMAReg | the biggest single gain in the winner's ablation | anatomix + FireANTs (Linux/WSL); memory chunking |

## B. Possible improvements (cheap, training-light)
1. **Features for ConvexAdam**: replace MIND-SSC by anatomix features in the organiser baseline. Gain measurable without any training.
2. **Lesion-volume preservation as post-processing**: apply the winner's volume-projection idea (or a simpler per-lesion Jacobian correction) to *any* field, e.g. TransMorph+IO outputs with MTV errors of ~10%. Test the accuracy cost.
3. **Regularity at test time**: AdaptReg's NDV rose 12× from validation to test; koegl's container also had NDV 0.018. Evaluate whether a cheap fold-repair or smoothing step lowers NDV without hurting DSC.
4. **Instance-optimisation schedules**: learned or cheap warm-starts to reach the high-IO accuracy within the time limit.
5. **PET information**: AdaptReg ignores PET; the winner uses it. Quantify the PET contribution in one controlled setup.
6. **Learn2Breath**: no public participant code exists. A ConvexAdam variant with lung-aware features/mask and a volume-change-aware regulariser, scored with a re-implemented metric set, would be novel *and* cheap.

## C. Questions for the teacher
- Is access to a larger GPU / cluster possible for the heavy items (winner needs ~42 GB; koegl/AdaptReg training days on H100/4090s)?
- Which task should we focus on: PSMAReg (more public code, 4 papers) or Learn2Breath (no public code, easier compute)?
- Paper expectations: the organisers require an LNCS paper via OpenReview (≥ 4 or ≥ 6 pages – the repos disagree); is submitting to the challenge track relevant for us?
- Deliverable format: reproduction report vs. small new method vs. survey.

## D. Open items on the information side
- Data download route for PSMAReg train/val and for NLST (Learn2Breath) – unclear from repos.
- Whether post-challenge Codabench submissions are open (needed for official scores of our runs).
- Unread resources: AdaptReg repo, mbeguin source, `psma_gen` repo, Learn2Breath `ranking_table.csv`, Zenodo PDF 19713712 (text extraction failed). *(The four 2024 workshop PDFs and four more local PDFs were read on 2026-11-25: [09](09-local-pdf-sources.md).)*
- New open questions from the 2026 design document: true PSMAReg test size (131 vs 160 vs ~200 pairs); whether the Learn2Breath plan (COPDGene training, PRAUC metric, runtime) or the repo (NLST, ASD/HD95) is authoritative; whether the PSMAReg "open call" still accepts late submissions.
- Missing write-ups for PSMAReg ranks 2, 3, 6, 7, 9-16 and all Learn2Breath teams – re-check arXiv/GitHub in a few weeks.
- The challenge website (403) – open it manually and compare against [03](03-psmareg-2026.md) and [04](04-learn2breath-2026.md).

## E. Suggested order of work
1. Clarify data access and compute with the teacher.
2. Set up WSL2 env + PyTorch (Blackwell-compatible) + ANTsPy + MIR; verify with a CUDA test.
3. V1 (baseline), then V4/V5 (scorer correctness), then V2/V3.
4. Choose one improvement from B and run a controlled ablation (log in `experiments/`).
5. Write up (paper source in `paper/`).
