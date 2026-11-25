# 6. Our environment and what it limits

Back to [README](../README.md) · Previous: [tools](05-tools-and-baselines.md) · Next: [research directions](07-research-directions.md)

## The machine (inspected 2026-11-25)
| Component | Value |
|---|---|
| CPU | AMD Ryzen 5 5600X, 6 cores / 12 threads |
| RAM | 31.9 GB |
| GPU | NVIDIA GeForce RTX 5060 Ti, **16 GB dedicated VRAM** (+ ~16 GB "shared" = system RAM, see below), driver 610.88 |
| Disk | C: 130.5 GB free of ~953 GB |
| OS | Windows 11; **WSL2 with Arch Linux** installed |
| Software seen | Python 3.13.12; `nvidia-smi` works; **no `nvcc`** on Windows PATH |

Facts I could not check: CUDA toolkit inside WSL, conda/uv availability, GPU compute capability confirmation (RTX 50-series = Blackwell, sm_120).

## What this implies
- **Blackwell GPU → recent PyTorch builds only.** Use CUDA 12.8+/13 wheels. The `anatomix` installer auto-detects cu126 vs cu130; cu126-only builds may not include sm_120 kernels. Anything pinned to old PyTorch/CUDA (e.g. mbeguin: torch 2.8.0+cu126; official baseline Docker image on CUDA 11.8) needs checking before relying on it. *(unverified – test with a tiny CUDA script first)*
- **"Shared" GPU memory is system RAM.** Spilling CUDA allocations into it is very slow and, in WSL/Docker, often unavailable. Treat **16 GB** as the real limit.
- **CUDA extensions (FireANTs fused ops, reps-for-reg) need Linux + nvcc** → use the WSL2 distro and install a CUDA toolkit there. Disk (130 GB free) must also hold datasets, weights (TotalSegmentator, anatomix, LION) and conda envs.
- **Python versions differ per project**: official ConvexAdam baseline recommends 3.8, koegl 3.11, reps-for-reg 3.10-3.13, FireANTs 3.9. Use one isolated env per implementation (conda/uv/venv); do not install into the global 3.13.
- **Docker Desktop** appears to be installed (its folder is on PATH); GPU passthrough to containers is not verified.

## Feasibility matrix for our hardware (16 GB VRAM, 32 GB RAM)
| Candidate | Memory/compute need (as published) | Verdict |
|---|---|---|
| Organiser ConvexAdam baseline (PSMAReg, L2B) | runs at half resolution (96×96×144 for PSMA), ~15 s/pair on H100 | **Feasible** – first reproduction target for both tasks |
| koegl inference without IO | README: ≥ 24 GB VRAM recommended, ~21 s/pair on A6000 | **Probably feasible with care**, maybe at reduced batch/precision; unverified on 16 GB |
| koegl inference with 90 s IO | same + IO memory | Uncertain |
| koegl training (3 LapIRN levels) | 2 d 6 h on H100 80 GB | **Not feasible as published**; a short fine-tune of a single level is a possible reduced experiment |
| AdaptReg inference | native shape fits training in 24 GB with activation checkpointing; weights availability unknown (repo unread) | Possibly feasible for inference |
| AdaptReg training | 4× RTX 4090, 34 h | **Not feasible** |
| reps-for-reg (winner) | ~42 GB peak on one GPU per pair; chunk flags (`--chunk-stage1/2`) and multi-GPU modes exist | **Does not fit as-is**; only possible if chunking brings peak < ~14 GB (unknown) – worth a short test; otherwise reproduce *parts* (stage 1 feature alignment, anatomix features) |
| mbeguin training | stages A/B/C + fine-tune, no weights | Not feasible as published |
| uniGradICON / SynthMorph inference | pretrained, modest memory | Feasible |
| anatomix feature extraction | 128³ windows, FP16 | Feasible |
| TotalSegmentator (fast mode, 3 mm) | runs on 16 GB GPU or CPU | Feasible |
| LION lesion segmentation | not checked | Likely feasible |

## Consequences for the research plan
1. We are **limited in reproducing published results** exactly. Prioritise: (a) organiser baselines, (b) inference-only runs of public weights, (c) partial/ablated versions of expensive pipelines.
2. Validation of prior claims should rely on **organiser-provided validation sets** and published test-set numbers, using the official scorer (mind the ×2 resolution issue in [03](03-psmareg-2026.md)).
3. Improvements should target **cheap, training-light ideas** (feature choice, regulariser weights, instance-optimisation schedules, post-processing) instead of large-scale retraining. See [07-research-directions.md](07-research-directions.md).
4. When asking the teacher, check whether faculty GPU/cluster access exists for the heavy items.
