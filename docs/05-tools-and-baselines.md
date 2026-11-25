# 5. Tools, baselines and implementations

Back to [README](../README.md) · Previous: [Learn2Breath](04-learn2breath-2026.md) · Next: [our environment](06-environment-and-constraints.md)

*Read from the repos' main pages on 2026-11-25; license/requirement fields are as stated there.*

## Building blocks used by the 2026 entries
| Tool | What | Link | License | Notes |
|---|---|---|---|---|
| anatomix | 3D general-purpose feature extractor (pretrained U-Net 6 M params; ViT variant); ICLR 2025, [arXiv 2411.02372](https://arxiv.org/abs/2411.02372) | https://github.com/neel-dey/anatomix | MIT | Python 3.11; `install.sh` picks cu126/cu130/cpu; weights via HuggingFace `load_from_hf("anatomix")` |
| FireANTs | GPU diffeomorphic registration, Nature Comms 2024 (Jena, Chaudhari, Gee) | https://github.com/rohitrango/FireANTs | Apache-2.0 | fused CUDA ops built separately; the winner uses a fork `neel-dey/FireANTs` |
| ConvexAdam | convex discrete matching + Adam instance optimisation; IEEE TMI 2024; [arXiv 2112.03053](https://arxiv.org/abs/2112.03053) (L2R 2021) | https://github.com/multimodallearning/convexAdam | Apache-2.0 | `pip install convexAdam`; no weights; MIND-SSC or nnU-Net features |
| MIR | Junyu Chen's library used by organiser baselines | https://github.com/junyuchen245/MIR | not checked | needed for PSMAReg/L2B baselines |
| uniGradICON | registration foundation model, MICCAI 2024, [arXiv 2403.05780](https://arxiv.org/abs/2403.05780) | https://github.com/uncbiag/uniGradICON | Apache-2.0 | `pip install unigradicon`; weights auto-download |
| SynthMorph / VoxelMorph | contrast-agnostic learned registration | https://github.com/voxelmorph/voxelmorph | Apache-2.0 | FreeSurfer needed for the affine step |
| TotalSegmentator | 117-class CT organ labels (all top PSMAReg teams) | https://github.com/wasserth/TotalSegmentator | Apache-2.0 (some tasks need a licence) | Windows/CPU/GPU; weights auto-download |
| LION | PET lesion segmentation (FDG/PSMA) | https://github.com/ENHANCE-PET/LION | not checked | cited by the winner; repo not opened |
| LapIRN | Laplacian-pyramid registration (basis of koegl) | https://github.com/cwmok/Conditional_LapIRN | – | – |
| ANTs / ANTsPy | affine pre-registration in all official baselines | – | – | antspyx 0.6.3 in koegl |
| NDV reference | Liu et al., "On finite difference Jacobian computation in deformable image registration", IJCV 2024 | – | – | metric definition |

## Challenge-specific code
| Item | Task | Link | Status |
|---|---|---|---|
| Official PSMAReg repo (baseline, Docker, scorer, results) | PSMAReg | https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA | read |
| Official Learn2Breath repo (baseline, Docker, results) | L2B | https://github.com/MFaizyabAli/Learn2Reg26_L2B | read |
| reps-for-reg (1st PSMAReg) | PSMAReg | https://github.com/neel-dey/reps-for-reg | read (landing page + paper) |
| koegl/psmareg (5th, Docker + weights) | PSMAReg | https://github.com/koegl/psmareg | read (README) |
| AdaptReg (4th) | PSMAReg | https://github.com/shishuyue/AdaptReg | **not yet read** |
| MarinaBeguin/psmareg (8th) | PSMAReg | https://github.com/MarinaBeguin/psmareg | read (README only) |
| XiangcenWu/psma_gen (related) | FDG→PSMA PET | https://github.com/XiangcenWu/psma_gen | **not yet read** |

## Historic implementations (2021 team list + later)
| Team | Repo | Result |
|---|---|---|
| ConvexAdam 🥇🥇🥈🥈🥉🥉 | https://github.com/multimodallearning/convexAdam | 1st overall 2021 |
| CorrField 🥇🥇🥈 | https://grand-challenge.org/algorithms/corrfield/ | 4th overall; best on CuRIOUS, Lung |
| LapIRN 🥇🥇🥈🥉 | https://github.com/cwmok/Conditional_LapIRN | 2nd overall; best on Hippocampus, OASIS |
| PDD-Net 🥈 | https://github.com/multimodallearning/pdd_net | baseline |
| NiftyReg | https://github.com/KCL-BMEIS/niftyreg | baseline; beat all participants on ReMIND2Reg 2024 |
| Estienne 🥉 | https://github.com/TheoEst/abdominal_registration | near top on CT-CT, Hippocampus |
| Bailiang | https://github.com/BailiangJ/learn2reg2021_task3 | OASIS task |
| Gunnarsson | https://github.com/ngunnar/learning-a-deformable-registration-pyramid | one shared network for several tasks → worse |
| Imperial (iSTN) | https://github.com/biomedia-mira/istn | invertible spatial transformer |
| Multi-brain | https://github.com/WTCN-computational-anatomy-group/mb | generative model |
| Winter | https://github.com/WinterPan2017/ADLReg | – |
| SITReg (LUMIR 2024 winner) | https://github.com/honkamj/SITReg · [paper arXiv 2303.10211](https://arxiv.org/abs/2303.10211) | symmetric, inverse-consistent, topology-preserving |
| MCPO (ReMIND2Reg 2025 winner) | https://github.com/wjiazheng/MCPO | ConvexAdam/MCBO-based, optimisation only |
| LUMIR25 baselines | https://github.com/JHU-MedImage-Reg/LUMIR25_L2R25 · https://github.com/JHU-MedImage-Reg/LUMIR_L2R | – |
| Organisers' registration survey list | https://github.com/JHU-MedImage-Reg/MedImgReg_Survey | reading list |

## Where 2026 reproduction stands
See [06-environment-and-constraints.md](06-environment-and-constraints.md) for what our machine can actually run, and [07-research-directions.md](07-research-directions.md) for planned experiments.
