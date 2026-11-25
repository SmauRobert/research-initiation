# 1. Medical image registration – primer

Back to [README](../README.md) · Next: [Learn2Reg history](02-learn2reg-history.md)

## What registration is
Given two images of the same kind of object, find a spatial transformation that moves the **moving** image `M` so it lines up with the **fixed** image `F`: `M∘φ ≈ F`.
Needed because patients move and breathe, tumours grow or shrink, different patients have different anatomy, and different scanners show the same organ differently.

## Transformation types
| Type | Freedom | Typical use |
|---|---|---|
| Rigid | rotation + translation | first coarse alignment |
| Affine | + scaling, shear | pre-alignment before deformable step |
| Deformable | one displacement vector per voxel | what Learn2Reg is about |

The output of deformable registration is a **displacement field** `(3, X, Y, Z)`: for each voxel, where it moves to. Fields are stored in voxel units on the fixed grid in the 2026 challenges.

## What a good result needs
- **Accurate** – organs/landmarks line up (Dice, HD95, TRE).
- **Regular** – smooth, no folding. A negative Jacobian determinant means tissue folds onto itself (non-physical). Fields without folds are *diffeomorphic*. Measured by SDlogJ or %NDV (non-diffeomorphic volume).
- **Fast** enough for use (seconds, ideally).
- **Robust** – no catastrophic failures (worst-30% metrics: DSC30, TRE30).
- (2026) **Biomarker-preserving** – e.g. lesion volume (MTV) and uptake (TLG) must not change when warping a PET/CT.

Accuracy alone is meaningless: a wild field can match images perfectly. Every method balances `similarity` against `regularity`.

## The shared objective
```
min_φ   S(F, M∘φ)  +  λ · R(φ)
```
- `S`: NCC / LNCC / MSE (same modality); mutual information, MIND-SSC, NGF (different modalities); optionally a Dice loss on label maps (weak supervision).
- `R`: diffusion / gradient penalty, bending energy, or diffeomorphic parametrisation (stationary velocity field + scaling-and-squaring).
- Extra terms in newer work: inverse consistency (GradICON), NDV / Jacobian penalties, lesion-volume loss, bone-rigidity loss.

## Method families
### Classical (optimise per image pair, no training)
| Method | Idea |
|---|---|
| NiftyReg | B-spline free-form deformation + bending energy |
| ANTs SyN / Greedy / FireANTs | symmetric diffeomorphic velocity fields; FireANTs = GPU version |
| deedsBCV | discrete optimisation on coarse grid, self-similarity features |
| corrField | sparse keypoint correspondences + graph regularisation |

Robust, no data needed, but historically slow (minutes per pair on CPU).

### Deep learning (train once, predict in one forward pass)
| Method | Idea |
|---|---|
| VoxelMorph | U-Net predicts the field; similarity + smoothness loss; the standard baseline |
| LapIRN | Laplacian-pyramid cascade, diffeomorphic (velocity-field) |
| TransMorph | transformer encoder |
| SITReg | symmetric, inverse-consistent, topology-preserving *by construction* (LUMIR 2024 winner) |
| uniGradICON, SynthMorph | pretrained "foundation" registration models |

Training variants: unsupervised (images only), weakly supervised (+ label Dice), or large-scale unsupervised (LUMIR).

### Hybrid (what usually wins)
- **ConvexAdam**: features → convex discrete matching for a coarse displacement → Adam-based **instance optimisation** on that pair. Seconds on GPU; won Learn2Reg 2021.
- **Instance optimisation (IO)**: fine-tune the field (or network) per test pair by gradient descent. Improves accuracy; costs time. Used by many top entries.
- 2026 PSMAReg winner: pretrained feature extractor (anatomix) + segmentations + FireANTs optimiser – same pattern, no task-specific training.

## Metric cheat-sheet
| Metric | Meaning |
|---|---|
| DSC | overlap of warped moving labels vs fixed labels |
| HD95 | 95th-percentile surface distance (mm) |
| TRE | mean landmark distance (mm) |
| DSC30 / TRE30 | 30th-percentile (worst) cases = robustness |
| SDlogJ | std of log Jacobian determinant – irregularity |
| %NDV | fraction of volume with folding (Liu et al., IJCV 2024) |
| MTV / TLG error | % change of lesion volume / lesion glycolysis after warping (PSMAReg) |
| Lobe DSC, fissure ASD/HD95, costophrenic ASD/HD95 | Learn2Breath metrics |

Next: how the challenge uses these → [02-learn2reg-history.md](02-learn2reg-history.md).
