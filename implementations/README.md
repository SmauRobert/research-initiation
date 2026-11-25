# Implementations

External or adapted code we use. Back to [main README](../README.md) · candidates in [docs/05-tools-and-baselines.md](../docs/05-tools-and-baselines.md) · hardware limits in [docs/06](../docs/06-environment-and-constraints.md).

Rules
- One folder per method: `implementations/<name>/`. Prefer a git submodule or a documented clone over copied code.
- Each folder gets a `README.md` with: upstream URL, commit hash, license, what we changed, how to set up its own environment (Python/torch/CUDA versions differ per project), and the expected memory use.
- Never commit datasets, model weights, or large outputs (see `.gitignore`).

Planned (none cloned yet)
| Folder | Upstream | Purpose |
|---|---|---|
| `convexadam-baseline/` | JHU-MedImage-Reg/Learn2Reg26_PSMA and Learn2Reg26_L2B baseline dirs | first reproduction (both tasks) |
| `koegl-psmareg/` | https://github.com/koegl/psmareg | inference with public weights |
| `reps-for-reg/` | https://github.com/neel-dey/reps-for-reg | winner pipeline, partial reproduction |
| `adaptreg/` | https://github.com/shishuyue/AdaptReg | after reading the repo |
