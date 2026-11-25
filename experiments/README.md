# Experiments

Our own runs. Back to [main README](../README.md) · planned experiments in [docs/07-research-directions.md](../docs/07-research-directions.md).

Each experiment lives in `experiments/NNN-short-name/` (e.g. `001-convexadam-baseline-psmareg/`) with a `README.md` following this template, plus configs and scripts. Raw data, weights and large outputs stay out of git (store paths in the README instead); small result tables (CSV/JSON) can be committed.

```markdown
# NNN – short name
- **Question / claim being checked**:
- **Task**: PSMAReg | Learn2Breath
- **Implementation**: (link to implementations/<name>, commit hash)
- **Data**: split used, protocol (official validation / surrogate labels / ...)
- **Environment**: GPU memory used, Python/torch/CUDA versions, runtime per pair
- **Commands**:
- **Results**: table; compare with the published number and cite its source
- **Conclusion / caveats**:
```

Index
| ID | Name | Status |
|---|---|---|
| – | (none yet) | – |
