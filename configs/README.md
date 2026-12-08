# Run configs

One TOML per run, hand-written for tuning. Reserved keys:

- `model`: model directory under `experiments/`, e.g. `transformer`
- `slug`: short hypothesis label, lowercase and hyphenated
- `description`: free text

Every other key maps to a field of `RunCfg` in
`src/perf_pred/training/train.py`. Unknown keys fail before training starts.

```bash
# see where a config will write without running it
uv run python -m perf_pred.config path --config configs/transformer/end2end.toml

# train
uv run python -m perf_pred.training.train --config configs/transformer/end2end.toml
```

The run writes `experiments/<model>/<stamp>-<slug>/`:

- `config.json`: resolved hyperparameters (frozen copy)
- `run.json`: git sha, branch, dirty flag, command, config hash (auto-detected)
- `checkpoints/`, `tb/`, `report.json`, `report.md`

To freeze a code state for a group meeting, tag the commit
(`git tag -a exp/<model>-<date>`); the run's `run.json` already records the sha.
