# Run configs

One TOML per run, hand-written for tuning. Reserved keys:

- `model`: model family, e.g. `transformer` or `cnn-film`
- `pipeline`: training strategy for that model, e.g. `staged_cv` or `single_loop`
- `slug`: short hypothesis label, lowercase and hyphenated
- `description`: free text

Every other key maps to a field of `RunCfg` in
`src/perf_pred/training/run_config.py`. Unknown keys fail before training starts.

Declared `(model, pipeline)` pairs:

| model | pipelines |
|---|---|
| `transformer` | `staged_cv` |
| `cnn-film` | `staged_cv` (default), `single_loop` |

Both end-to-end configs select `staged_cv`, so their folds and metrics are
directly comparable; only the network architecture differs.  `single_loop`
stays registered as the CNN's original early-stop strategy.

A model rejects any pipeline outside its allowed set at config load.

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
