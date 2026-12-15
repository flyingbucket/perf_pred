# Run configs

One TOML per run, hand-written for tuning. Top-level keys:

- `model`: model family, e.g. `transformer` or `cnn-film`
- `pipeline`: training strategy for that model, e.g. `staged_cv` or `single_loop`
- `slug`: short hypothesis label, lowercase and hyphenated
- `description`: free text

The remaining blocks:

- `[params]`: hyperparameters, mapped onto `RunCfg` in
  `src/perf_pred/config/run_cfg.py`. Unknown keys fail before training starts.
- `[data]`: `DataCfg`. It owns `machines`, `channels`, `bins` and
  `max_missing_frac`; `bins` is the only source of the spec/hybrid/probe
  widths. Set `probe_names = ["chase_dram", "tt_chained"]` to load only
  those probe programs, omit the key to load all probes, or use `[]` for
  an empty probe library.
- `[pairing]`: `PairingCfg`. An inline array of `{ src, dst }` tables picks
  machine directions for pipelines that use a single pair list.
- `[pipelines.<name>]`: the config table of the selected pipeline. Its name
  must match the top-level `pipeline`.

Declared `(model, pipeline)` pairs:

| model | pipelines |
|---|---|
| `transformer` | `staged_cv`, `cross_machine`, `mixed_pretrain` |
| `cnn-film` | `staged_cv` (default), `single_loop` |
| `resnet-film` | `staged_cv` (default), `cross_machine` |

A model rejects any pipeline outside its allowed set before training starts.

For `cross_machine`, write the directed `{ src, dst }` entries in
`pretrain_pairs`, optional `finetune_pairs`, and `test_pairs` under
`[pipelines.cross_machine]`. The lists inherit the match settings in
`[pairing]`. A direction can appear in both training stages with the same
match settings. Test directions must be separate from both training stages.
Every listed direction must yield samples. Hardware normalization uses the
machines in the two training stages.

ResNet-FiLM passes both program frequencies to the static projection.
Its ranker encodes only the destination's probe library, with one token per
probe name and recorded frequency. It uses the lowest phase at each frequency
and learns attention over the available frequency tokens.

```bash
# train
.venv/bin/python -m perf_pred.training.train --config configs/transformer/end2end.toml

# one-epoch smoke run into a scratch directory
.venv/bin/python -m perf_pred.training.train \
    --config configs/transformer/end2end.toml --epochs 1 --run-root /tmp/smoke
```

The run writes `experiments/<model>/<stamp>-<slug>/`:

- `metrics.csv`: one row per pair per metric, with machine and frequency fields
- `history.csv`: one row per stage per epoch, with train and validation loss
- `checkpoints/`: one `.pt` per trained variant and fold
- `config.json`, `run.json`: resolved hyperparameters and provenance

Reports are CSV only; no Markdown or JSON metric reports are written.

To freeze a code state for a group meeting, tag the commit
(`git tag -a exp/<model>-<date>`); the run's `run.json` already records the sha.
