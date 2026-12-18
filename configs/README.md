# Run configs

One TOML per run, hand-written for tuning. Top-level keys:

- `slug`: short hypothesis label, lowercase and hyphenated
- `description`: free text

The remaining blocks:

- `[training]`: pipeline name and shared training settings such as
  `device`, `batch_size` and `lr`. Put stage-specific settings under
  `[training.<pipeline>]`.
- `[[model]]`: one complete model configuration. Each entry has a
  `variant_name`, a `backbone` table and a `ranker` table. Select entries by
  name in `training.modes`, or omit `modes` to train all entries.
  Names appear in metrics, history and checkpoint filenames. A run compares
  variants of one backbone family.
- `model.backbone`: model family in `name` and backbone hyperparameters.
  For ResNet-FiLM, `aux_loss = true` penalizes embedding cosine similarity
  above `cosine_margin` for different destination probes recorded at the
  same frequency. The loss is multiplied by `aux_coef` and applies only
  in the ResNet `ranker` mode.
- `model.ranker`: ranker settings. `mode` selects the built-in behavior such
  as `scratch`, `uniform`, or `ranker`. It defaults to `variant_name`.
  ResNet-FiLM supports `input_mode`
  values `raw`, `normalized`, `concat` and `linear`. The normalized branch
  excludes cycles and centers each channel and bin across destination probe
  programs, weighting programs equally across their available frequencies.
  `concat` appends those centered channels to the raw channels. `linear`
  applies an identity-initialized, shape-preserving 1×1 convolution.
- `[data]`: `DataCfg`. It owns `machines`, `channels`, `bins` and
  `max_missing_frac`; `bins` is the only source of the spec/hybrid/probe
  widths. Set `rate_scale` to multiply program and probe rates after cache loading.
  The default is 1. Set `probe_names = ["chase_dram", "tt_chained"]` to load only
  those probe programs, omit the key to load all probes, or use `[]` for
  an empty probe library. Set `schemes = ["spec_2017", "probe"]` to select
  those collection directories under `perfcount_root`. Omit `schemes` to
  include all registered collections.
- `[pairing]`: `PairingCfg`. An inline array of `{ src, dst }` tables picks
  machine directions for pipelines that use a single pair list.

Existing files using top-level `model`, `pipeline`, `[params]` and
`[pipelines.<name>]` remain readable, as do the earlier grouped files
with shared `[model.backbone]` and `[model.ranker]` tables.

```toml
[training]
pipeline = "cross_machine"
modes = ["uniform", "ranker-concat"]

[[model]]
variant_name = "uniform"
backbone = { name = "resnet-film", aux_loss = false }
ranker = { mode = "uniform", input_mode = "raw" }

[[model]]
variant_name = "ranker-concat"
backbone = { name = "resnet-film", aux_loss = true, aux_coef = 0.05, cosine_margin = 0.2 }
ranker = { mode = "ranker", input_mode = "concat" }
```

Declared `(model, pipeline)` pairs:

| model | pipelines |
|---|---|
| `transformer` | `staged_cv`, `cross_machine`, `mixed_pretrain` |
| `cnn-film` | `staged_cv` (default), `single_loop` |
| `resnet-film` | `staged_cv` (default), `cross_machine` |

A model rejects any pipeline outside its allowed set before training starts.

For single-stage `cross_machine` runs, set `train_pairs`, `test_pairs` and
`epochs` in `[training.cross_machine]`. For staged runs, write the directed `{ src, dst }` entries in
`pretrain_pairs`, optional `finetune_pairs`, and `test_pairs` under
`[training.cross_machine]`. The lists inherit the match settings in
`[pairing]`. A direction can appear in both training stages with the same
match settings. Optional `val_pairs` selects the checkpoint with the lowest
validation loss in the final training stage. Validation and test directions
must be disjoint from each other and from training.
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

Each distinct mode runs in a separate spawned process on the same configured
device by default. Set `mode_workers = 2` under `[training]` to limit concurrency,
or `1` to run serially. Each worker has its own dataset copy, CUDA context and
DataLoader worker budget (`num_workers`). Each mode starts from the run seed.
Folds and stages stay ordered within a mode. Use a fresh stamp for each run.

The run writes `experiments/<model>/<stamp>-<slug>/`:

- `metrics.<mode>.csv` (including baseline files) identifies each pair by benchmark,
  source and destination machine, frequency, and phase (`src_phase`, `dst_phase`).
  For the current SPEC2017 invocation dataset, −2 and −1 denote the complete
  train and test inputs, and nonnegative values index ref commands from zero.
  Both phase fields come from the pair even when the pairing rule permits different phases.
- `metrics_summary.csv`: mean, median, population standard deviation, and
  counts for each model and metric, overall and per machine direction.
  Splits and experimental arms have their own rows. Each valid pair-level
  metric has equal weight, and non-finite values are counted separately.
- `metrics_overview.csv`: one row per model and one column per metric. Cells
  show the pooled mean ± population standard deviation across all directions
  and samples. Model labels include the pipeline, split, and arm when needed
  to distinguish multiple evaluations of the same model.
- `history.<mode>.csv`: one row per stage per epoch, with train and validation loss
- `checkpoints/`: one `.pt` per trained variant and fold
- `config.json`, `run.json`: resolved hyperparameters and provenance

Reports are CSV only; no Markdown or JSON metric reports are written.

To summarize an existing run, use
`python -m perf_pred.evaluation.summary path/to/run_dir`. A single CSV, including a legacy
`metrics.csv`, is also accepted. The training CLI returns lists of paths in
`metrics` and `history`.

To freeze a code state for a group meeting, tag the commit
(`git tag -a exp/<model>-<date>`); the run's `run.json` already records the sha.

### Gaussian CVAE and channel-balanced evaluation

The `gaussian_cvae` two-target config uses per-series, per-channel progress-axis
standardization. Only the training posterior sees the target. A shared Gaussian
latent and per-bin observation noise define a conditional Gaussian curve. The
machine-conditioned affine head maps its mean and variance to rate units.
The point metrics use the nonnegative projection of the prior predictive mean.
For this family `training.lam` weights latent KL.

Channel rows in `metrics.*.csv` retain the numerator and denominator of each
score. The summary pools these within each channel and scope, then averages
defined channels equally. `macro_nrmse` divides summed per-pair RMSEs by summed
target RMS values. `amplitude_wape` compares channel means, as a fraction.
`shape_w1` compares normalized time CDFs on the unit progress axis when both
curves have mass. `one_silent_fraction` counts pairs with mass on only one side.
`silent_target_pred_mean` reports predicted mean rate on silent targets. A
zero pooled denominator gives an empty score. Detailed rows include channel
names. For macro rows, the reported standard deviation describes per-pair
contributions using the same pooled reference and valid-pair weights as the
mean. Historical four-metric CSVs can still be summarized.

In the CVAE backbone, `shape_fraction = 0.5` spends half the epochs fitting
standardized shapes, then restores the best validation state and trains only
the affine amplitude head. Zero selects joint training. A single-epoch smoke
run uses the joint objective. Epoch indices restart in each named phase.
