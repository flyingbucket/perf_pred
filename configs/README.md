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

- `evaluation/metrics/metrics.<mode>.csv` (including baseline files) identifies each pair by benchmark,
  source and destination machine, frequency, and phase (`src_phase`, `dst_phase`).
  For the current SPEC2017 invocation dataset, −2 and −1 denote the complete
  train and test inputs, and nonnegative values index ref commands from zero.
  Both phase fields come from the pair even when the pairing rule permits different phases.
- `evaluation/metrics_summary.csv`: mean, median, population standard deviation, and
  counts for each model and metric, overall and per machine direction.
  Splits and experimental arms have their own rows. Each valid pair-level
  metric has equal weight, and non-finite values are counted separately.
- `evaluation/metrics_overview.csv`: one row per model and one column per metric. Cells
  show the pooled mean ± population standard deviation across all directions
  and samples. Model labels include the pipeline, split, and arm when needed
  to distinguish multiple evaluations of the same model.
- `training/history/history.<mode>.csv`: one row per stage per epoch, with train and validation loss
- `checkpoints/`: primary checkpoint per trained variant and fold, with validation minima under `checkpoints/validation/`
- `config.json`, `run.json`: resolved hyperparameters and provenance

Training writes `training/figures/loss.png` and `training/figures/macro_nrmse.png` from the epoch logs.
After the final optimizer step of each epoch, the same frozen weights score the training
set and any validation set in evaluation mode. The loss plot uses `train_eval_loss`
and `val_loss`; `train_loss` still records the objective averaged during optimizer
updates. The NRMSE plot uses `train_macro_nrmse` and `val_macro_nrmse`, pooled
over the whole split with the same channel references as the evaluation summary.
Each validation epoch records all nine evaluation metrics as `val_<metric>` fields in
history. Scalar metrics average finite pair scores; channel metrics pool their
numerators and denominators within each channel and then average defined channels.
`training/figures/validation/<mode>.png` plots the nine trajectories and marks the
first finite minimum per metric and the checkpoint actually used for testing (per
fold and arm). Epoch numbers on this figure count from one across training stages.
Undefined metrics have no minimum. Validation figures require history with these fields.
This adds a forward pass over the training set each epoch. A missing validation set leaves
validation fields empty. Older history files still produce their original loss plot.

For each validated stage, `checkpoints/validation/<pipeline>/<mode>/` contains
the stage directory (nested under arm and fold when applicable). Its `minima.csv`
maps validation loss and each finite validation metric to a one-based stage epoch,
value and checkpoint filename. Criteria reaching their minimum in the same epoch
share a file. Ties keep the first epoch. Each snapshot includes backbone and
auxiliary weights. When the primary criterion is validation loss, test reports
also include `<mode>@val_macro_nrmse` for the final stage's lowest finite
validation macro NRMSE. Both test rows use the same held-out pairs.

Set `checkpoint_metric = "val_macro_nrmse"` in `[training]` to restore the epoch
with the lowest validation macro NRMSE; the default is `"val_loss"`. Selection
is per fit stage and fold. The same criterion drives patience where the pipeline
enables early stopping. Stars show the restored epoch. After training,
`training/validation_selection.csv` orders the final-stage restored checkpoints
by validation macro NRMSE within each pipeline, arm and fold. Each panel shows
one mode, arm and stage, with separate lines per fold; validation is shown when recorded.
Evaluation writes the channel NRMSE heatmap and the paired and per-benchmark
difference plots to `evaluation/figures/`. All PNGs are rendered after the workers finish.

`evaluation/comparisons.csv` compares every trained mode against identity and affine.
Each other trained mode is also compared against scratch from the same arm and
checkpoint policy (for example, `ranker-proj@val_macro_nrmse` against
`scratch@val_macro_nrmse`). A missing scratch reference is reported explicitly.
The columns `model_macro_nrmse` and `baseline_macro_nrmse` give the paired estimates.
The effect is candidate minus reference pooled macro NRMSE (negative favors the candidate).
Align benchmark, direction, frequencies, both phases and fold within pipeline/split/arm.
Mixed-pretrain arms share the identity and affine baselines. Coverage or target mismatches are
reported in the status column. Jointly exclude pairs with nonfinite components.
Pool per-pair RMSE and target RMS within each channel before averaging defined
channels. In `evaluation/benchmark_deltas.csv` the same calculation is restricted to
each benchmark, so its rows are diagnostic and need not average to the overall effect.

The 95% percentile intervals resample whole benchmarks with replacement.
A resample must retain positive reference mass for every channel used in the original
estimate; `bootstrap_valid` records the number retained. The two-sided randomization
test assumes candidate and baseline predictions are exchangeable within a benchmark
under the null. Swap all predictions of that benchmark together. Enumerate all
assignments for up to 16 benchmarks, otherwise use Monte Carlo with a plus-one
correction. Default 10,000 draws and seed 42. Use `p_holm < 0.05` for significance
across all tested comparisons in the report. Intervals are pointwise. Inference
describes benchmark variation conditional on the trained models and observed splits.

Regenerate a report or compare a particular model from each of two runs:

```bash
python -m perf_pred.evaluation.report run RUN_DIR
python -m perf_pred.evaluation.report compare RUN_A ranker-proj RUN_B uniform --output COMPARISON_DIR
```

Pass `--organize` to move a completed flat run's CSVs into the new layout. Legacy
metrics without pair identifiers still support descriptive summaries. Paired inference
requires the phase-labelled metrics. Both subcommands accept `--draws` and `--seed`.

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

For `shape_kl`, normalize each rate curve over time (uniform if all zero),
then mix in a uniform distribution with total weight 1e-6 on each side.
This keeps KL finite and independent of each curve's amplitude. Older runs
added 1e-6 in rate units to every bin. Rescore their checkpoints before
comparing KL across definitions. ResNet-FiLM uses this same KL in its loss.
With `data.channel_scales`, ranker-proj compares predictions and targets in
amplified units during backpropagation. Validation selection and reported
metrics use the original units.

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
