# Unified Model Branch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One `main` branch runs both `transformer` and `cnn-film` through a single `train.py`, with model and pipeline selected by config.

**Architecture:** Two registries. `perf_pred.models.registry.MODELS[model]` builds/fowards/saves a model family. `perf_pred.training.pipelines.PIPELINES[pipeline]` runs a training strategy. `train.py` parses config, validates the declared `(model, pipeline)` pair, loads shared data, dispatches, and writes the report.

**Tech Stack:** Python 3.12, torch, polars, pytest, TOML config.

**Spec:** `docs/superpowers/specs/2026-12-09-unified-model-branch-design.md`

## Global Constraints

- `data/` module stays as it is on `models/transformer`; only call sites change.
- cnn data selection keeps `beff3ad` behavior: `sizes=("ref","test")`, old row gate.
- transformer data selection keeps `("ref","train","test")` and bins gate.
- Only declared pairs dispatch: `transformer -> staged_cv`, `cnn-film -> single_loop`. Keep both pipeline implementations in the tree; unregistered pairs are rejected at config load.
- `RunCfg.modes` defaults to `None`, resolved from the selected model's trained variants.
- No behavior change to either model's training algorithm.
- Full suite must pass: `uv run pytest`.

## Review Focus

- A cnn batch that mixes widths must fail with a readable error, not `torch.stack` noise.
- `cnn-film` config with default modes must not run `attn`.
- Unknown `model` or `pipeline` must fail before training starts, listing valid names.
- A cnn `scratch`/`uniform` checkpoint must have no aux module.
- `infer_big.py` must still load a transformer run and score folds.

---

### Task 1: Branch prep and cnn restore

**Files:**
- Modify: `src/perf_pred/models/cnn.py` (restore + drop unused `T`)
- Create: `src/perf_pred/models/ranker.py` (restore)
- Create: `tests/models/test_cnn.py`, `tests/models/test_ranker.py`
- Modify: `src/perf_pred/models/variants.py` (add cnn variants dict)

**Interfaces:**
- Produces: `ProgressCNN(cond_dim: int = 40, micro_emb: int = 32)`, `Ranker(n_probes: int, emb: int = 32, temperature: float = 1.0)`.
- `ProgressCNN.forward(x, cond, probe_series=None, probe_weights=None) -> (rate_deltas, dur_deltas)`; convolution is length-agnostic.

- [ ] Restore `models/cnn.py` and `models/ranker.py` from `beff3ad`, remove the unused `T` constructor parameter and its uses.
- [ ] Add cnn variants (`identity`, `affine`, `scratch`, `uniform`, `ranker`) in `models/variants.py` without changing transformer variants.
- [ ] Restore/adapt `tests/models/test_cnn.py` and `test_ranker.py`; add a variable-width test for `T ∈ {32,128,256}`.
- [ ] Run `uv run pytest tests/models -q`; commit.

### Task 2: Shared data loader

**Files:**
- Create: `src/perf_pred/training/data.py`
- Modify: `src/perf_pred/training/train.py` (import the shared loader; keep behavior)
- Test: `tests/training/test_data.py`

**Interfaces:**
- Produces: `load_data(cfg, *, sizes=("ref","test"), gate_bins=None, width_bins=None) -> dict`.
- `gate_bins=None` keeps the old `MIN_RUN_ROWS` gate; `width_bins` controls pair width via `load_pairs(..., bins=...)`.

- [ ] Add `load_data` that builds the probe bank and hybrid pairs exactly as today.
- [ ] Add a test asserting the cnn call shape (`gate_bins=None`) and the transformer call shape (`gate_bins=cfg.bins`).
- [ ] Point transformer `_load_data` at the shared function.
- [ ] Run `uv run pytest tests/training -q`; commit.

### Task 3: Model registry

**Files:**
- Create: `src/perf_pred/models/registry.py`
- Test: `tests/models/test_registry.py`

**Interfaces:**
- Produces: `ModelSpec` with `name`, `default_pipeline`, `allowed_pipelines`, `variants`, `build(cfg, variant)`, `build_aux(cfg, variant, n_probes)`, `forward(model, aux, batch, mode, probe_mask=None) -> (pr, pd, signal)`, `aux_loss(aux, batch, signal, mode)`, `no_decay(model, aux)`, `parameters(model, aux)`, `drop_test(...)`, `weight_report(...)`, `checkpoint(model, aux)`, `load(cfg, variant, n_probes, state)`.
- Produces: `MODELS = {"transformer": ..., "cnn-film": ...}`.
- transformer `allowed_pipelines = frozenset({"staged_cv"})`; cnn-film = `frozenset({"single_loop"})`.

- [ ] Add registry tests: both specs build; forward shapes at three widths; checkpoint roundtrip; cnn aux is `None` for `scratch`.
- [ ] Implement `TransformerSpec` and `CnnFilmSpec`; move `_forward`/`_loss` model mechanics into the specs.
- [ ] Run `uv run pytest tests/models -q`; commit.

### Task 4: Pipeline registry and staged_cv

**Files:**
- Create: `src/perf_pred/training/pipelines/__init__.py`
- Create: `src/perf_pred/training/pipelines/staged_cv.py`
- Create: `src/perf_pred/training/pipelines/common.py`
- Test: `tests/training/test_pipelines.py`

**Interfaces:**
- Produces: `RunContext(cfg, spec, data, run_dir, writer, run_meta)`, `PipelineResult(report, history, metrics)`, `PipelineSpec(name, run, markdown, data_sizes, gate_bins)`.
- Produces: `PIPELINES = {"staged_cv": ...}` initially.

- [ ] Move transformer `run()` body into `staged_cv.run(ctx)`; model construction and forward go through `ctx.spec`.
- [ ] Move shared evaluation helpers to `common.py`.
- [ ] Add a test that `PIPELINES["staged_cv"]` exists and an unknown name fails.
- [ ] Run the transformer small-run test; commit.

### Task 5: single_loop pipeline

**Files:**
- Create: `src/perf_pred/training/pipelines/single_loop.py`
- Modify: `src/perf_pred/training/pipelines/__init__.py`
- Test: `tests/training/test_pipelines.py`

**Interfaces:**
- Produces: `PIPELINES["single_loop"]`; `data_sizes=("ref","test")`, `gate_bins=None`.

- [ ] Move cnn `run()` body into `single_loop.run(ctx)`; keep early stop, aux loss, drop test.
- [ ] Register it.
- [ ] Add a small end-to-end test for cnn; commit.

### Task 6: Config and train.py router

**Files:**
- Modify: `src/perf_pred/config.py` (`pipeline` meta key)
- Modify: `src/perf_pred/training/train.py` (slim router)
- Modify: `tests/test_config.py`, `tests/training/test_train.py`

**Interfaces:**
- `load_run_config` returns `meta` including optional `pipeline`.
- Unknown `model`/`pipeline`, or a pair outside `allowed_pipelines`, raises `ValueError` listing valid values.
- `run(cfg)` loads data per pipeline, dispatches, writes `report.json`/`report.md`.

- [ ] Add config tests for pipeline default, unknown pipeline, and incompatible pair.
- [ ] Rewrite `train.py` `run()`/`main()` as the router.
- [ ] Run `uv run pytest tests/test_config.py tests/training -q`; commit.

### Task 7: infer_big and configs

**Files:**
- Modify: `scripts/infer_big.py`
- Create: `configs/cnn-film/end2end.toml`
- Modify: `configs/transformer/end2end.toml` (add `pipeline`)
- Modify: `configs/README.md`

- [ ] Route `infer_big.py` through `MODELS`/`load_data`; keep transformer fold/stage0 behavior.
- [ ] Add the cnn config and `pipeline` key to the transformer config.
- [ ] Run `uv run pytest tests/scripts -q`; commit.

### Task 8: Full verification

- [ ] `uv run pytest -q` and `uv run ruff check .`.
- [ ] Verify both configs resolve: `uv run python -m perf_pred.config path --config <each>`.
- [ ] Commit and open the PR summary.
