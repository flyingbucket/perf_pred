# End-to-End Ranker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the signature-MLP ranker and the three-stage pipeline with a single end-to-end loop in `training/train.py`, where a CNN ranker reads the full source series and produces probe weights by cross-attention.

**Architecture:** `models/ranker.py` gains `RankerEncoder` (8->32 Conv1d stack), `ProbeTokenEncoder` (probe bank -> tokens), and a probe-query cross-attention head that outputs `(B,L)` weights. `training/datasets.py` drops `sig`/`weights`/`micros` and emits `target` instead. `training/train.py` becomes the only training entry: per epoch one full hybrid pass then one full big pass, with an annealed composition CE auxiliary on hybrid batches.

**Tech Stack:** Python 3.11, PyTorch, numpy, polars, pytest, tensorboard.

**Spec:** `docs/superpowers/specs/2026-12-07-end2end-ranker-design.md` (decisions also summarized in `plans/7.with_ranker2.md`).

## Global Constraints

- Do not change `demo_loss` formulas in `training/losses.py`.
- Do not change the `ProgressCNN` conv trunk, FiLM structure, or zero-init heads.
- `data/` stays free of torch imports.
- Probe bank `L=16`, `T=128` source bins, `T_m=32` probe bins.
- Ranker score head final `Linear` is zero-init: initial weights are exactly `1/L`.
- `big` = 26 pairs (17/3/6), `hybrid` = 240 pairs (180/24/36), `pure` = 532 pairs not used for training.
- Acceptance gates G1-G5 from `plans/7.with_ranker2.md` section 9.
- Do not run real experiments; produce the run command for the human.

## Review Focus

- `ranker(x, probes)` with `x` containing NaN or all-zero rows must still return finite weights.
- A batch of size 1 and a batch of size 64 must both work (attention over `T` is index-free).
- Probe bank must be one copy per batch, never per sample.
- `aux_coef=0` must bypass the CE term completely, including target materialization.
- Early stopping must use big val loss, never test data.

---

### Task 1: Ranker model

**Files:**
- Rewrite: `src/perf_pred/models/ranker.py`
- Test: `tests/models/test_ranker.py`

**Interfaces:**
- Produces: `RankerEncoder(channels=8, emb=32).forward(x: Tensor) -> Tensor` returning `(B,T,emb)`.
- Produces: `ProbeTokenEncoder(channels=7, emb=32).forward(probes: Tensor) -> Tensor` returning `(L,emb)`.
- Produces: `Ranker(n_probes=16, emb=32, temperature=1.0).forward(x: Tensor, probes: Tensor) -> tuple[Tensor, Tensor]` returning `(weights (B,L), attn (B,L,T))`.
- Consumes: nothing from other tasks.

- [ ] **Step 1: Write the failing tests**

```python
import torch
from perf_pred.models.ranker import Ranker, ProbeTokenEncoder, RankerEncoder


def _inputs(b=4, l=16, t=128, tm=32):
    torch.manual_seed(0)
    return torch.randn(b, 8, t), torch.rand(l, 7, tm)


def test_encoder_shapes():
    x, probes = _inputs()
    assert RankerEncoder()(x).shape == (4, 128, 32)
    assert ProbeTokenEncoder()(probes).shape == (16, 32)


def test_weights_are_distribution():
    x, probes = _inputs()
    w, attn = Ranker(n_probes=16)(x, probes)
    assert w.shape == (4, 16)
    assert torch.allclose(w.sum(-1), torch.ones(4), atol=1e-6)
    assert attn.shape == (4, 16, 128)
    assert torch.allclose(attn.sum(-1), torch.ones(4, 16), atol=1e-5)


def test_zero_init_is_exactly_uniform():
    x, probes = _inputs()
    w, _ = Ranker(n_probes=16)(x, probes)
    assert torch.allclose(w, torch.full((4, 16), 1 / 16), atol=0)


def test_weights_react_to_input_and_gradients_reach_encoders_after_one_step():
    x, probes = _inputs()
    ranker = Ranker(n_probes=16)
    opt = torch.optim.SGD(ranker.parameters(), lr=1e-2)
    w, _ = ranker(x, probes)
    loss = -(torch.log(w + 1e-8) * torch.full_like(w, 1 / 16)).sum(-1).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    w_a, _ = ranker(x, probes)
    w_b, _ = ranker(x + 1.0, probes)
    assert not torch.allclose(w_a, w_b, atol=1e-6)
    assert ranker.src_enc.c1.weight.grad is None
    opt.zero_grad()
    w2, _ = ranker(x + 1.0, probes)
    w2.log().mean().backward()
    assert ranker.src_enc.c1.weight.grad.abs().sum() > 0
    assert ranker.probe_enc.c1.weight.grad.abs().sum() > 0
```

- [ ] **Step 2: Run tests, expect failure**

Run: `uv run pytest tests/models/test_ranker.py -q`
Expected: ImportError or failure on missing classes.

- [ ] **Step 3: Implement the module**

Signatures as in Interfaces. `RankerEncoder` uses three `Conv1d` with `ReLU`, then `transpose(1,2)`. `ProbeTokenEncoder` uses two `Conv1d`, mean over time, `Linear(16, emb)`. `Ranker.__init__` builds `q/k/v = Linear(emb, emb)`, `score = Sequential(Linear(emb,emb), ReLU(), Linear(emb,1))`, zero-initializes `score[-1]` weight and bias. `forward` computes `probes_tok`, `src_tok`, `a = softmax(q @ k^T / sqrt(emb))`, `ctx = a @ v`, `logits = score(ctx).squeeze(-1) / temperature`, `weights = softmax(logits)`.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/models/test_ranker.py -q`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/perf_pred/models/ranker.py tests/models/test_ranker.py
git commit -m "feat(ranker): encode source series with probe-query attention"
```

---

### Task 2: Dataset schema

**Files:**
- Modify: `src/perf_pred/training/datasets.py`
- Test: `tests/training/test_datasets.py`

**Interfaces:**
- Produces: `PairDataset(pairs, cond, probes=None, library=None)` with sample keys `x, cond, gr, gd, mask` plus `target` and `probes` when supplied.
- Produces: `collate(samples) -> dict[str, Tensor]` stacking `x, cond, gr, gd, mask, target` and keeping `probes` single-copy.
- Removes: `RankerDataset`, `LegacyPairDataset`, `probe_weights`, `_pad_micros`, `sig`, `weights`, `micros`.

- [ ] **Step 1: Rewrite the test file**

Tests to keep/rewrite: sample key set is exactly `{x, cond, gr, gd, mask, target, probes}`; `target` sums to 1; shares map to sharp target while no shares gives uniform; collate batch shapes `(B,...)`; `probes` has no batch dim; seeded loader is deterministic; `condition_vector()` shape 40 and zero mean.

- [ ] **Step 2: Run tests, expect failure**

Run: `uv run pytest tests/training/test_datasets.py -q`
Expected: failures on removed or missing keys.

- [ ] **Step 3: Implement schema changes**

`_series_sample(src, dst, cond)` no longer takes `sig_stats` and emits no `sig`. `PairDataset.__init__` materializes `self.targets` with `composition_target(p.shares, library)` when `library and p.shares`, else uniform. `_STACKED = ("x","cond","gr","gd","mask","target")`. Delete the legacy classes and helpers.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/training/test_datasets.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/perf_pred/training/datasets.py tests/training/test_datasets.py
git commit -m "refactor(datasets): emit composition target, drop legacy paths"
```

---

### Task 3: Single training entry

**Files:**
- Rewrite: `src/perf_pred/training/train.py`
- Delete: `src/perf_pred/training/ranker_pipeline.py`
- Delete: `tests/training/test_plan6.py`
- Rewrite: `tests/training/test_train.py`
- Modify: `src/perf_pred/models/variants.py`
- Modify: `src/perf_pred/models/cnn.py` (drop micros fallback)
- Modify: `tests/models/test_variants.py`, `tests/models/test_model_loss.py`
- Modify: `tests/test_config.py`

**Interfaces:**
- Consumes: `Ranker` from Task 1, `PairDataset` from Task 2.
- Produces: `RunCfg` dataclass with fields from `plans/7.with_ranker2.md` section 5.
- Produces: `run(cfg: RunCfg, data: dict | None = None) -> dict` writing `config.json`, `run.json`, `report.json`, `report.md`, checkpoints.
- Produces: `noise_floor(cfg)`, `_split`, `_split_big`, `_forward`, `_weights`, `_train_mode`, `_drop_test`.

- [ ] **Step 1: Write the failing tests**

`tests/training/test_train.py` uses synthetic data only: 12 hybrid SeriesPairs, 6 big Pairs, probe bank `(4,7,32)` with a 4-probe library, `epochs=2`, `patience=2`. Assert report has `train`, `heldout`, `weights`, `drop`, `noise_floor`; both loaders consumed (`hybrid_steps > 0 and big_steps > 0`); `aux_coef=0` leaves `aux` at 0; checkpoint file exists; `run.json` and tb event file exist.

- [ ] **Step 2: Run tests, expect failure**

Run: `uv run pytest tests/training/test_train.py -q`
Expected: import/attribute errors.

- [ ] **Step 3: Implement `train.py`**

Structure: dataclass, data load + split, per-mode `_train_mode`, baselines, drop test, weight diagnostics, report writers, CLI. Hybrid and big loaders are rebuilt per epoch with the epoch as seed so shuffling differs. `lam_aux = cfg.aux_coef * max(0.0, 1 - epoch / cfg.aux_epochs)`. Early stop on big val loss. `data` argument lets tests inject preloaded pairs/probes.

- [ ] **Step 4: Trim variants and CNN**

`Variant(name, probes, baseline)`; `VARIANTS = identity, affine, scratch, uniform, ranker`; remove `pure-uniform` and `init`. `ProgressCNN.forward(x, cond, probe_series=None, probe_weights=None)`; delete micros branch.

- [ ] **Step 5: Delete old entry and update imports**

Delete `ranker_pipeline.py` and `test_plan6.py`. `tests/test_config.py` imports `RunCfg` from `training.train`. Remove `perf_pred.data.signature`-based assertions that no longer apply.

- [ ] **Step 6: Run targeted tests**

Run: `uv run pytest tests/training/test_train.py tests/models tests/test_config.py -q`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "feat(training): single end-to-end hybrid+big loop in train.py"
```

---

### Task 4: Config, script, docs

**Files:**
- Create: `configs/cnn-film/end2end.toml`
- Delete: `configs/cnn-film/plan6d.toml`, `configs/cnn-film-demo/`
- Create: `scripts/run_end2end.sh` (replace `scripts/run_plan6.sh`)
- Modify: `configs/README.md`

- [ ] **Step 1: Write config**

TOML with `model="cnn-film"`, `slug="end2end"`, `epochs`, `batch_size`, `lr`, `weight_decay`, `lam`, `aux_coef`, `aux_epochs`, `patience`, `seed`, `npz`, `processed`, `library`, `noise_benchmarks`, `modes`. Omit `raw_desktop` so the dataclass default applies.

- [ ] **Step 2: Write script**

Same six adapter/audit steps as `run_plan6.sh`; final step runs `python -m perf_pred.training.train --config "$CONFIG" --stamp "$STAMP" > "$RUN_DIR/train.log" 2>&1`.

- [ ] **Step 3: Verify config parses and paths resolve**

Run: `uv run python -m perf_pred.config path --config configs/cnn-film/end2end.toml`
Expected: prints `experiments/cnn-film/<stamp>-end2end`.

- [ ] **Step 4: Commit**

```bash
git add configs scripts
git commit -m "chore(config): add end2end run config and pipeline script"
```

---

### Task 5: Full verification

- [ ] **Step 1: Run the full suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 2: Verify new entry imports without running**

Run: `uv run python -c "from perf_pred.training.train import RunCfg, run; print(RunCfg().slug)"`
Expected: prints `end2end`.

- [ ] **Step 3: Report commands, do not run training**

Give the human:

```bash
CONFIG=configs/cnn-film/end2end.toml STAMP=20261207T000000Z bash scripts/run_end2end.sh
uv run python -m perf_pred.training.train --config configs/cnn-film/end2end.toml --epochs 5
```
