# Patch-Token Transformer + Staged Fold Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add configurable per-category progress bins, a fixed-token patch transformer with a full-resolution per-bin decoder, and multi-stage 4-fold training where only `ref` is used for the final fit and evaluation.

**Architecture:** A shared convolutional stem feeds a shared patch convolution. The patch output is resized to a fixed token count (`tokens=256`), so the transformer never sees the raw bin width. A per-bin decoder gathers each bin's token context, adds a within-patch relative-position feature plus the raw bin and stem features, then predicts rate/duration deltas at full resolution. Training runs stage 0 on hybrid only once, then per-fold mixed hybrid/train-size pretraining stages, then per-fold `ref` fine-tuning and evaluation.

**Tech Stack:** Python 3, PyTorch, polars, numpy, pytest, TOML run configs.

**Spec:** This plan (design decisions were agreed in the preceding conversation; there is no separate spec file).

## Global Constraints

- Default bins: `hybrid=1024`, `train=1024`, `ref=1024`, `test=1024`, `probe=64`.
- Fixed token count: `tokens=256`; patch size: `patch=4`.
- `ref` is the only size used for the final fine-tune and evaluation.
- `train` (and `test` when it has at least `min_pairs_per_size` pairs) is pretraining only.
- Stage 0 is hybrid-only and shared by all folds.
- Every pretraining stage and the final `ref` stage are per fold, excluding that fold's held-out benchmarks.
- `min_rows_per_bin=2.0`: a run must have at least `max(200, ceil(2.0 * bins[size]))` rows.
- No category-specific convolution encoders. One shared encoder; only raw bin width differs.
- Do not interpolate final rate/duration predictions. Decode per bin.
- Keep existing public names used by scripts where practical (`load_pairs`, `load_probe_bank`, `_mode_metrics`).

---

### Task 1: Per-size bins in the data layer

**Files:**
- Modify: `src/perf_pred/data/prep.py:42-168`
- Modify: `src/perf_pred/data/dataset.py:40-78`
- Test: `tests/data/test_prep.py`
- Test: `tests/data/test_dataset.py`

**Interfaces:**
- Produces: `build_manifest(processed_dir, sizes=("ref", "test"), *, bins: dict[str, int] | None = None, min_rows_per_bin: float = 2.0) -> Manifest`
- Produces: `quality_gate(df, channels, min_rows: int = MIN_RUN_ROWS) -> bool`
- Produces: `pairs_from_manifest(manifest, processed_dir, T: int = 128, layout=DEFAULT_LAYOUT, *, bins: dict[str, int] | None = None) -> list[Pair]`
- Rule: when `bins` is `None`, behavior is unchanged and only `T` / `MIN_RUN_ROWS` apply.

- [ ] **Step 1: Write the failing tests**

Add to `tests/data/test_prep.py`:

```python
def test_quality_gate_scales_min_rows_with_bins():
    df = make_df(null_frac=0.0, n=2000)  # 200 s, but only 2000 rows
    assert quality_gate(df, CHANNELS, min_rows=2048) is False
    assert quality_gate(df, CHANNELS, min_rows=1024) is True


def test_manifest_reads_train_and_drops_sparse_train_runs():
    bins = {"ref": 1024, "train": 1024}
    m = build_manifest(
        PROCESSED, sizes=("ref", "train"), bins=bins, min_rows_per_bin=2.0
    )
    kept = {(p["benchmark"], p["size"]) for p in m.pairs if not p["dropped_reason"]}
    assert ("557.xz_r", "ref") in kept
    assert ("557.xz_r", "train") in kept
    assert ("511.povray_r", "train") not in kept
    assert {s for _, s in kept} == {"ref", "train"}
```

Add to `tests/data/test_dataset.py`:

```python
def test_pairs_use_per_size_bins():
    bins = {"ref": 64, "test": 32, "train": 48}
    m = build_manifest(
        PROCESSED, sizes=("ref", "test"), bins=bins, min_rows_per_bin=0.0
    )
    ref = [p for p in m.pairs if p["size"] == "ref" and not p["dropped_reason"]][0]
    one = Manifest(pairs=[ref])
    p = load_pairs(one, PROCESSED, bins=bins)[0]
    assert model_input(p.src).shape == (8, 64)
    assert model_input(p.dst).shape == (8, 64)
```

Import `Manifest` in the test module.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/data/test_prep.py::test_quality_gate_scales_min_rows_with_bins tests/data/test_prep.py::test_manifest_reads_train_and_drops_sparse_train_runs tests/data/test_dataset.py::test_pairs_use_per_size_bins -v`

Expected: FAIL with `TypeError` for `min_rows` / `bins`.

- [ ] **Step 3: Implement the data changes**

In `prep.py`, add `import math`, then:

```python
def quality_gate(
    df: pl.DataFrame, channels: list[str], min_rows: int = MIN_RUN_ROWS
) -> bool:
    ...
    if df.height < min_rows:
        return False
```

Pass `min_rows` through `_select_good_runs(df, min_rows)`. In `build_manifest`, compute per size:

```python
def _min_rows(size: str) -> int:
    if bins is None or size not in bins:
        return MIN_RUN_ROWS
    return max(MIN_RUN_ROWS, math.ceil(min_rows_per_bin * bins[size]))
```

Use `_min_rows(size)` when calling `_select_good_runs`.

In `dataset.py`:

```python
def pairs_from_manifest(
    manifest, processed_dir, T: int = 128, layout=DEFAULT_LAYOUT, *, bins=None
):
    ...
    width = T if bins is None else bins[p["size"]]
```

Use `width` for both `progress_from_parquet` calls.

- [ ] **Step 4: Run the data tests**

Run: `uv run pytest tests/data -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/perf_pred/data/prep.py src/perf_pred/data/dataset.py tests/data/test_prep.py tests/data/test_dataset.py
git commit -m "feat(data): support per-size progress bins"
```

---

### Task 2: Arbitrary-bin npz codec and adapter

**Files:**
- Modify: `src/perf_pred/data/npz_io.py`
- Modify: `src/perf_pred/data/micro_adapter.py`
- Modify: `src/perf_pred/data/corpus.py:28-78`
- Create: `tests/data/test_npz_io.py`
- Test: `tests/data/test_micro_adapter.py`

**Interfaces:**
- Produces: `write_progress(path: Path, series: dict[int, ProgressSeries], meta: dict) -> None`
- Produces: `read_progress(path: Path, T: int = 32) -> tuple[ProgressSeries, dict]` (unchanged signature; raises a clear `KeyError` when the requested width is absent)
- Produces: `build_micro_npz(processed_dir, report_path, out_dir, machine="magi_desktop", bins=(32, 128), raw_dir=None) -> dict`
- Produces: `build_hybrid_npz(processed_dir, composition_dir, out_dir, machine="magi_desktop", bins=(32, 128)) -> dict`
- Produces: `load_corpus(npz_root, machine, hybrid, T=128)` and `load_pairs_corpus(..., T=128)`
- Produces: `load_probe_bank(npz_root, library, machine, T_m=32)` reading `rates{T_m}`

- [ ] **Step 1: Write the failing tests**

Create `tests/data/test_npz_io.py`:

```python
from pathlib import Path

import numpy as np

from perf_pred.data.npz_io import read_progress, write_progress
from perf_pred.data.schemas import ProgressSeries


def _ps(t: int, value: float) -> ProgressSeries:
    return ProgressSeries(
        rates=np.full((7, t), value),
        durations=np.full(t, 0.5),
        i_total=1.0,
        coverage=np.ones((7, t)),
        meta={"T": t},
    )


def test_write_progress_roundtrips_arbitrary_bins(tmp_path: Path):
    path = tmp_path / "x.npz"
    write_progress(path, {32: _ps(32, 1.0), 64: _ps(64, 2.0), 1024: _ps(1024, 3.0)}, {})
    for t, value in ((32, 1.0), (64, 2.0), (1024, 3.0)):
        ps, _ = read_progress(path, T=t)
        assert ps.rates.shape == (7, t)
        assert np.allclose(ps.rates, value)


def test_read_progress_names_the_missing_key(tmp_path: Path):
    path = tmp_path / "x.npz"
    write_progress(path, {32: _ps(32, 1.0)}, {})
    try:
        read_progress(path, T=64)
    except KeyError as exc:
        assert "rates64" in str(exc)
    else:
        raise AssertionError("expected KeyError")
```

Update `tests/data/test_micro_adapter.py` to request extra widths:

```python
res = build_micro_npz(tmp_path / "processed", report, out, bins=(32, 64, 128, 1024))
...
assert z["rates"].shape == (7, 32)
assert z["rates64"].shape == (7, 64)
assert z["rates1024"].shape == (7, 1024)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/data/test_npz_io.py tests/data/test_micro_adapter.py -v`

Expected: FAIL because `write_progress` still takes `ps32, ps128`.

- [ ] **Step 3: Implement the codec and adapter**

In `npz_io.py`:

```python
def write_progress(path, series, meta):
    arrays = {}
    for t, ps in series.items():
        suffix = "" if t == 32 else str(t)
        arrays[f"rates{suffix}"] = ps.rates
        arrays[f"durations{suffix}"] = ps.durations
        arrays[f"coverage{suffix}"] = ps.coverage
    arrays["meta"] = json.dumps(meta)
    np.savez(path, **arrays)
```

In `read_progress`, check `rates{suffix}` before indexing and raise:

```python
if f"rates{suffix}" not in z:
    raise KeyError(
        f"{path}: missing rates{suffix}; rebuild npz with --bins including {T}"
    )
```

In `micro_adapter.py`, compute one `ProgressSeries` per requested width:

```python
series = {t: progress_from_parquet(df, CHANNELS, t) for t in bins}
_write_npz(target, name, series, meta)
```

Change both builders to accept `bins: tuple[int, ...] = (32, 128)`. Change the CLI argument to:

```python
ap.add_argument("--bins", default="32,128")
...
bins = tuple(int(x) for x in args.bins.split(","))
```

In `corpus.py`, add `T` to `load_corpus` and `load_pairs_corpus`, pass it to `read_progress`, and read probes with `read_progress(path, T=T_m)`.

- [ ] **Step 4: Run the data tests**

Run: `uv run pytest tests/data -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/perf_pred/data/npz_io.py src/perf_pred/data/micro_adapter.py src/perf_pred/data/corpus.py tests/data/test_npz_io.py tests/data/test_micro_adapter.py
git commit -m "feat(data): write and read arbitrary progress bins"
```

---

### Task 3: Fixed-token patch transformer

**Files:**
- Modify: `src/perf_pred/models/transformer.py`
- Test: `tests/models/test_transformer.py`

**Interfaces:**
- Produces: `ProgressTransformer(cond_dim=40, tokens=256, patch=4, d_model=64, n_heads=4, n_layers=2, dropout=0.1, stem_channels=32, probe_hidden=24, window=31)`
- Removes the `T` constructor argument. The model accepts any `x` width `(B, 8, T)`.
- `forward(x, cond, probe_series=None, mode="attn", probe_mask=None)` keeps returning `(rate_delta, dur_delta, attn)`; `rate_delta` is `(B, 6, T)`, `dur_delta` is `(B, T)`, `attn` is `(B, tokens, L)` or `None`.

- [ ] **Step 1: Write the failing tests**

Rewrite `tests/models/test_transformer.py` around these behaviours (keep the existing zero-init, NaN, mask, mode, and gradient tests, changing only constructor arguments and attention shape):

```python
def test_output_shapes_and_finite():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    dr, dd, attn = m(x, cond, probes, mode="attn")
    assert dr.shape == (2, 6, 64) and dd.shape == (2, 64)
    assert attn.shape == (2, 32, 4)


def test_one_model_accepts_different_bin_counts():
    m = ProgressTransformer(tokens=32, patch=4)
    for t in (64, 1024, 2048):
        x, cond, probes = _batch(t=t)
        m.eval()
        with torch.no_grad():
            dr, dd, attn = m(x, cond, probes, mode="attn")
        assert dr.shape == (2, 6, t) and dd.shape == (2, t)
        assert attn.shape == (2, 32, 4)


def test_relative_position_distinguishes_bins_inside_one_patch():
    m = ProgressTransformer(tokens=32, patch=4)
    u = torch.tensor([[0.1], [0.9], [0.1]])
    rel = m.rel(u)
    assert torch.allclose(rel[0], rel[2])
    assert not torch.allclose(rel[0], rel[1])


def test_heads_zero_initialized_at_construction():
    x, cond, probes = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    dr, dd, _ = m(x, cond, probes, mode="attn")
    assert torch.allclose(dr, torch.zeros_like(dr))
    assert torch.allclose(dd, torch.zeros_like(dd))
```

Delete tests for `bypass_rate` / `bypass_dur`; replace with:

```python
def test_output_head_can_move_the_prediction_alone():
    x, cond, _ = _batch(t=64)
    m = ProgressTransformer(tokens=32, patch=4)
    torch.nn.init.normal_(m.out.weight, std=0.2)
    dr, dd, _ = m(x, cond, mode="off")
    assert dr.abs().max() > 0
    assert dd.abs().max() > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/models/test_transformer.py -v`

Expected: FAIL with unexpected keyword `tokens`.

- [ ] **Step 3: Implement the model**

Import `torch.nn.functional as F`. Replace `token_proj`, `pos`, the bypass heads, and forward:

```python
self.patch = patch
self.tokens = tokens
self.stem = nn.Sequential(
    nn.Conv1d(8, stem_channels, 5, padding=2),
    nn.GELU(),
    nn.Conv1d(stem_channels, stem_channels, 5, padding=4, dilation=2),
    nn.GELU(),
)
self.patch_conv = nn.Conv1d(stem_channels, d_model, kernel_size=patch, stride=patch)
self.pos = nn.Parameter(torch.randn(1, tokens, d_model) * 0.02)
...
self.rel_dim = 8
self.rel = nn.Sequential(
    nn.Linear(1, self.rel_dim), nn.GELU(), nn.Linear(self.rel_dim, self.rel_dim)
)
self.out = nn.Linear(d_model + self.rel_dim + 8 + stem_channels, 7)
nn.init.zeros_(self.out.weight)
nn.init.zeros_(self.out.bias)
```

Forward after the blocks:

```python
h = self.norm(tokens_tensor)  # (B, N, d)
t = x.shape[-1]
idx = (torch.arange(t, device=x.device) * self.tokens) // t
u = ((torch.arange(t, device=x.device) + 0.5) * self.tokens / t - idx).float()
ctx = h[:, idx]  # (B, T, d)
rel = self.rel(u.unsqueeze(-1)).unsqueeze(0).expand(ctx.shape[0], -1, -1)
z = torch.cat([ctx, rel, raw, local.transpose(1, 2)], dim=-1)
out = self.out(z)  # (B, T, 7)
return out[..., :6].transpose(1, 2), out[..., 6], weights
```

Token path:

```python
local = self.stem(torch.nan_to_num(x))
tokens_tensor = self.patch_conv(local)
if tokens_tensor.shape[-1] != self.tokens:
    tokens_tensor = F.interpolate(
        tokens_tensor, size=self.tokens, mode="linear", align_corners=False
    )
tokens_tensor = tokens_tensor.transpose(1, 2)
tokens_tensor = tokens_tensor + self.pos
tokens_tensor = tokens_tensor + self.cond_proj(cond).unsqueeze(1)
```

Keep `window` masking, `ProbeEncoder`, and `CrossAttention` unchanged.

- [ ] **Step 4: Run the model tests**

Run: `uv run pytest tests/models/test_transformer.py -v`

Expected: PASS. Then run `uv run pytest tests/models -v`.

- [ ] **Step 5: Commit**

```bash
git add src/perf_pred/models/transformer.py tests/models/test_transformer.py
git commit -m "feat(models): add fixed-token patch transformer"
```

---

### Task 4: Staged per-fold training

**Files:**
- Modify: `src/perf_pred/training/train.py`
- Test: `tests/training/test_train.py`

**Interfaces:**
- `RunCfg` replaces `epochs` and `T` with:
  - `stage_epochs: tuple[int, ...] = (30, 60, 90, 150)`
  - `stage_hybrid_frac: tuple[float, ...] = (1.0, 0.6, 0.3, 0.0)`
  - `bins: dict[str, int] = {"hybrid": 1024, "train": 1024, "ref": 1024, "test": 1024, "probe": 64}`
  - `tokens: int = 256`, `patch: int = 4`
  - `min_rows_per_bin: float = 2.0`
  - `pretrain_sizes: tuple[str, ...] = ("train", "test")`
  - `min_pairs_per_size: int = 6`
  - keeps `stage2_lr`, `folds`, `batch_size`, `lr`, `warmup_epochs`, etc.
- Produces: `_validate_stages(cfg) -> None` raising `SystemExit` with a clear message.
- Produces: `_splits(cfg, data)` also returns `"ref": [p for p in data["big"] if p.size == "ref"]`.
- Produces: `_fit_stage(cfg, model, variant, hybrid_ds, big_ds, epochs, hybrid_frac, lr, writer, tag) -> dict` returning `{"history": [...], "model": model}`.
- `run()` trains stage 0 once, then per fold: stages `1..len(stage_epochs)-2`, then the final `ref` stage.

- [ ] **Step 1: Write the failing tests**

Update `tests/training/test_train.py` helper config and data:

```python
def tiny_cfg(tmp_path: Path, **kw) -> RunCfg:
    base = {
        "model": "transformer",
        "slug": "tiny",
        "stamp": "20260101T000000Z",
        "stage_epochs": (1, 1, 1),
        "stage_hybrid_frac": (1.0, 0.5, 0.0),
        "folds": 2,
        "batch_size": 4,
        "warmup_epochs": 0,
        "bins": {"hybrid": 32, "train": 32, "ref": 32, "test": 32, "probe": 32},
        "tokens": 8,
        "patch": 4,
        "min_pairs_per_size": 1,
        "d_model": 16,
        "n_heads": 2,
        "n_layers": 1,
        "dropout": 0.0,
        "run_root": tmp_path / "experiments",
    }
    base.update(kw)
    return RunCfg(**base)
```

Change `_data()` so `big` has both sizes:

```python
"big": [_pair(i) for i in range(8)]  # 4 ref, 4 test, 2 benchmarks each
```

Add these tests:

```python
def test_stage_arrays_must_match_and_end_on_ref():
    cfg = tiny_cfg(Path("/tmp"), stage_hybrid_frac=(1.0, 0.5, 0.2))
    with pytest.raises(SystemExit, match="last"):
        _validate_stages(cfg)


def test_only_ref_is_used_for_final_fit_and_evaluation(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    report = _report(tmp_path)
    for fold in report["folds"]["attn"]:
        assert set(fold["test_sizes"]) == {"ref"}
        assert fold["history"][-1]["stage"] == 2
        assert fold["history"][-1]["hybrid_steps"] == 0
        assert fold["history"][-1]["big_steps"] > 0


def test_pretrain_stage_mixes_hybrid_and_train_size(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    report = _report(tmp_path)
    mixed = report["folds"]["attn"][0]["history"][0]
    assert mixed["stage"] == 1
    assert mixed["hybrid_steps"] > 0
    assert mixed["big_steps"] > 0


def test_small_pretrain_size_is_skipped(tmp_path):
    rep = run(
        tiny_cfg(tmp_path, pretrain_sizes=("test",), min_pairs_per_size=99),
        data=_data(),
    )
    assert "test" in _report(tmp_path)["skipped_pretrain_sizes"]
```

Existing tests that assert `stage1` / `epochs` must be renamed to `stage0` / `stage_epochs`, and `history[0]["big_steps"]` becomes final-stage history.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/training/test_train.py -v`

Expected: FAIL with unexpected `stage_epochs` / missing `_validate_stages`.

- [ ] **Step 3: Implement staged training**

Add `_validate_stages`:

```python
def _validate_stages(cfg: RunCfg) -> None:
    n = len(cfg.stage_epochs)
    if n < 2:
        raise SystemExit("stage_epochs needs at least 2 stages (pretrain + ref)")
    if len(cfg.stage_hybrid_frac) != n:
        raise SystemExit("stage_epochs and stage_hybrid_frac must have equal length")
    if cfg.stage_hybrid_frac[0] != 1.0:
        raise SystemExit("stage 0 must be hybrid-only (stage_hybrid_frac[0] = 1.0)")
    if cfg.stage_hybrid_frac[-1] != 0.0:
        raise SystemExit("last stage must be ref-only (stage_hybrid_frac[-1] = 0.0)")
    if any(f < 0.0 or f > 1.0 for f in cfg.stage_hybrid_frac):
        raise SystemExit("stage_hybrid_frac values must be in [0, 1]")
    if cfg.stage_epochs[-1] < 1:
        raise SystemExit("last stage needs at least one epoch")
    missing = {"ref", "hybrid", "probe", *cfg.pretrain_sizes} - set(cfg.bins)
    if missing:
        raise SystemExit(f"bins missing required categories: {sorted(missing)}")
```

`_load_data`:

```python
manifest = build_manifest(
    cfg.processed,
    sizes=("ref", "train", "test"),
    bins=cfg.bins,
    min_rows_per_bin=cfg.min_rows_per_bin,
)
big = [p for p in load_pairs(manifest, cfg.processed, bins=cfg.bins) if p.benchmark]
hybrid = load_pairs_corpus(cfg.npz, hybrid=True, T=cfg.bins["hybrid"])
probes, missing = load_probe_bank(cfg.npz, library, DST_MACHINE, T_m=cfg.bins["probe"])
```

In `_splits`, add `"ref"` to the returned dict:

```python
ref = [p for p in data["big"] if p.size == "ref"]
return {**data, "ref": ref, "h_train": h_train, "h_val": h_val, "h_test": h_test}
```

In `run()` after `_splits`, filter enabled pretrain sizes:

```python
ref = split["ref"]
counts = Counter(p.size for p in split["big"])
pretrain_sizes = [
    s for s in cfg.pretrain_sizes if counts.get(s, 0) >= cfg.min_pairs_per_size
]
skipped = [s for s in cfg.pretrain_sizes if s not in pretrain_sizes]
use = [p for p in split["big"] if p.size == "ref" or p.size in pretrain_sizes]
folds = _cv_folds(ref, cfg.folds, cfg.seed)
```

`_fit_stage` step allocation:

```python
steps = math.ceil(len(hybrid_ds) / cfg.batch_size) if hybrid_ds is not None else 0
if big_ds is not None:
    steps = max(steps, math.ceil(len(big_ds) / cfg.batch_size))
hybrid_steps = round(hybrid_frac * steps) if hybrid_ds is not None else 0
if big_ds is None:
    hybrid_steps = steps
```

Use `_cycle(loader(...))` for each dataset. For each step pick hybrid or big, run `_loss`, step the optimizer, and record the source. Apply `_warmup_scale(epoch, cfg.warmup_epochs)` to the stage `lr`.

Per-fold orchestration:

```python
stage0 = _fit_stage(
    ...,
    hybrid_ds=h_tr,
    big_ds=None,
    epochs=cfg.stage_epochs[0],
    hybrid_frac=1.0,
    lr=cfg.lr,
    tag="stage0",
)
torch.save(
    {"model": stage0["model"].state_dict()},
    run_dir / "checkpoints" / f"end2end_{name}.pt",
)

for fold_index, (fold_train_ref, fold_test_ref) in enumerate(folds):
    model = copy.deepcopy(stage0["model"])
    held = {p.benchmark for p in fold_test_ref}
    fold_pre = [p for p in use if p.size in pretrain_sizes and p.benchmark not in held]
    history = []
    for s in range(1, len(cfg.stage_epochs) - 1):
        ds = PairDataset(fold_pre, cond, probes=probes) if fold_pre else None
        out = _fit_stage(
            ...,
            model,
            ...,
            h_tr,
            ds,
            cfg.stage_epochs[s],
            cfg.stage_hybrid_frac[s],
            cfg.lr,
            writer,
            f"fold{fold_index}/stage{s}",
        )
        history += out["history"]
    ref_ds = PairDataset(fold_train_ref, cond, probes=probes)
    out = _fit_stage(
        ...,
        model,
        ...,
        None,
        ref_ds,
        cfg.stage_epochs[-1],
        0.0,
        cfg.stage2_lr,
        writer,
        f"fold{fold_index}/stage{n - 1}",
    )
    history += out["history"]
    metrics = _mode_metrics(
        out["model"],
        variant.probes,
        full_batch(PairDataset(fold_test_ref, cond, probes=probes)),
        fold_test_ref,
    )
```

Each fold row records `test_sizes=sorted({p.size for p in fold_test_ref})`, `n_train`, `n_test`, `test_benchmarks`, `metrics`, `history`.

Baselines, drop test, weight report, and noise floor use `ref` only. `_noise_floor` uses `cfg.bins["ref"]`. Report counts add `bins`, `stage_epochs`, `stage_hybrid_frac`, `skipped_pretrain_sizes`, and per-size counts.

- [ ] **Step 4: Run the training tests**

Run: `uv run pytest tests/training/test_train.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/perf_pred/training/train.py tests/training/test_train.py
git commit -m "feat(training): add staged per-fold ref training"
```

---

### Task 5: Config, report, and inference entry points

**Files:**
- Modify: `configs/transformer/end2end.toml`
- Modify: `scripts/infer_big.py:71-86,169-171`
- Modify: `src/perf_pred/data/schemas.py:60-70` (docstring only)
- Test: `tests/training/test_train.py` (report assertions)

**Interfaces:**
- Config keys consumed by `RunCfg` exactly as defined in Task 4.
- `infer_big._load_model` constructs `ProgressTransformer(tokens=cfg.tokens, patch=cfg.patch, ...)`.
- Inference evaluates `ref` pairs only, matching training evaluation.

- [ ] **Step 1: Write the failing test**

Add to `tests/training/test_train.py`:

```python
def test_report_records_stage_and_bin_config(tmp_path):
    rep = run(tiny_cfg(tmp_path), data=_data())
    report = _report(tmp_path)
    assert report["counts"]["bins"]["ref"] == 32
    assert report["counts"]["stage_epochs"] == [1, 1, 1]
    assert report["counts"]["stage_hybrid_frac"] == [1.0, 0.5, 0.0]
    md = Path(rep.path).read_text()
    assert "Stage 0" in md
    assert "stage 2" in md.lower() or "final ref" in md.lower()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/training/test_train.py::test_report_records_stage_and_bin_config -v`

Expected: FAIL because the report has no `bins` / stage counts.

- [ ] **Step 3: Update config, report text, and inference**

Replace the parameter block in `configs/transformer/end2end.toml` with everything under one `[params]` table, and put the bins table inside it:

```toml
[params]
stage_epochs = [30, 60, 90, 150]
stage_hybrid_frac = [1.0, 0.6, 0.3, 0.0]
folds = 4
batch_size = 8
lr = 3e-4
stage2_lr = 1e-4
weight_decay = 1e-2
lam = 0.1
seed = 42
tokens = 256
patch = 4
min_rows_per_bin = 2.0
pretrain_sizes = ["train", "test"]
min_pairs_per_size = 6
d_model = 48
n_heads = 4
n_layers = 1
dropout = 0.05
warmup_epochs = 2
window = 0
stem_channels = 32
probe_hidden = 24
noise_benchmarks = ["505.mcf_r"]
modes = ["scratch", "uniform", "attn"]
npz = "data/demo/micro_npz"
processed = "data/processed"
library = "data/demo/probe_library.json"

[params.bins]
hybrid = 1024
train = 1024
ref = 1024
test = 1024
probe = 64
```

`load_run_config` unwraps a sole `params` table, so all scalars and `bins` must live under it. Verify with `uv run python -c "from perf_pred.config import load_run_config; print(load_run_config('configs/transformer/end2end.toml'))"`.

In `infer_big.py`, replace `T=cfg.T` with `tokens=cfg.tokens, patch=cfg.patch`, and `split["big"]` with `split["ref"]`.

Update the `schemas.ProgressSeries` docstring to say keys are `rates` for 32 bins and `rates{T}` for any other `T`.

- [ ] **Step 4: Run the whole suite**

Run: `uv run pytest -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add configs/transformer/end2end.toml scripts/infer_big.py src/perf_pred/data/schemas.py tests/training/test_train.py
git commit -m "chore(training): configure patch tokens and stages"
```

---

### Task 6: Rebuild npz data and run a smoke training

**Files:**
- No source changes unless the smoke run exposes a bug.
- Output: `data/demo/micro_npz/**` (untracked cache), fresh run under `experiments/`.

- [ ] **Step 1: Rebuild both machines at the configured widths**

Run:

```bash
uv run python -m perf_pred.data.micro_adapter pure --machine magi_desktop --bins 32,64,128,1024
uv run python -m perf_pred.data.micro_adapter pure --machine magi_tp --bins 32,64,128,1024
uv run python -m perf_pred.data.micro_adapter hybrid --machine magi_desktop --bins 32,128,1024
uv run python -m perf_pred.data.micro_adapter hybrid --machine magi_tp --bins 32,128,1024
```

Expected: each command prints a JSON summary with the same config count as before.

- [ ] **Step 2: Verify the new keys exist**

Run:

```bash
uv run python - <<'PY'
import numpy as np
from pathlib import Path
for machine in ("magi_tp", "magi_desktop"):
    h = sorted((Path("data/demo/micro_npz") / machine).glob("hybrid_cfg*.npz"))[0]
    z = np.load(h, allow_pickle=True)
    assert z["rates1024"].shape == (7, 1024), h
    p = sorted((Path("data/demo/micro_npz") / machine).glob("bit_scan_cfg*.npz"))[0]
    z = np.load(p, allow_pickle=True)
    assert z["rates64"].shape == (7, 64), p
print("ok")
PY
```

- [ ] **Step 3: Smoke-run the staged pipeline with a tiny config**

Create `/tmp/opencode/smoke.toml` from the real config with `stage_epochs = [1, 1, 1]`, `stage_hybrid_frac = [1.0, 0.5, 0.0]`, `folds = 2`, `modes = ["attn"]`, `min_pairs_per_size = 1`, then:

```bash
uv run python -m perf_pred.training.train --config /tmp/opencode/smoke.toml --stamp 20261208T000000Z --run-root /tmp/opencode/experiments
```

Expected: the run completes, writes `report.json`, and each fold reports `test_sizes: ["ref"]`.

- [ ] **Step 4: Run the full suite one final time**

Run: `uv run pytest -v`

Expected: PASS.

- [ ] **Step 5: Commit any fix the smoke run required**

```bash
git add -A
git commit -m "fix(training): repair staged smoke run"
```

---

## Review Focus

- A run whose width is below `patch` (for example 32 bins with `patch=4` is fine, but a future width below 4) must not crash the patch convolution.
- A model built for `tokens=256` must accept `T=1024` and `T=2048` without rebuilding positional parameters.
- A fold must never see the held-out benchmark's `train`/`test` size during pretraining.
- A pretraining size with too few usable pairs must be skipped, not silently mixed into `ref` counting.
- A missing npz width must raise a message naming the missing key and the rebuild command, not a bare `KeyError`.
