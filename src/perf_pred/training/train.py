"""End-to-end training: hybrid + big in one loop, per-mode comparison, report.

Each run owns experiments/<model>/<stamp>-<slug>/ with config.json, run.json,
checkpoints, tb/ and report.md.  This module is the only training entry.  The
translator's probe cross-attention is trained by the translation loss alone;
there is no separate ranker and no auxiliary objective.

Stage 0 pretrains on hybrid pairs once per mode.  Every fold then runs the
configured pretraining stages on hybrid plus non-held-out ``train``/``test``
pairs, and a final ref-only stage inside benchmark-level k-fold
cross-validation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from perf_pred.config import (
    build_cfg,
    default_stamp,
    load_run_config,
    run_dir as run_path,
    write_config_snapshot,
    write_run_meta,
)
from perf_pred.data.channels import CHANNELS
from perf_pred.data.corpus import (
    DST_MACHINE,
    SRC_MACHINE,
    load_pairs_corpus,
    load_probe_bank,
)
from perf_pred.data.dataset import load_pairs, pair_mask
from perf_pred.data.prep import build_manifest
from perf_pred.data.probe_library import build_library, load_library
from perf_pred.data.progress import to_progress
from perf_pred.data.schemas import Pair, SeriesPair
from perf_pred.models.baselines import fit_affine, identity
from perf_pred.models.transformer import ProgressTransformer, reconstruct
from perf_pred.models.variants import BASELINES, TRAINED_VARIANTS, VARIANTS
from perf_pred.training.datasets import (
    PairDataset,
    condition_vector,
    full_batch,
    loader,
)
from perf_pred.training.losses import demo_loss
from perf_pred.training.metrics import _pred_from_series, metrics


@dataclass
class RunCfg:
    model: str = "transformer"
    slug: str = "end2end"
    stamp: str | None = None
    config_file: Path | None = None
    run_root: Path = Path("experiments")
    stage_epochs: tuple[int, ...] = (30, 60, 90, 150)
    stage_hybrid_frac: tuple[float, ...] = (1.0, 0.6, 0.3, 0.0)
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    lam: float = 0.1
    stage2_lr: float = 1e-4
    folds: int = 4
    seed: int = 42
    bins: dict[str, int] = field(
        default_factory=lambda: {
            "hybrid": 1024,
            "train": 1024,
            "ref": 1024,
            "test": 1024,
            "probe": 64,
        }
    )
    tokens: int = 256
    patch: int = 4
    min_rows_per_bin: float = 2.0
    pretrain_sizes: tuple[str, ...] = ("train", "test")
    min_pairs_per_size: int = 6
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 1
    dropout: float = 0.05
    warmup_epochs: int = 2
    window: int = 0
    stem_channels: int = 32
    probe_hidden: int = 24
    npz: Path = Path("data/demo/micro_npz")
    processed: Path = Path("data/processed")
    library: Path = Path("data/demo/probe_library.json")
    raw_desktop: Path = (
        Path.home() / "CODE/perf_data/data/raw/magi_desktop/gcc16_native_base"
    )
    noise_benchmarks: tuple[str, ...] = ("505.mcf_r",)
    modes: tuple[str, ...] = TRAINED_VARIANTS


@dataclass
class Report:
    path: str
    history: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# data


def _split(items: list, n_test: int, n_val: int, seed: int):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(items)))
    test = [items[i] for i in order[:n_test]]
    val = [items[i] for i in order[n_test : n_test + n_val]]
    train = [items[i] for i in order[n_test + n_val :]]
    return train, val, test


def _plan(pair: SeriesPair) -> list[tuple[int, tuple[int, ...]]]:
    comp = pair.src_meta.get("composition") or {}
    return [(s["fn"], tuple(s["params"])) for s in comp.get("segments", [])]


def _check_plans(pairs: list[SeriesPair]) -> None:
    """Refuse to train if the two machines executed different segment plans."""
    bad = []
    for p in pairs:
        swapped = SeriesPair(
            src=p.dst,
            dst=p.src,
            bench=p.bench,
            src_meta=p.dst_meta,
            dst_meta=p.src_meta,
        )
        if _plan(p) != _plan(swapped):
            bad.append(p.bench)
    if bad:
        raise SystemExit(
            f"{len(bad)} hybrid pairs have mismatched segment plans across machines "
            f"(e.g. {bad[:3]}); re-collect with the fixed binary before training"
        )


def _load_data(cfg: RunCfg) -> dict:
    library = (
        load_library(cfg.library)
        if cfg.library.exists()
        else build_library(cfg.library)
    )
    probes, missing = load_probe_bank(
        cfg.npz, library, DST_MACHINE, T_m=cfg.bins["probe"]
    )
    hybrid = load_pairs_corpus(cfg.npz, hybrid=True, T=cfg.bins["hybrid"])
    if not hybrid:
        raise SystemExit("no hybrid pairs; run the hybrid adapter for both machines")
    _check_plans(hybrid)
    manifest = build_manifest(
        cfg.processed,
        sizes=("ref", "train", "test"),
        bins=cfg.bins,
        min_rows_per_bin=cfg.min_rows_per_bin,
    )
    big = [p for p in load_pairs(manifest, cfg.processed, bins=cfg.bins) if p.benchmark]
    return {
        "hybrid": hybrid,
        "big": big,
        "probes": probes,
        "library": library,
        "probe_missing": missing,
    }


def _splits(cfg: RunCfg, data: dict) -> dict:
    hybrid = data["hybrid"]
    n_test = min(36, max(1, len(hybrid) // 5))
    n_val = min(24, max(1, len(hybrid) // 5))
    h_train, h_val, h_test = _split(hybrid, n_test, n_val, cfg.seed)
    if any(not x for x in (h_train, h_val, h_test)):
        raise SystemExit(
            f"hybrid split is empty (train/val/test = "
            f"{[len(h_train), len(h_val), len(h_test)]}); need more pairs"
        )
    ref = [p for p in data["big"] if p.size == "ref"]
    return {
        **data,
        "ref": ref,
        "h_train": h_train,
        "h_val": h_val,
        "h_test": h_test,
    }


def _cv_folds(pairs: list[Pair], folds: int, seed: int):
    """Benchmark-level folds so ref/test sizes of one program never straddle."""
    benches = sorted({p.benchmark for p in pairs})
    if folds < 2 or folds > len(benches):
        raise SystemExit(
            f"folds={folds} needs 2..{len(benches)} distinct big benchmarks"
        )
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(benches)))
    chunks = np.array_split(order, folds)
    out = []
    for chunk in chunks:
        test_b = {benches[int(i)] for i in chunk}
        test = [p for p in pairs if p.benchmark in test_b]
        train = [p for p in pairs if p.benchmark not in test_b]
        out.append((train, test))
    return out


# --------------------------------------------------------------------------- #
# tensors and modes


def _expand_probes(probes: torch.Tensor, b: int) -> torch.Tensor:
    return probes.unsqueeze(0).expand(b, -1, -1, -1)


def _forward(model, batch: dict[str, torch.Tensor], mode: str, probe_mask=None):
    probes = (
        _expand_probes(batch["probes"], batch["x"].shape[0]) if mode != "off" else None
    )
    dr, dd, attn = model(
        batch["x"], batch["cond"], probes, mode=mode, probe_mask=probe_mask
    )
    return reconstruct(batch["x"], dr, dd), attn


def _slice(batch: dict[str, torch.Tensor], i: int) -> dict[str, torch.Tensor]:
    """One sample of a full batch; the probe bank stays whole."""
    out = {
        k: v[i : i + 1]
        for k, v in batch.items()
        if k in ("x", "cond", "gr", "gd", "mask")
    }
    out["probes"] = batch["probes"]
    return out


def _loss(model, batch, mode, cfg: RunCfg):
    (pr, pd), _ = _forward(model, batch, mode)
    loss, _, _ = demo_loss(
        pr, pd, batch["gr"], batch["gd"], lam=cfg.lam, weight=batch["mask"]
    )
    return loss


def _param_groups(model):
    """Keep weight decay away from the probe path.

    The probe path (cross-attention projections, probe encoder, positional
    embedding) gets much smaller gradients than the output heads.  Decaying it
    pulls the query/key projections to zero, which makes attention uniform
    before it can learn a selection.
    """
    no_decay = list(model.probe_enc.parameters()) + [model.pos]
    for block in model.blocks:
        no_decay += list(block.cross.parameters())
    ids = {id(p) for p in no_decay}
    main = [p for p in model.parameters() if id(p) not in ids]
    return main, no_decay


def _make_optimizer(model, cfg: RunCfg, lr: float | None = None):
    main, no_decay = _param_groups(model)
    groups = [{"params": main, "weight_decay": cfg.weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.Adam(groups, lr=cfg.lr if lr is None else lr), main + no_decay


def _warmup_scale(epoch: int, warmup_epochs: int) -> float:
    """Linear warmup from 1/warmup to 1.0 over the first epochs."""
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, (epoch + 1) / warmup_epochs)


def _attention(model, batch, probe_mask=None):
    """Mean probe attention over bins for one sample: (L,)."""
    (_, _), attn = _forward(model, batch, "attn", probe_mask)
    if attn is None:
        raise ValueError("attention is only available in attn mode")
    return attn.mean(dim=1)[0]


def _new_model(cfg: RunCfg) -> ProgressTransformer:
    return ProgressTransformer(
        cond_dim=40,
        tokens=cfg.tokens,
        patch=cfg.patch,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        stem_channels=cfg.stem_channels,
        probe_hidden=cfg.probe_hidden,
        window=cfg.window,
    )


def _cycle(loader_):
    """Repeat a loader forever without materializing another epoch."""
    while True:
        for batch in loader_:
            yield batch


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
    bad = set(cfg.pretrain_sizes) - {"train", "test"}
    if bad:
        raise SystemExit(
            f"pretrain_sizes may only name train/test, got {sorted(bad)}"
        )


def _fit_stage(
    cfg: RunCfg,
    model,
    variant,
    hybrid_ds: PairDataset | None,
    big_ds: PairDataset | None,
    epochs: int,
    hybrid_frac: float,
    lr: float,
    writer: SummaryWriter,
    tag: str,
    stage: int = 0,
    h_val_ds: PairDataset | None = None,
) -> dict:
    """Train one stage, mixing hybrid and big batches by ``hybrid_frac``."""
    opt, params = _make_optimizer(model, cfg, lr=lr)
    steps = math.ceil(len(hybrid_ds) / cfg.batch_size) if hybrid_ds is not None else 0
    if big_ds is not None:
        steps = max(steps, math.ceil(len(big_ds) / cfg.batch_size))
    steps = max(1, steps)
    hybrid_steps = int(hybrid_frac * steps + 0.5) if hybrid_ds is not None else 0
    if big_ds is None or hybrid_frac >= 1.0:
        hybrid_steps = steps if hybrid_ds is not None else 0
    if hybrid_steps and (hybrid_ds is None or not len(hybrid_ds)):
        raise SystemExit(f"{tag}: no hybrid pairs for a hybrid step")
    if steps > hybrid_steps and (big_ds is None or not len(big_ds)):
        raise SystemExit(f"{tag}: no big pairs for a big step")
    h_val_b = (
        full_batch(h_val_ds)
        if h_val_ds is not None and len(h_val_ds)
        else None
    )
    print(
        f"[{variant.name}] {tag} start {len(hybrid_ds) if hybrid_ds else 0} hybrid"
        f" + {len(big_ds) if big_ds else 0} big"
        f" | epochs {epochs} batch {cfg.batch_size}",
        flush=True,
    )
    history = []
    for epoch in range(epochs):
        t_epoch = time.perf_counter()
        epoch_lr = lr * _warmup_scale(epoch, cfg.warmup_epochs)
        for group in opt.param_groups:
            group["lr"] = epoch_lr
        model.train()
        hgen = (
            _cycle(
                loader(
                    hybrid_ds,
                    cfg.batch_size,
                    shuffle=True,
                    seed=cfg.seed + epoch,
                )
            )
            if hybrid_ds is not None
            else None
        )
        bgen = (
            _cycle(
                loader(
                    big_ds,
                    cfg.batch_size,
                    shuffle=True,
                    seed=cfg.seed + epoch + 7919,
                )
            )
            if big_ds is not None
            else None
        )
        hsum = bsum = 0.0
        hsteps = bsteps = 0
        bar = tqdm(
            range(steps),
            desc=f"{variant.name} {tag} e{epoch:03d}",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for step in bar:
            use_hybrid = step < hybrid_steps
            batch = next(hgen) if use_hybrid else next(bgen)
            loss = _loss(model, batch, variant.probes, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            n = batch["x"].shape[0]
            if use_hybrid:
                hsum += float(loss.detach()) * n
                hsteps += 1
            else:
                bsum += float(loss.detach()) * n
                bsteps += 1
            bar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        hv = None
        ent = None
        model.eval()
        if h_val_b is not None:
            with torch.no_grad():
                hv = float(_loss(model, h_val_b, variant.probes, cfg))
            if variant.probes == "attn":
                with torch.no_grad():
                    (_, _), attn = _forward(model, h_val_b, "attn")
                ent = float(-(attn * torch.log(attn + 1e-8)).sum(-1).mean())
        htrain = hsum / max(1, hsteps * cfg.batch_size)
        btrain = bsum / max(1, bsteps * cfg.batch_size)
        writer.add_scalar(f"{tag}/{variant.name}/lr", epoch_lr, epoch)
        if hsteps:
            writer.add_scalar(f"{tag}/{variant.name}/hybrid_train", htrain, epoch)
        if bsteps:
            writer.add_scalar(f"{tag}/{variant.name}/big_train", btrain, epoch)
        if hv is not None:
            writer.add_scalar(f"{tag}/{variant.name}/hybrid_val", hv, epoch)
        history.append(
            {
                "stage": stage,
                "epoch": epoch,
                "hybrid_train": htrain if hsteps else None,
                "big_train": btrain if bsteps else None,
                "hybrid_val": hv,
                "lr": epoch_lr,
                "probe_entropy": ent,
                "hybrid_steps": hsteps,
                "big_steps": bsteps,
            }
        )
        elapsed = time.perf_counter() - t_epoch
        line = f"[{variant.name}] {tag} e{epoch:03d}/{epochs}"
        if hsteps:
            line += f" | h_tr {htrain:.4f}"
        if bsteps:
            line += f" | b_tr {btrain:.4f}"
        if hv is not None:
            line += f" | h_val {hv:.4f}"
        if ent is not None:
            line += f" | H {ent:.3f}"
        print(f"{line} | {elapsed:.1f}s", flush=True)
    model.eval()
    print(f"[{variant.name}] {tag} done: {len(history)} epochs", flush=True)
    return {"model": model, "epochs_run": len(history), "history": history}


# --------------------------------------------------------------------------- #
# evaluation


def _mode_metrics(model, mode, full, pairs) -> dict:
    acc = []
    for i, p in enumerate(pairs):
        batch = _slice(full, i)
        with torch.no_grad():
            (pr, pd), _ = _forward(model, batch, mode)
        pred = SimpleNamespace(
            rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
            durations=torch.exp(pd[0]).numpy(),
        )
        acc.append(metrics(pred, _pred_from_series(p.dst), pair_mask(p.dst)))
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}


def _drop_test(model, full, pairs) -> dict:
    n_probes = full["probes"].shape[0]
    full_rmse, top, bottom = [], [], []
    for i, p in enumerate(pairs):
        batch = _slice(full, i)
        gt = _pred_from_series(p.dst)
        mask = pair_mask(p.dst)
        with torch.no_grad():
            w = _attention(model, batch)
        scores = {}
        for name, pick in (
            ("full", None),
            ("drop_top", int(torch.argmax(w))),
            ("drop_bottom", int(torch.argmin(w))),
        ):
            probe_mask = None
            if pick is not None:
                probe_mask = torch.zeros(
                    1, n_probes, dtype=torch.bool, device=batch["x"].device
                )
                probe_mask[0, pick] = True
            with torch.no_grad():
                (pr, pd), _ = _forward(model, batch, "attn", probe_mask)
            pred = SimpleNamespace(
                rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
                durations=torch.exp(pd[0]).numpy(),
            )
            scores[name] = metrics(pred, gt, mask)["log1p_rmse"]
        full_rmse.append(scores["full"])
        top.append(scores["drop_top"] - scores["full"])
        bottom.append(scores["drop_bottom"] - scores["full"])
    return {
        "full_rmse": float(np.mean(full_rmse)),
        "drop_top_delta": float(np.mean(top)),
        "drop_bottom_delta": float(np.mean(bottom)),
        "drop_top_worse_frac": float(np.mean(np.array(top) > np.array(bottom))),
        "n": len(pairs),
    }


def _weight_report(model, full, pairs, library) -> dict:
    names = [p.get("name", str(i)) for i, p in enumerate(library["probes"])]
    rows, entropies = {}, []
    top1 = {n: 0 for n in names}
    for i, p in enumerate(pairs):
        batch = _slice(full, i)
        with torch.no_grad():
            w = _attention(model, batch)
        entropies.append(float(-(w * torch.log(w + 1e-8)).sum()))
        top1[names[int(torch.argmax(w))]] += 1
        rows[f"{p.benchmark}/{p.size}"] = [float(x) for x in w]
    return {
        "n_probes": len(names),
        "entropy_mean": float(np.mean(entropies)) if entropies else None,
        "entropy_min": float(np.min(entropies)) if entropies else None,
        "top1_counts": {k: v for k, v in top1.items() if v},
        "per_benchmark": rows,
    }


def _noise_floor(cfg: RunCfg) -> dict | None:
    acc = []
    for bench in cfg.noise_benchmarks:
        base = cfg.raw_desktop / bench / "ref"
        if not base.exists():
            continue

        def single_runs(rep: str, base: Path = base) -> list[Path]:
            return [
                d
                for d in sorted(base.glob(f"*_{rep}"))
                if "rate_single" in d.name and (d / "stat.csv").exists()
            ]

        if not single_runs("r01") or not single_runs("r02"):
            continue
        dfs = {}
        for rep in ("r01", "r02"):
            dfs[rep] = pl.concat(
                [pl.read_csv(d / "stat.csv") for d in single_runs(rep)]
            )
        a = to_progress(dfs["r01"], CHANNELS, cfg.bins["ref"])
        b = to_progress(dfs["r02"], CHANNELS, cfg.bins["ref"])
        acc.append(metrics(_pred_from_series(a), _pred_from_series(b), pair_mask(b)))
    if not acc:
        return None
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}


# --------------------------------------------------------------------------- #
# orchestration


def _weighted_mean(rows: list[dict], key: str) -> float:
    total = sum(r["n_test"] for r in rows)
    return sum(r["metrics"][key] * r["n_test"] for r in rows) / total


def _pretrain_subset(
    use: list[Pair], sizes: list[str], held: set[str]
) -> list[Pair]:
    """Pairs a fold may pretrain on: right size, benchmark not held out."""
    return [p for p in use if p.size in sizes and p.benchmark not in held]


def _pretrain_provenance(pairs: list[Pair]) -> dict:
    return {
        "n_pretrain": len(pairs),
        "pretrain_sizes": sorted({p.size for p in pairs}),
        "pretrain_benchmarks": sorted({p.benchmark for p in pairs}),
    }


def run(cfg: RunCfg, data: dict | None = None) -> Report:
    _validate_stages(cfg)
    stamp = cfg.stamp or default_stamp()
    run_id = f"{stamp}-{cfg.slug}"
    run_dir = run_path(cfg.run_root, cfg.model, cfg.slug, stamp)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    write_config_snapshot(run_dir, cfg)
    run_meta = write_run_meta(run_dir, cfg, cfg.config_file)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    split = _splits(cfg, data if data is not None else _load_data(cfg))
    cond = condition_vector()
    probes = split["probes"]
    counts = Counter(p.size for p in split["big"])
    pretrain_sizes = [
        s for s in cfg.pretrain_sizes if counts.get(s, 0) >= cfg.min_pairs_per_size
    ]
    skipped = [s for s in cfg.pretrain_sizes if s not in pretrain_sizes]
    use = [p for p in split["big"] if p.size == "ref" or p.size in pretrain_sizes]
    ref = [p for p in use if p.size == "ref"]
    folds = _cv_folds(ref, cfg.folds, cfg.seed)
    h_tr_ds = PairDataset(
        split["h_train"], cond, probes=probes, library=split["library"]
    )
    h_val_ds = PairDataset(split["h_val"], cond, probes=probes)

    # Baselines see the same pooled ref-program test set as the CV model.
    rows, train, cv, drops = {}, {}, {}, {}
    affine = fit_affine(split["h_train"]) if "affine" in BASELINES else None
    for name in BASELINES:
        fold_rows, acc = [], []
        for fold_index, (fold_train_ref, fold_test_ref) in enumerate(folds):
            fold_acc = []
            held = {p.benchmark for p in fold_test_ref}
            fold_pre = _pretrain_subset(use, pretrain_sizes, held)
            for p in fold_test_ref:
                pair = Pair(
                    src=p.src,
                    dst=p.dst,
                    cond=cond,
                    benchmark=p.benchmark,
                    size=p.size,
                )
                pred = identity(pair) if name == "identity" else affine.predict(pair)
                fold_acc.append(
                    metrics(pred, _pred_from_series(p.dst), pair_mask(p.dst))
                )
            acc += fold_acc
            fold_rows.append(
                {
                    "fold": fold_index,
                    "n_train": len(fold_train_ref),
                    "n_test": len(fold_test_ref),
                    "test_sizes": sorted({p.size for p in fold_test_ref}),
                    "test_benchmarks": sorted({p.benchmark for p in fold_test_ref}),
                    **_pretrain_provenance(fold_pre),
                    "metrics": {
                        k: float(np.mean([m[k] for m in fold_acc])) for k in fold_acc[0]
                    },
                    "history": [],
                }
            )
        rows[name] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}
        rows[f"{name}_std"] = {
            k: float(
                np.sqrt(
                    sum(
                        r["n_test"] * (r["metrics"][k] - rows[name][k]) ** 2
                        for r in fold_rows
                    )
                    / sum(r["n_test"] for r in fold_rows)
                )
            )
            for k in acc[0]
        }
        cv[name] = fold_rows

    h_test = full_batch(
        PairDataset(split["h_test"], cond, probes=probes, library=split["library"])
    )
    hybrid_test = {}

    for mode_index, name in enumerate(cfg.modes, start=1):
        if name not in VARIANTS:
            raise ValueError(
                f"unknown variant {name!r}; choose from {sorted(VARIANTS)}"
            )
        variant = VARIANTS[name]
        if not variant.trainable:
            continue
        print(f"=== mode {name} ({mode_index}/{len(cfg.modes)}) ===", flush=True)
        out = _fit_stage(
            cfg,
            _new_model(cfg),
            variant,
            h_tr_ds,
            None,
            cfg.stage_epochs[0],
            1.0,
            cfg.lr,
            writer,
            "stage0",
            stage=0,
            h_val_ds=h_val_ds,
        )
        base_model = out["model"]
        torch.save(
            {"model": base_model.state_dict()},
            run_dir / "checkpoints" / f"end2end_{name}.pt",
        )

        fold_rows = []
        for fold_index, (fold_train_ref, fold_test_ref) in enumerate(folds):
            model = copy.deepcopy(base_model)
            held = {p.benchmark for p in fold_test_ref}
            fold_pre = _pretrain_subset(use, pretrain_sizes, held)
            history = []
            for s in range(1, len(cfg.stage_epochs) - 1):
                ds = PairDataset(fold_pre, cond, probes=probes) if fold_pre else None
                got = _fit_stage(
                    cfg,
                    model,
                    variant,
                    h_tr_ds,
                    ds,
                    cfg.stage_epochs[s],
                    cfg.stage_hybrid_frac[s],
                    cfg.lr,
                    writer,
                    f"fold{fold_index}/stage{s}",
                    stage=s,
                    h_val_ds=h_val_ds,
                )
                model = got["model"]
                history += got["history"]
            ref_ds = PairDataset(fold_train_ref, cond, probes=probes)
            last = len(cfg.stage_epochs) - 1
            got = _fit_stage(
                cfg,
                model,
                variant,
                None,
                ref_ds,
                cfg.stage_epochs[last],
                0.0,
                cfg.stage2_lr,
                writer,
                f"fold{fold_index}/stage{last}",
                stage=last,
            )
            model = got["model"]
            history += got["history"]
            batch = full_batch(PairDataset(fold_test_ref, cond, probes=probes))
            fold_rows.append(
                {
                    "fold": fold_index,
                    "n_train": len(fold_train_ref),
                    "n_test": len(fold_test_ref),
                    "test_sizes": sorted({p.size for p in fold_test_ref}),
                    "test_benchmarks": sorted({p.benchmark for p in fold_test_ref}),
                    **_pretrain_provenance(fold_pre),
                    "metrics": _mode_metrics(
                        model, variant.probes, batch, fold_test_ref
                    ),
                    "history": history,
                }
            )
            torch.save(
                {"model": model.state_dict()},
                run_dir / "checkpoints" / f"fold{fold_index}_{name}.pt",
            )

        keys = fold_rows[0]["metrics"].keys()
        rows[name] = {k: _weighted_mean(fold_rows, k) for k in keys}
        rows[f"{name}_std"] = {
            k: float(
                np.sqrt(
                    sum(
                        r["n_test"] * (r["metrics"][k] - rows[name][k]) ** 2
                        for r in fold_rows
                    )
                    / sum(r["n_test"] for r in fold_rows)
                )
            )
            for k in keys
        }
        cv[name] = fold_rows
        all_ref = full_batch(PairDataset(ref, cond, probes=probes))
        hybrid_test[name] = _mode_metrics(
            base_model, variant.probes, h_test, split["h_test"]
        )
        train[name] = out
        if variant.probes == "attn":
            drops[name] = _drop_test(base_model, all_ref, ref)
            wrep = _weight_report(base_model, all_ref, ref, split["library"])
            (run_dir / "checkpoints" / "probe_weights.json").write_text(
                json.dumps(wrep, indent=2)
            )

    noise = _noise_floor(cfg)
    audit = None
    audit_path = Path("data/demo/probe_audit.json")
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())

    report = {
        "run_id": run_id,
        "model": cfg.model,
        "slug": cfg.slug,
        "git": run_meta["git"],
        "direction": f"{SRC_MACHINE} -> {DST_MACHINE}",
        "counts": {
            "hybrid": len(split["hybrid"]),
            "big": len(split["big"]),
            "ref": len(ref),
            "pretrain_pairs": len(use) - len(ref),
            "sizes": dict(counts),
            "pretrain_sizes": pretrain_sizes,
            "skipped_pretrain_sizes": skipped,
            "bins": cfg.bins,
            "stage_epochs": list(cfg.stage_epochs),
            "stage_hybrid_frac": list(cfg.stage_hybrid_frac),
            "folds": len(folds),
            "split": {
                "hybrid": [
                    len(split["h_train"]),
                    len(split["h_val"]),
                    len(split["h_test"]),
                ],
            },
            "probe_missing": split.get("probe_missing", []),
        },
        "stage0": {
            name: {
                "epochs_run": t["epochs_run"],
                "history": t["history"],
            }
            for name, t in train.items()
        },
        "folds": cv,
        "heldout": rows,
        "hybrid_test": hybrid_test,
        "drop": drops,
        "weights": _weight_report(
            train["attn"]["model"],
            full_batch(PairDataset(ref, cond, probes=probes)),
            ref,
            split["library"],
        )
        if "attn" in train
        else None,
        "noise_floor": noise,
        "audit": audit,
        "big_test_benchmarks": sorted({p.benchmark for p in ref}),
        "big_val_benchmarks": [],
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    (run_dir / "report.md").write_text(_markdown(report))
    writer.close()
    return Report(
        path=str(run_dir / "report.md"),
        history={k: v["history"] for k, v in train.items()},
        metrics=rows,
    )


def _markdown(r: dict) -> str:
    cols = [
        "log1p_rmse",
        "total_count_logratio",
        "duration_log_rmse",
        "runtime_logratio",
        "shape_kl",
    ]
    lines = [
        "# End-to-end probe-attention transformer report",
        "",
        f"run_id: {r['run_id']}",
        f"model: {r['model']}/{r['slug']}"
        + (
            f" (code {r['git']['short']}{' dirty' if r['git']['dirty'] else ''})"
            if r.get("git")
            else ""
        ),
        f"direction: {r['direction']}",
        (
            f"hybrid {r['counts']['hybrid']} (train/val/test "
            f"{r['counts']['split']['hybrid']}); "
            f"big ref {r['counts']['ref']} in {r['counts']['folds']}-fold CV"
        ),
        (
            f"bins {r['counts']['bins']}; stages {r['counts']['stage_epochs']}; "
            f"hybrid frac {r['counts']['stage_hybrid_frac']}; "
            f"pretrain sizes {r['counts']['pretrain_sizes']} "
            f"(skipped {r['counts']['skipped_pretrain_sizes']})"
        ),
        (
            "final ref stage: stage "
            f"{len(r['counts']['stage_epochs']) - 1} per fold"
        ),
        f"held-out benchmarks (every fold pooled): {r['big_test_benchmarks']}",
        "",
        "## Stage 0: hybrid pretraining",
        "| mode | epochs |",
        "|---|---|",
    ]
    for name, t in r["stage0"].items():
        lines.append(f"| {name} | {t['epochs_run']} |")
    n_folds = r["counts"]["folds"]
    lines += [
        "",
        f"## Ref held-out: {n_folds}-fold average",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, m in r["heldout"].items():
        if name.endswith("_std"):
            continue
        std = r["heldout"].get(f"{name}_std")
        cells = [f"{m[c]:.4f}" + (f" ± {std[c]:.4f}" if std else "") for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Hybrid held-out (log1p_rmse)"]
    for name, m in r["hybrid_test"].items():
        lines.append(f"- {name}: {m['log1p_rmse']:.4f}")
    if r.get("folds"):
        lines += ["", "## Per-fold big held-out"]
        for fold_index in range(n_folds):
            sample = next(iter(r["folds"].values()))[fold_index]
            benches = ", ".join(sample["test_benchmarks"])
            lines += [
                "",
                f"### Fold {fold_index}",
                (
                    f"benchmarks: {benches}; sizes: {sample['test_sizes']}; "
                    f"n_test: {sample['n_test']}"
                ),
                "",
                "| model | " + " | ".join(cols) + " |",
                "|---|" + "---|" * len(cols),
            ]
            for name, fold_rows in r["folds"].items():
                f = fold_rows[fold_index]
                lines.append(
                    f"| {name} | "
                    + " | ".join(f"{f['metrics'][c]:.4f}" for c in cols)
                    + " |"
                )
    if r["drop"]:
        lines += [
            "",
            "## Counterfactual probe drop",
            "| mode | full rmse | drop top-1 | drop bottom-1 | top worse frac |",
            "|---|---|---|---|---|",
        ]
        for mode, d in r["drop"].items():
            lines.append(
                f"| {mode} | {d['full_rmse']:.4f} | {d['drop_top_delta']:+.4f} | "
                f"{d['drop_bottom_delta']:+.4f} | {d['drop_top_worse_frac']:.2f} |"
            )
    if r.get("weights"):
        w = r["weights"]
        lines += [
            "",
            "## Probe attention",
            (
                f"entropy mean/min: {w['entropy_mean']:.3f}/{w['entropy_min']:.3f} "
                f"(uniform = {np.log(w['n_probes']):.3f})"
            ),
            f"top-1 counts: {w['top1_counts']}",
        ]
    if r.get("noise_floor"):
        lines += [
            "",
            (
                f"noise floor log1p_rmse: {r['noise_floor']['log1p_rmse']:.4f} "
                "(aggregated progress; bin-level variation is averaged out)"
            ),
        ]
    lines += [
        "",
        "## Limitations",
        "- One machine pair only; static conditioning is a fixed shift, not program information.",
        "- Composition shares are a prior, not a measured probe utility.",
        "- Big-program CV has one pair per benchmark for most programs; read per-benchmark deltas.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None, help="TOML run config")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--slug", type=str, default=None)
    ap.add_argument("--stamp", type=str, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override every stage with this epoch count",
    )
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--modes", type=str, default=None)
    args = ap.parse_args()

    if args.config is not None:
        meta, params = load_run_config(args.config)
        cfg = build_cfg(RunCfg, params)
        cfg.model, cfg.slug = str(meta["model"]), str(meta["slug"])
        cfg.config_file = args.config
    else:
        cfg = RunCfg()
    for name in ("model", "slug", "stamp", "run_root", "seed"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.epochs is not None:
        cfg.stage_epochs = tuple(args.epochs for _ in cfg.stage_epochs)
    if args.modes is not None:
        cfg.modes = tuple(args.modes.split(","))

    rep = run(cfg)
    print(json.dumps(rep.metrics, indent=2))
    print(f"report: {rep.path}")


if __name__ == "__main__":
    main()
