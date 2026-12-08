"""End-to-end training: hybrid + big in one loop, per-mode comparison, report.

Each run owns experiments/<model>/<stamp>-<slug>/ with config.json, run.json,
checkpoints, tb/ and report.md.  This module is the only training entry.  The
translator's probe cross-attention is trained by the translation loss alone;
there is no separate ranker and no auxiliary objective.

Stage 1 pretrains on hybrid pairs.  Stage 2 runs benchmark-level k-fold
cross-validation on the big programs, fine-tuning one copy per fold.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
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
    epochs: int = 150
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    lam: float = 0.1
    stage2_epochs: int = 150
    stage2_lr: float = 1e-4
    folds: int = 4
    seed: int = 42
    T: int = 128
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
    probes, missing = load_probe_bank(cfg.npz, library, DST_MACHINE)
    hybrid = load_pairs_corpus(cfg.npz, hybrid=True)
    if not hybrid:
        raise SystemExit("no hybrid pairs; run the hybrid adapter for both machines")
    _check_plans(hybrid)
    big = [
        p
        for p in load_pairs(build_manifest(cfg.processed), cfg.processed, cfg.T)
        if p.benchmark
    ]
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
    return {**data, "h_train": h_train, "h_val": h_val, "h_test": h_test}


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
        T=cfg.T,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        stem_channels=cfg.stem_channels,
        probe_hidden=cfg.probe_hidden,
        window=cfg.window,
    )


def _train_stage1(cfg: RunCfg, variant, split: dict, writer: SummaryWriter) -> dict:
    """Pretrain on hybrid pairs for a fixed number of epochs."""
    torch.manual_seed(cfg.seed)
    probes = torch.as_tensor(split["probes"], dtype=torch.float32)
    cond = condition_vector()
    library = split["library"]
    model = _new_model(cfg)
    opt, params = _make_optimizer(model, cfg)
    h_tr = PairDataset(split["h_train"], cond, probes=probes, library=library)
    h_va_b = full_batch(PairDataset(split["h_val"], cond, probes=probes))
    print(
        f"[{variant.name}] stage1 start {len(h_tr)} hybrid"
        f" | epochs {cfg.epochs} batch {cfg.batch_size}",
        flush=True,
    )
    history = []
    for epoch in range(cfg.epochs):
        t_epoch = time.perf_counter()
        lr = cfg.lr * _warmup_scale(epoch, cfg.warmup_epochs)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        hsum, hsteps = 0.0, 0
        hbar = tqdm(
            loader(h_tr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch),
            desc=f"{variant.name} s1 e{epoch:03d} hybrid",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for batch in hbar:
            loss = _loss(model, batch, variant.probes, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hsum += float(loss.detach()) * batch["x"].shape[0]
            hsteps += 1
            hbar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        model.eval()
        with torch.no_grad():
            hv = float(_loss(model, h_va_b, variant.probes, cfg))
        ent = None
        if variant.probes == "attn":
            with torch.no_grad():
                (_, _), attn = _forward(model, h_va_b, "attn")
            ent = float(-(attn * torch.log(attn + 1e-8)).sum(-1).mean())
            writer.add_scalar(f"stage1/{variant.name}/probe_entropy", ent, epoch)
        writer.add_scalar(
            f"stage1/{variant.name}/hybrid_train", hsum / max(1, len(h_tr)), epoch
        )
        writer.add_scalar(f"stage1/{variant.name}/hybrid_val", hv, epoch)
        writer.add_scalar(f"stage1/{variant.name}/lr", lr, epoch)
        history.append(
            {
                "epoch": epoch,
                "hybrid_train": hsum / max(1, len(h_tr)),
                "hybrid_val": hv,
                "lr": lr,
                "probe_entropy": ent,
                "hybrid_steps": hsteps,
            }
        )
        elapsed = time.perf_counter() - t_epoch
        line = (
            f"[{variant.name}] stage1 e{epoch:03d}/{cfg.epochs}"
            f" | h_tr {hsum / max(1, len(h_tr)):.4f} h_val {hv:.4f}"
        )
        if ent is not None:
            line += f" | H {ent:.3f}"
        print(f"{line} | {elapsed:.1f}s", flush=True)
    model.eval()
    print(f"[{variant.name}] stage1 done: {len(history)} epochs", flush=True)
    return {"model": model, "epochs_run": len(history), "history": history}


def _fine_tune(
    cfg: RunCfg, base_model, variant, train_ds: PairDataset, fold: int, writer
) -> dict:
    """Fine-tune a copy of the pretrained model on one big-program fold."""
    model = copy.deepcopy(base_model)
    opt, params = _make_optimizer(model, cfg, lr=cfg.stage2_lr)
    history = []
    for epoch in range(cfg.stage2_epochs):
        t_epoch = time.perf_counter()
        model.train()
        bsum, bsteps = 0.0, 0
        bbar = tqdm(
            loader(train_ds, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch),
            desc=f"{variant.name} f{fold} e{epoch:03d} big",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for batch in bbar:
            loss = _loss(model, batch, variant.probes, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            bsum += float(loss.detach()) * batch["x"].shape[0]
            bsteps += 1
            bbar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        writer.add_scalar(
            f"stage2/{variant.name}_fold{fold}/big_train",
            bsum / max(1, len(train_ds)),
            epoch,
        )
        history.append(
            {
                "epoch": epoch,
                "big_train": bsum / max(1, len(train_ds)),
                "big_steps": bsteps,
            }
        )
        elapsed = time.perf_counter() - t_epoch
        print(
            f"[{variant.name}] fold{fold} e{epoch:03d}/{cfg.stage2_epochs}"
            f" | b_tr {bsum / max(1, len(train_ds)):.4f} | {elapsed:.1f}s",
            flush=True,
        )
    model.eval()
    print(
        f"[{variant.name}] fold{fold} done: {len(history)} epochs",
        flush=True,
    )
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
        a = to_progress(dfs["r01"], CHANNELS, cfg.T)
        b = to_progress(dfs["r02"], CHANNELS, cfg.T)
        acc.append(metrics(_pred_from_series(a), _pred_from_series(b), pair_mask(b)))
    if not acc:
        return None
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}


# --------------------------------------------------------------------------- #
# orchestration


def _weighted_mean(rows: list[dict], key: str) -> float:
    total = sum(r["n_test"] for r in rows)
    return sum(r["metrics"][key] * r["n_test"] for r in rows) / total


def run(cfg: RunCfg, data: dict | None = None) -> Report:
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
    folds = _cv_folds(split["big"], cfg.folds, cfg.seed)

    # Baselines see the same pooled big-program test set as the CV model.
    rows, train, cv, drops = {}, {}, {}, {}
    affine = fit_affine(split["h_train"]) if "affine" in BASELINES else None
    for name in BASELINES:
        fold_rows, acc = [], []
        for fold_index, (_, fold_test) in enumerate(folds):
            fold_acc = []
            for p in fold_test:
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
                    "n_train": len(split["big"]) - len(fold_test),
                    "n_test": len(fold_test),
                    "test_benchmarks": sorted({p.benchmark for p in fold_test}),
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
        out = _train_stage1(cfg, variant, split, writer)
        base_model = out["model"]
        torch.save(
            {"model": base_model.state_dict()},
            run_dir / "checkpoints" / f"end2end_{name}.pt",
        )

        fold_rows = []
        for fold_index, (fold_train, fold_test) in enumerate(folds):
            train_ds = PairDataset(fold_train, cond, probes=probes)
            ft = _fine_tune(cfg, base_model, variant, train_ds, fold_index, writer)
            model = ft["model"]
            batch = full_batch(PairDataset(fold_test, cond, probes=probes))
            fold_rows.append(
                {
                    "fold": fold_index,
                    "n_train": len(fold_train),
                    "n_test": len(fold_test),
                    "test_benchmarks": sorted({p.benchmark for p in fold_test}),
                    "metrics": _mode_metrics(model, variant.probes, batch, fold_test),
                    "history": ft["history"],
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
        all_big = full_batch(PairDataset(split["big"], cond, probes=probes))
        hybrid_test[name] = _mode_metrics(
            base_model, variant.probes, h_test, split["h_test"]
        )
        train[name] = out
        if variant.probes == "attn":
            drops[name] = _drop_test(base_model, all_big, split["big"])
            wrep = _weight_report(base_model, all_big, split["big"], split["library"])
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
        "stage1": {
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
            full_batch(PairDataset(split["big"], cond, probes=probes)),
            split["big"],
            split["library"],
        )
        if "attn" in train
        else None,
        "noise_floor": noise,
        "audit": audit,
        "big_test_benchmarks": sorted({p.benchmark for p in split["big"]}),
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
            f"big {r['counts']['big']} in {r['counts']['folds']}-fold CV"
        ),
        f"held-out benchmarks (every fold pooled): {r['big_test_benchmarks']}",
        "",
        "## Stage 1: hybrid pretraining",
        "| mode | epochs |",
        "|---|---|",
    ]
    for name, t in r["stage1"].items():
        lines.append(f"| {name} | {t['epochs_run']} |")
    n_folds = r["counts"]["folds"]
    lines += [
        "",
        f"## Big held-out: {n_folds}-fold average",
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
                f"benchmarks: {benches}; n_test: {sample['n_test']}",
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
    ap.add_argument("--epochs", type=int, default=None)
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
    for name in ("model", "slug", "stamp", "run_root", "epochs", "seed"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.modes is not None:
        cfg.modes = tuple(args.modes.split(","))

    rep = run(cfg)
    print(json.dumps(rep.metrics, indent=2))
    print(f"report: {rep.path}")


if __name__ == "__main__":
    main()
