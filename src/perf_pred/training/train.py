"""End-to-end training: hybrid + big in one loop, per-mode comparison, report.

Each run owns experiments/<model>/<stamp>-<slug>/ with config.json, run.json,
checkpoints, tb/ and report.md.  This module is the only training entry: the
ranker and the translator share one optimizer and one translation loss.

Every epoch runs one full hybrid pass, then one full big pass.  Hybrid pairs
carry a composition target, so the probe weights get a small cross-entropy
auxiliary term that anneals to zero; after that the ranker is trained only by
the translation loss.
"""

from __future__ import annotations

import argparse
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
from perf_pred.models.cnn import ProgressCNN, reconstruct
from perf_pred.models.ranker import Ranker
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
    model: str = "cnn-film"
    slug: str = "end2end"
    stamp: str | None = None
    config_file: Path | None = None
    run_root: Path = Path("experiments")
    epochs: int = 150
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    lam: float = 0.1
    aux_coef: float = 0.1
    aux_epochs: int = 30
    patience: int = 40
    seed: int = 42
    T: int = 128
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


def _split_big(pairs: list[Pair], n_test: int, n_val: int, seed: int):
    """Split by benchmark so ref/test sizes of one program never straddle."""
    benches = sorted({p.benchmark for p in pairs})
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(benches)))
    test_b = {benches[i] for i in order[:n_test]}
    val_b = {benches[i] for i in order[n_test : n_test + n_val]}
    train_b = set(benches) - test_b - val_b
    train = [p for p in pairs if p.benchmark in train_b]
    val = [p for p in pairs if p.benchmark in val_b]
    test = [p for p in pairs if p.benchmark in test_b]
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
    hybrid, big = data["hybrid"], data["big"]
    n_test = min(36, max(1, len(hybrid) // 5))
    n_val = min(24, max(1, len(hybrid) // 5))
    h_train, h_val, h_test = _split(hybrid, n_test, n_val, cfg.seed)
    n_bench = len({p.benchmark for p in big})
    n_b_test = min(6, max(1, n_bench // 3))
    n_b_val = min(3, max(1, n_bench // 3))
    b_train, b_val, b_test = _split_big(big, n_b_test, n_b_val, cfg.seed)
    for label, part in (
        ("hybrid", (h_train, h_val, h_test)),
        ("big", (b_train, b_val, b_test)),
    ):
        if any(not x for x in part):
            raise SystemExit(
                f"{label} split is empty (train/val/test = {[len(x) for x in part]}); "
                "need at least three disjoint benchmarks"
            )
    return {
        **data,
        "h_train": h_train,
        "h_val": h_val,
        "h_test": h_test,
        "b_train": b_train,
        "b_val": b_val,
        "b_test": b_test,
    }


# --------------------------------------------------------------------------- #
# tensors and modes


def _expand_probes(probes: torch.Tensor, b: int) -> torch.Tensor:
    return probes.unsqueeze(0).expand(b, -1, -1, -1)


def _forward(model, batch: dict[str, torch.Tensor], weights):
    probes = (
        _expand_probes(batch["probes"], batch["x"].shape[0])
        if weights is not None
        else None
    )
    dr, dd = model(
        batch["x"], batch["cond"], probe_series=probes, probe_weights=weights
    )
    return reconstruct(batch["x"], dr, dd)


def _weights(batch: dict[str, torch.Tensor], ranker, mode: str, n_probes: int):
    if mode == "off":
        return None
    b = batch["x"].shape[0]
    if mode == "uniform":
        return torch.full((b, n_probes), 1.0 / n_probes)
    return ranker(batch["x"], batch["probes"])[0]


def _slice(batch: dict[str, torch.Tensor], i: int) -> dict[str, torch.Tensor]:
    """One sample of a full batch; the probe bank stays whole."""
    out = {
        k: v[i : i + 1]
        for k, v in batch.items()
        if k in ("x", "cond", "gr", "gd", "mask")
    }
    out["probes"] = batch["probes"]
    return out


def _loss(model, ranker, batch, mode, cfg: RunCfg, lam_aux: float = 0.0):
    w = _weights(batch, ranker, mode, batch["probes"].shape[0])
    pr, pd = _forward(model, batch, w)
    loss, _, _ = demo_loss(
        pr, pd, batch["gr"], batch["gd"], lam=cfg.lam, weight=batch["mask"]
    )
    if lam_aux > 0 and mode == "ranker":
        ce = -(batch["target"] * torch.log(w + 1e-8)).sum(-1).mean()
        loss = loss + lam_aux * ce
    return loss


def _train_mode(cfg: RunCfg, variant, split: dict, writer: SummaryWriter) -> dict:
    torch.manual_seed(cfg.seed)
    probes = torch.as_tensor(split["probes"], dtype=torch.float32)
    n_probes = probes.shape[0]
    cond = condition_vector()
    library = split["library"]

    model = ProgressCNN(cond_dim=40, T=cfg.T)
    ranker = Ranker(n_probes=n_probes) if variant.probes == "ranker" else None
    params = list(model.parameters())
    if ranker is not None:
        params += list(ranker.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    h_tr = PairDataset(split["h_train"], cond, probes=probes, library=library)
    h_va_b = full_batch(PairDataset(split["h_val"], cond, probes=probes))
    b_tr = PairDataset(split["b_train"], cond, probes=probes)
    b_va_b = full_batch(PairDataset(split["b_val"], cond, probes=probes))
    print(
        f"[{variant.name}] start {len(h_tr)} hybrid / {len(b_tr)} big"
        f" | epochs {cfg.epochs} batch {cfg.batch_size}",
        flush=True,
    )

    best, best_epoch, bad = float("inf"), 0, 0
    best_state = None
    history = []
    for epoch in range(cfg.epochs):
        t_epoch = time.perf_counter()
        lam_aux = (
            cfg.aux_coef * max(0.0, 1.0 - epoch / max(1, cfg.aux_epochs))
            if ranker is not None
            else 0.0
        )
        model.train()
        if ranker is not None:
            ranker.train()
        hsum, hsteps = 0.0, 0
        hbar = tqdm(
            loader(h_tr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch),
            desc=f"{variant.name} e{epoch:03d} hybrid",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for batch in hbar:
            loss = _loss(model, ranker, batch, variant.probes, cfg, lam_aux)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hsum += float(loss.detach()) * batch["x"].shape[0]
            hsteps += 1
            hbar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        bsum, bsteps = 0.0, 0
        bbar = tqdm(
            loader(b_tr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch),
            desc=f"{variant.name} e{epoch:03d} big",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for batch in bbar:
            loss = _loss(model, ranker, batch, variant.probes, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            bsum += float(loss.detach()) * batch["x"].shape[0]
            bsteps += 1
            bbar.set_postfix(loss=f"{float(loss.detach()):.4f}")

        model.eval()
        if ranker is not None:
            ranker.eval()
        with torch.no_grad():
            hv = float(_loss(model, ranker, h_va_b, variant.probes, cfg))
            bv = float(_loss(model, ranker, b_va_b, variant.probes, cfg))
        writer.add_scalar(
            f"{variant.name}/hybrid_train", hsum / max(1, len(h_tr)), epoch
        )
        writer.add_scalar(f"{variant.name}/big_train", bsum / max(1, len(b_tr)), epoch)
        writer.add_scalar(f"{variant.name}/hybrid_val", hv, epoch)
        writer.add_scalar(f"{variant.name}/big_val", bv, epoch)
        writer.add_scalar(f"{variant.name}/aux", lam_aux, epoch)
        history.append(
            {
                "epoch": epoch,
                "hybrid_train": hsum / max(1, len(h_tr)),
                "big_train": bsum / max(1, len(b_tr)),
                "hybrid_val": hv,
                "big_val": bv,
                "aux": lam_aux,
                "hybrid_steps": hsteps,
                "big_steps": bsteps,
            }
        )
        if bv < best - 1e-6:
            best, best_epoch, bad = bv, epoch, 0
            best_state = {
                "model": {k: v.clone() for k, v in model.state_dict().items()},
                "ranker": (
                    {k: v.clone() for k, v in ranker.state_dict().items()}
                    if ranker is not None
                    else None
                ),
            }
        else:
            bad += 1
        elapsed = time.perf_counter() - t_epoch
        print(
            f"[{variant.name}] e{epoch:03d}/{cfg.epochs}"
            f" | h_tr {hsum / max(1, len(h_tr)):.4f}"
            f" h_val {hv:.4f}"
            f" | b_tr {bsum / max(1, len(b_tr)):.4f}"
            f" b_val {bv:.4f}"
            f" | aux {lam_aux:.4f}"
            f" | best e{best_epoch:03d} | {elapsed:.1f}s",
            flush=True,
        )
        if bad >= cfg.patience:
            print(
                f"[{variant.name}] early stop e{epoch:03d}"
                f" | best e{best_epoch:03d} big_val={best:.4f}",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state["model"])
        if ranker is not None:
            ranker.load_state_dict(best_state["ranker"])
    model.eval()
    if ranker is not None:
        ranker.eval()
    print(
        f"[{variant.name}] done: {len(history)} epochs"
        f" | best e{best_epoch:03d} big_val={best:.4f}",
        flush=True,
    )
    return {
        "model": model,
        "ranker": ranker,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "history": history,
    }


# --------------------------------------------------------------------------- #
# evaluation


def _mode_metrics(model, ranker, mode, full, pairs) -> dict:
    acc = []
    for i, p in enumerate(pairs):
        batch = _slice(full, i)
        with torch.no_grad():
            w = _weights(batch, ranker, mode, full["probes"].shape[0])
            pr, pd = _forward(model, batch, w)
        pred = SimpleNamespace(
            rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
            durations=torch.exp(pd[0]).numpy(),
        )
        acc.append(metrics(pred, _pred_from_series(p.dst), pair_mask(p.dst)))
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}


def _drop_test(model, ranker, full, pairs) -> dict:
    n_probes = full["probes"].shape[0]
    full_rmse, top, bottom = [], [], []
    for i, p in enumerate(pairs):
        batch = _slice(full, i)
        gt = _pred_from_series(p.dst)
        mask = pair_mask(p.dst)
        with torch.no_grad():
            w = _weights(batch, ranker, "ranker", n_probes)[0]
        variants = {"full": w}
        for name, pick in (
            ("drop_top", int(torch.argmax(w))),
            ("drop_bottom", int(torch.argmin(w))),
        ):
            wd = w.clone()
            wd[pick] = 0.0
            if wd.sum() > 0:
                wd = wd / wd.sum()
            variants[name] = wd
        scores = {}
        for name, wd in variants.items():
            with torch.no_grad():
                pr, pd = _forward(model, batch, wd.unsqueeze(0))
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


def _weight_report(ranker, full, pairs, library) -> dict:
    names = [p.get("name", str(i)) for i, p in enumerate(library["probes"])]
    rows, entropies = {}, []
    top1 = {n: 0 for n in names}
    for i, p in enumerate(pairs):
        batch = _slice(full, i)
        with torch.no_grad():
            w = _weights(batch, ranker, "ranker", full["probes"].shape[0])[0]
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

    # baselines
    rows, train, drops = {}, {}, {}
    affine = fit_affine(split["b_train"]) if "affine" in BASELINES else None
    for name in BASELINES:
        acc = []
        for p in split["b_test"]:
            pair = Pair(
                src=p.src, dst=p.dst, cond=cond, benchmark=p.benchmark, size=p.size
            )
            if name == "identity":
                pred = identity(pair)
            else:
                pred = affine.predict(pair)
            acc.append(metrics(pred, _pred_from_series(p.dst), pair_mask(p.dst)))
        rows[name] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}

    h_test = full_batch(
        PairDataset(split["h_test"], cond, probes=probes, library=split["library"])
    )
    b_test = full_batch(PairDataset(split["b_test"], cond, probes=probes))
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
        out = _train_mode(cfg, variant, split, writer)
        model, ranker = out["model"], out["ranker"]
        rows[name] = _mode_metrics(
            model, ranker, variant.probes, b_test, split["b_test"]
        )
        hybrid_test[name] = _mode_metrics(
            model, ranker, variant.probes, h_test, split["h_test"]
        )
        train[name] = out
        if ranker is not None:
            drops[name] = _drop_test(model, ranker, b_test, split["b_test"])
        torch.save(
            {
                "model": model.state_dict(),
                "ranker": ranker.state_dict() if ranker is not None else None,
            },
            run_dir / "checkpoints" / f"end2end_{name}.pt",
        )
        if ranker is not None:
            wrep = _weight_report(ranker, b_test, split["b_test"], split["library"])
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
            "split": {
                "hybrid": [
                    len(split["h_train"]),
                    len(split["h_val"]),
                    len(split["h_test"]),
                ],
                "big": [
                    len(split["b_train"]),
                    len(split["b_val"]),
                    len(split["b_test"]),
                ],
            },
            "probe_missing": split.get("probe_missing", []),
        },
        "train": {
            name: {
                "epochs_run": t["epochs_run"],
                "best_epoch": t["best_epoch"],
                "history": t["history"],
            }
            for name, t in train.items()
        },
        "heldout": rows,
        "hybrid_test": hybrid_test,
        "drop": drops,
        "weights": _weight_report(
            train["ranker"]["ranker"], b_test, split["b_test"], split["library"]
        )
        if "ranker" in train
        else None,
        "noise_floor": noise,
        "audit": audit,
        "big_test_benchmarks": sorted({p.benchmark for p in split["b_test"]}),
        "big_val_benchmarks": sorted({p.benchmark for p in split["b_val"]}),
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
        "# End-to-end ranker + FiLM-CNN report",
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
            f"hybrid {r['counts']['hybrid']} (train/val/test {r['counts']['split']['hybrid']}); "
            f"big {r['counts']['big']} (train/val/test {r['counts']['split']['big']})"
        ),
        f"held-out benchmarks: {r['big_test_benchmarks']}",
        "",
        "## Training",
        "| mode | epochs | best epoch |",
        "|---|---|---|",
    ]
    for name, t in r["train"].items():
        lines.append(f"| {name} | {t['epochs_run']} | {t['best_epoch']} |")
    lines += [
        "",
        "## Big held-out",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, m in r["heldout"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.4f}" for c in cols) + " |")
    lines += ["", "## Hybrid held-out (log1p_rmse)"]
    for name, m in r["hybrid_test"].items():
        lines.append(f"- {name}: {m['log1p_rmse']:.4f}")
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
            "## Ranker weights",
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
        "- Big held-out has few pairs; read per-benchmark deltas, not only means.",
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
