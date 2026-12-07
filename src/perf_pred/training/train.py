"""Training loop, baselines, ablation, noise floor and report (Task 7).

Each run owns experiments/<model>/<stamp>-<slug>/ with config.json, run.json,
checkpoints, tb/ and report.md.  Hyperparameters come from a hand-written TOML
config; git state is detected at run start and stored in run.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import ConcatDataset, Dataset
from torch.utils.tensorboard import SummaryWriter

from perf_pred.models.baselines import Pred, fit_affine, identity
from perf_pred.data.channels import CHANNELS
from perf_pred.data.dataset import (
    apply_cond_stats,
    cond_stats,
    load_pairs,
    pair_mask,
    split_by_benchmark,
)
from perf_pred.training.datasets import LegacyPairDataset, full_batch, loader
from perf_pred.training.losses import demo_loss
from perf_pred.models.cnn import ProgressCNN, reconstruct
from perf_pred.data.prep import build_manifest
from perf_pred.data.progress import to_progress
from perf_pred.data.schemas import Pair
from perf_pred.config import (
    build_cfg,
    default_stamp,
    load_run_config,
    run_dir as run_path,
    write_config_snapshot,
    write_run_meta,
)

from perf_pred.training.metrics import _pred_from_series, metrics


@dataclass
class RunCfg:
    model: str = "cnn-film-demo"
    slug: str = "run"
    stamp: str | None = None
    config_file: Path | None = None
    epochs: int = 200
    lams: tuple[float, ...] = (0.0, 0.1, 1.0)
    run_root: Path = Path("experiments")
    report_path: Path = Path("data/demo/report.md")
    batch_size: int = 8
    patience: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-2
    seed: int = 42
    T: int = 128
    processed: Path = Path("data/processed")
    raw_desktop: Path = (
        Path.home() / "CODE/perf_data/data/raw/magi_desktop/gcc16_native_base"
    )
    noise_benchmarks: tuple[str, ...] = ("505.mcf_r",)
    bidirectional: bool = True
    pilot_benchmarks: tuple[str, ...] | None = None
    micro_root: Path = Path("data/demo/micros")


@dataclass
class Report:
    path: str
    eval_benchmarks: set = field(default_factory=set)
    train_benchmarks: set = field(default_factory=set)
    val_benchmarks: set = field(default_factory=set)
    metrics: dict = field(default_factory=dict)


def _bidirectional(pairs: list[Pair], enabled: bool) -> list[LegacyPairDataset]:
    """Forward samples, plus reversed samples when bidirectional training is on."""
    datasets = [LegacyPairDataset(pairs, reverse=False)]
    if enabled:
        datasets.append(LegacyPairDataset(pairs, reverse=True))
    return datasets


def _concat(datasets: list[LegacyPairDataset]) -> Dataset:
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def _slice(batch: dict[str, torch.Tensor], i: int) -> dict[str, torch.Tensor]:
    """One sample of a full batch, keeping the micro series axis."""
    return {k: v[i : i + 1] for k, v in batch.items()}


def _eval_model(
    model, batch: dict[str, torch.Tensor], lam: float, zero_micros: bool = False
) -> float:
    micros = torch.zeros_like(batch["micros"]) if zero_micros else batch["micros"]
    with torch.no_grad():
        dr, dd = model(batch["x"], batch["cond"], micros)
        pr, pd = reconstruct(batch["x"], dr, dd)
        total, _, _ = demo_loss(
            pr, pd, batch["gr"], batch["gd"], lam=lam, weight=batch["mask"]
        )
    return float(total)


def _noise_floor(cfg: RunCfg) -> dict | None:
    acc = []
    for bench in cfg.noise_benchmarks:
        base = cfg.raw_desktop / bench / "ref"
        if not base.exists():
            continue

        def single_runs(rep: str) -> list[Path]:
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


def _micro_inventory(micro_root: Path) -> list[str]:
    lines = []
    for bdir in sorted(micro_root.glob("*")) if micro_root.exists() else []:
        mpath = bdir / "manifest.json"
        if not mpath.exists():
            continue
        for mid in json.loads(mpath.read_text())["micros"]:
            meta = bdir / mid / "meta.json"
            if meta.exists():
                m = json.loads(meta.read_text())
                lines.append(
                    f"- {bdir.name}/{mid}: {m['duration_s']:.1f}s {m['status']}"
                )
            else:
                lines.append(f"- {bdir.name}/{mid}: missing meta")
    return lines or ["- none"]


def run(cfg: RunCfg) -> Report:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    stamp = cfg.stamp or default_stamp()
    run_id = f"{stamp}-{cfg.slug}"
    run_dir = run_path(cfg.run_root, cfg.model, cfg.slug, stamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(run_dir, cfg)
    run_meta = write_run_meta(run_dir, cfg, cfg.config_file)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    manifest = build_manifest(cfg.processed)
    pairs = load_pairs(manifest, cfg.processed, cfg.T, cfg.micro_root)
    if cfg.pilot_benchmarks:
        pairs = [p for p in pairs if p.benchmark in cfg.pilot_benchmarks]
    n_test = (
        max(2, len({p.benchmark for p in pairs}) // 2 - 1)
        if cfg.pilot_benchmarks
        else 6
    )
    train, test = split_by_benchmark(pairs, n_test=n_test, seed=cfg.seed)
    # early stopping uses a validation carve-out of train benchmarks, never test
    tb = sorted({p.benchmark for p in train})
    np.random.default_rng(cfg.seed + 1).shuffle(tb)
    val_benchs = set(tb[: 1 if cfg.pilot_benchmarks else 3])
    val = [p for p in train if p.benchmark in val_benchs]
    fit = [p for p in train if p.benchmark not in val_benchs]
    stats = cond_stats(fit)
    apply_cond_stats(fit, stats)
    apply_cond_stats(val, stats)
    apply_cond_stats(test, stats)
    bidi = cfg.bidirectional
    tr_ds = _concat(_bidirectional(fit, bidi))
    va_ds = _concat(_bidirectional(val, bidi))
    te_ds = _concat(_bidirectional(test, bidi))
    va_t = full_batch(va_ds)
    te_t = full_batch(te_ds)
    cond_dim = va_t["cond"].shape[1]
    n = len(tr_ds)

    rows = {}
    aff_fwd = fit_affine(fit)
    aff_rev = fit_affine(
        [
            Pair(src=p.dst, dst=p.src, cond=p.cond, benchmark=p.benchmark, size=p.size)
            for p in fit
        ]
    )
    base_acc = {"identity": [], "affine": []}
    for p in test:
        for rev in (False, True):
            src, dst = (p.dst, p.src) if rev else (p.src, p.dst)
            gt = _pred_from_series(dst)
            w = pair_mask(dst)
            base_acc["identity"].append(
                metrics(
                    identity(
                        Pair(
                            src=src,
                            dst=dst,
                            cond=p.cond,
                            benchmark=p.benchmark,
                            size=p.size,
                        )
                    ),
                    gt,
                    w,
                )
            )
            pr = (aff_rev if rev else aff_fwd).predict(
                Pair(src=src, dst=dst, cond=p.cond, benchmark=p.benchmark, size=p.size)
            )
            base_acc["affine"].append(metrics(pr, gt, w))
    for name, acc in base_acc.items():
        rows[name] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}

    jobs = (
        [("cnn-noaux lam=0.1", False, 0.1), ("cnn-aux lam=0.1", True, 0.1)]
        if cfg.pilot_benchmarks
        else [(f"cnn lam={lam}", True, lam) for lam in cfg.lams]
    )
    for label, use_micros, lam in jobs:
        model = ProgressCNN(cond_dim=cond_dim, T=cfg.T)
        opt = torch.optim.Adam(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        best, best_epoch, bad = float("inf"), 0, 0
        best_state = None
        tr_loader = loader(tr_ds, cfg.batch_size, shuffle=True, seed=cfg.seed)
        for epoch in range(cfg.epochs):
            model.train()
            tot = 0.0
            for batch in tr_loader:
                micros = (
                    batch["micros"] if use_micros else torch.zeros_like(batch["micros"])
                )
                dr, dd = model(batch["x"], batch["cond"], micros)
                pr, pd = reconstruct(batch["x"], dr, dd)
                loss, mag, shape = demo_loss(
                    pr, pd, batch["gr"], batch["gd"], lam=lam, weight=batch["mask"]
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
            ev = _eval_model(model, va_t, lam, zero_micros=not use_micros)
            writer.add_scalar(
                f"{label}/train_loss", tot / max(1, n // cfg.batch_size), epoch
            )
            writer.add_scalar(f"{label}/val_loss", ev, epoch)
            if ev < best - 1e-6:
                best, best_epoch, bad = ev, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        acc = []
        with torch.no_grad():
            for i in range(te_t["x"].shape[0]):
                batch = _slice(te_t, i)
                micros = (
                    batch["micros"] if use_micros else torch.zeros_like(batch["micros"])
                )
                dr, dd = model(batch["x"], batch["cond"], micros)
                pr, pd = reconstruct(batch["x"], dr, dd)
                pred = Pred(
                    rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
                    durations=torch.exp(pd[0]).numpy(),
                )
                acc.append(
                    metrics(
                        pred,
                        Pred(
                            rates=batch["gr"][0].numpy(),
                            durations=batch["gd"][0].numpy(),
                        ),
                        batch["mask"][0],
                    )
                )
        rows[label] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}
        writer.add_scalars("final/log1p_rmse", {label: rows[label]["log1p_rmse"]}, 0)

    noise = _noise_floor(cfg)
    dropped = [
        f"{p['benchmark']}/{p['size']}: {p['dropped_reason']}"
        for p in manifest.pairs
        if p["dropped_reason"]
    ]
    lines = [
        "# Minimal demo report",
        "",
        f"run_id: {run_id}",
        f"model: {cfg.model}/{cfg.slug}"
        + (
            f" (code {run_meta['git']['short']}{' dirty' if run_meta['git']['dirty'] else ''})"
        ),
        "primary direction: magi_tp -> magi_desktop"
        + (" (bidirectional training)" if cfg.bidirectional else " (single direction)"),
        f"pairs: {len(pairs)} usable, {len(dropped)} dropped; T={cfg.T}; seed={cfg.seed}",
        f"train benchmarks ({len({p.benchmark for p in train})}): {sorted({p.benchmark for p in train})}",
        f"held-out benchmarks ({len({p.benchmark for p in test})}): {sorted({p.benchmark for p in test})}",
        f"early-stop validation benchmarks ({len(val_benchs)}): {sorted(val_benchs)}",
        "All metrics below are computed only on held-out benchmarks, "
        + (
            "both directions." if cfg.bidirectional else "single direction tp->desktop."
        ),
        "",
        "## Dropped pairs",
        *[f"- {d}" for d in dropped],
        "",
        "## Dynamic micro inventory",
        *_micro_inventory(cfg.micro_root),
        "",
        "## Metrics (held-out, mean over channels and directions)",
        "",
        "| model | log1p_rmse | total_count_logratio | duration_log_rmse | runtime_logratio | shape_kl |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in rows.items():
        lines.append(
            f"| {name} | {m['log1p_rmse']:.4f} | {m['total_count_logratio']:.4f} | {m['duration_log_rmse']:.4f} | {m['runtime_logratio']:.4f} | {m['shape_kl']:.4f} |"
        )
    if noise:
        lines.append(
            f"| noise floor (desktop r01 vs r02) | {noise['log1p_rmse']:.4f} | {noise['total_count_logratio']:.4f} | {noise['duration_log_rmse']:.4f} | {noise['runtime_logratio']:.4f} | {noise['shape_kl']:.4f} |"
        )
    lines += ["", f"tensorboard: {run_dir / 'tb'}", ""]
    text = "\n".join(lines)
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text(text)
    (run_dir / "report.md").write_text(text)
    writer.close()
    return Report(
        path=str(cfg.report_path),
        eval_benchmarks={p.benchmark for p in test},
        train_benchmarks={p.benchmark for p in train},
        val_benchmarks=val_benchs,
        metrics=rows,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None, help="TOML run config")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--slug", type=str, default=None)
    ap.add_argument(
        "--stamp", type=str, default=None, help="UTC run stamp; defaults to now"
    )
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--lams", type=str, default=None)
    ap.add_argument("--pilot", type=str, default=None)
    ap.add_argument("--micro-root", type=Path, default=None)
    ap.add_argument("--no-bidirectional", action="store_true")
    args = ap.parse_args()

    if args.config is not None:
        meta, params = load_run_config(args.config)
        cfg = build_cfg(RunCfg, params)
        cfg.model, cfg.slug = str(meta["model"]), str(meta["slug"])
        cfg.config_file = args.config
    else:
        cfg = RunCfg()
    for name in ("model", "slug", "stamp", "epochs", "run_root", "micro_root"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.out is not None:
        cfg.report_path = args.out
    if args.lams is not None:
        cfg.lams = tuple(float(x) for x in args.lams.split(","))
    if args.pilot is not None:
        cfg.pilot_benchmarks = tuple(args.pilot.split(","))
    if args.no_bidirectional:
        cfg.bidirectional = False

    rep = run(cfg)
    print(json.dumps(rep.metrics, indent=2))
    print(f"report: {rep.path}")


if __name__ == "__main__":
    main()
