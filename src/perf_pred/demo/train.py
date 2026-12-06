"""Training loop, baselines, ablation, noise floor and report (Task 7).

Each run owns experiments/<run_id>/ with config.json, tb/ and report.md.
Launch with stdout/stderr redirected to experiments/<run_id>/train.log.
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.tensorboard import SummaryWriter

from perf_pred.demo.baselines import Pred, fit_affine, identity
from perf_pred.demo.dataset import (
    Pair,
    apply_cond_stats,
    cond_stats,
    load_pairs,
    model_input,
    pair_mask,
    split_by_benchmark,
)
from perf_pred.demo.losses import demo_loss
from perf_pred.demo.model import ProgressCNN, reconstruct
from perf_pred.demo.prep import CHANNELS, TARGET_CHANNELS, build_manifest
from perf_pred.demo.reparam import to_progress

_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]


@dataclass
class RunCfg:
    epochs: int = 200
    lams: tuple[float, ...] = (0.0, 0.1, 1.0)
    run_root: Path = Path("experiments")
    run_id: str | None = None
    report_path: Path = Path("data/demo/report.md")
    batch_size: int = 8
    patience: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-2
    seed: int = 42
    T: int = 128
    processed: Path = Path("data/processed")
    raw_desktop: Path = Path.home() / "CODE/perf_data/data/raw/magi_desktop/gcc16_native_base"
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


def _pred_from_series(ps) -> Pred:
    return Pred(rates=ps.rates[_IDX].copy(), durations=ps.durations.copy())


def metrics(pred: Pred, gt: Pred, weight: np.ndarray) -> dict:
    w = torch.tensor(weight)
    r_hat = torch.tensor(pred.rates, dtype=torch.float32)
    r = torch.tensor(gt.rates, dtype=torch.float32)
    d_hat = torch.tensor(pred.durations, dtype=torch.float32)
    d = torch.tensor(gt.durations, dtype=torch.float32)
    rmse = torch.sqrt((((torch.log1p(r_hat) - torch.log1p(r)) ** 2) * w).sum() / w.sum().clamp_min(1))
    c_hat, c = r_hat * d_hat * w, r * d * w
    tot = (torch.log(c_hat.sum(-1) + 1e-6) - torch.log(c.sum(-1) + 1e-6)).abs().mean()
    dw = (w.max(dim=0).values > 0).float()
    dlog = torch.sqrt((((torch.log(d_hat) - torch.log(d)) ** 2) * dw).sum() / dw.sum().clamp_min(1))
    runtime = (torch.log((d_hat * dw).sum() + 1e-9) - torch.log((d * dw).sum() + 1e-9)).abs()
    _, _, shape = demo_loss(torch.log1p(r_hat), torch.log(d_hat), r, d, lam=0.0, weight=w)
    return {
        "log1p_rmse": float(rmse),
        "total_count_logratio": float(tot),
        "duration_log_rmse": float(dlog),
        "runtime_logratio": float(runtime),
        "shape_kl": float(shape),
    }


def _samples(pairs: list[Pair], reverse: bool, use_micros: bool = True):
    out = []
    for p in pairs:
        src, dst = (p.dst, p.src) if reverse else (p.src, p.dst)
        cond = np.concatenate([p.cond[20:], p.cond[:20]]) if reverse else p.cond
        micros = p.micros if (use_micros and not reverse) else np.zeros((0, 7, 32))
        out.append(
            {
                "x": model_input(src),
                "cond": cond,
                "gt_r": dst.rates[_IDX],
                "gt_d": dst.durations,
                "w": pair_mask(dst),
                "benchmark": p.benchmark,
                "micros": micros,
            }
        )
    return out


def _pad_micros(samples: list[dict]) -> np.ndarray:
    m_max = max([s["micros"].shape[0] for s in samples] + [0])
    out = np.zeros((len(samples), m_max, 7, 32))
    for i, s in enumerate(samples):
        out[i, : s["micros"].shape[0]] = s["micros"]
    return out


def _tensorize(samples: list[dict]):
    return (
        torch.tensor(np.stack([s["x"] for s in samples]), dtype=torch.float32),
        torch.tensor(np.stack([s["cond"] for s in samples]), dtype=torch.float32),
        torch.tensor(np.stack([s["gt_r"] for s in samples]), dtype=torch.float32),
        torch.tensor(np.stack([s["gt_d"] for s in samples]), dtype=torch.float32),
        torch.tensor(np.stack([s["w"] for s in samples]), dtype=torch.float32),
        torch.tensor(_pad_micros(samples), dtype=torch.float32),
    )


def _eval_model(model, tensors, lam: float, zero_micros: bool = False) -> float:
    x, cond, gr, gd, w, mi = tensors
    if zero_micros:
        mi = torch.zeros_like(mi)
    with torch.no_grad():
        dr, dd = model(x, cond, mi)
        pr, pd = reconstruct(x, dr, dd)
        total, _, _ = demo_loss(pr, pd, gr, gd, lam=lam, weight=w)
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
            dfs[rep] = pl.concat([pl.read_csv(d / "stat.csv") for d in single_runs(rep)])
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
                lines.append(f"- {bdir.name}/{mid}: {m['duration_s']:.1f}s {m['status']}")
            else:
                lines.append(f"- {bdir.name}/{mid}: missing meta")
    return lines or ["- none"]


def run(cfg: RunCfg) -> Report:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    run_id = cfg.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = cfg.run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), default=str, indent=2))
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    manifest = build_manifest(cfg.processed)
    pairs = load_pairs(manifest, cfg.processed, cfg.T, cfg.micro_root)
    if cfg.pilot_benchmarks:
        pairs = [p for p in pairs if p.benchmark in cfg.pilot_benchmarks]
    n_test = max(2, len({p.benchmark for p in pairs}) // 2 - 1) if cfg.pilot_benchmarks else 6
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
    rev = cfg.bidirectional
    tr_samples = _samples(fit, False) + (_samples(fit, True) if rev else [])
    va_samples = _samples(val, False) + (_samples(val, True) if rev else [])
    te_samples = _samples(test, False) + (_samples(test, True) if rev else [])
    tr_t = _tensorize(tr_samples)
    va_t = _tensorize(va_samples)
    te_t = _tensorize(te_samples)

    rows = {}
    aff_fwd = fit_affine(fit)
    aff_rev = fit_affine([Pair(src=p.dst, dst=p.src, cond=p.cond, benchmark=p.benchmark, size=p.size) for p in fit])
    base_acc = {"identity": [], "affine": []}
    for p in test:
        for rev in (False, True):
            src, dst = (p.dst, p.src) if rev else (p.src, p.dst)
            gt = _pred_from_series(dst)
            w = pair_mask(dst)
            base_acc["identity"].append(metrics(identity(Pair(src=src, dst=dst, cond=p.cond, benchmark=p.benchmark, size=p.size)), gt, w))
            pr = (aff_rev if rev else aff_fwd).predict(Pair(src=src, dst=dst, cond=p.cond, benchmark=p.benchmark, size=p.size))
            base_acc["affine"].append(metrics(pr, gt, w))
    for name, acc in base_acc.items():
        rows[name] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}

    x, cond, gr, gd, w, mi = tr_t
    n = x.shape[0]
    jobs = (
        [("cnn-noaux lam=0.1", False, 0.1), ("cnn-aux lam=0.1", True, 0.1)]
        if cfg.pilot_benchmarks
        else [(f"cnn lam={lam}", True, lam) for lam in cfg.lams]
    )
    for label, use_micros, lam in jobs:
        model = ProgressCNN(cond_dim=cond.shape[1], T=cfg.T)
        mi_job = mi if use_micros else torch.zeros_like(mi)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        best, best_epoch, bad = float("inf"), 0, 0
        best_state = None
        rng = np.random.default_rng(cfg.seed)
        for epoch in range(cfg.epochs):
            model.train()
            order = rng.permutation(n)
            tot = 0.0
            for i in range(0, n, cfg.batch_size):
                idx = order[i : i + cfg.batch_size]
                dr, dd = model(x[idx], cond[idx], mi_job[idx])
                pr, pd = reconstruct(x[idx], dr, dd)
                loss, mag, shape = demo_loss(pr, pd, gr[idx], gd[idx], lam=lam, weight=w[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
            ev = _eval_model(model, va_t, lam, zero_micros=not use_micros)
            writer.add_scalar(f"{label}/train_loss", tot / max(1, n // cfg.batch_size), epoch)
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
            for s in te_samples:
                xt = torch.tensor(s["x"][None], dtype=torch.float32)
                sm = s["micros"] if use_micros else np.zeros((0, 7, 32))
                mt = torch.tensor(_pad_micros([{**s, "micros": sm}]), dtype=torch.float32)
                dr, dd = model(xt, torch.tensor(s["cond"][None], dtype=torch.float32), mt)
                pr, pd = reconstruct(xt, dr, dd)
                pred = Pred(
                    rates=torch.expm1(pr[0]).clamp_min(0).numpy(),
                    durations=torch.exp(pd[0]).numpy(),
                )
                acc.append(metrics(pred, Pred(rates=s["gt_r"], durations=s["gt_d"]), s["w"]))
        rows[label] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}
        writer.add_scalars("final/log1p_rmse", {label: rows[label]["log1p_rmse"]}, 0)

    noise = _noise_floor(cfg)
    dropped = [f"{p['benchmark']}/{p['size']}: {p['dropped_reason']}" for p in manifest.pairs if p["dropped_reason"]]
    lines = [
        "# Minimal demo report",
        "",
        f"run_id: {run_id}",
        "primary direction: magi_tp -> magi_desktop"
        + (" (bidirectional training)" if cfg.bidirectional else " (single direction)"),
        f"pairs: {len(pairs)} usable, {len(dropped)} dropped; T={cfg.T}; seed={cfg.seed}",
        f"train benchmarks ({len({p.benchmark for p in train})}): {sorted({p.benchmark for p in train})}",
        f"held-out benchmarks ({len({p.benchmark for p in test})}): {sorted({p.benchmark for p in test})}",
        f"early-stop validation benchmarks ({len(val_benchs)}): {sorted(val_benchs)}",
        "All metrics below are computed only on held-out benchmarks, "
        + ("both directions." if cfg.bidirectional else "single direction tp->desktop."),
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
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", type=Path, default=Path("data/demo/report.md"))
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--run-root", type=Path, default=Path("experiments"))
    ap.add_argument("--lams", type=str, default="0,0.1,1")
    ap.add_argument("--pilot", type=str, default=None)
    ap.add_argument("--micro-root", type=Path, default=Path("data/demo/micros"))
    ap.add_argument("--no-bidirectional", action="store_true")
    args = ap.parse_args()
    cfg = RunCfg(
        epochs=args.epochs,
        report_path=args.out,
        run_id=args.run_id,
        run_root=args.run_root,
        lams=tuple(float(x) for x in args.lams.split(",")),
        pilot_benchmarks=tuple(args.pilot.split(",")) if args.pilot else None,
        micro_root=args.micro_root,
        bidirectional=not args.no_bidirectional,
    )
    rep = run(cfg)
    print(json.dumps(rep.metrics, indent=2))
    print(f"report: {rep.path}")


if __name__ == "__main__":
    main()
