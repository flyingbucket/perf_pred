"""Mixed pretraining protocol: PerfCount pairs, then cross-program magi folds.

The claim this report supports is **cross program on one fixed machine pair**.
PerfCount supplies extra pairs during pretraining only; it is never evidence
about the magi pair.  Every fold holds whole programs out of *both* stages, so
a held-out program never leaks in through the PerfCount corpus.

Both arms run inside one execution:

``pretrain``
    PerfCount same-architecture pairs, then magi ``tp -> desktop`` fine-tune.
``no_pretrain``
    The same fine-tune from scratch, same seed and folds.

Without the second arm a positive delta cannot be told apart from noise.
"""

from __future__ import annotations

import numpy as np
import torch

from perf_pred.data.perfcount import (
    ARCH_MACHINES,
    COND_DIM,
    MAGI_MACHINES,
    cond_pair,
    load_perfcount_pairs,
    static_stats,
)
from perf_pred.data.schemas import Pair
from perf_pred.training.machine_data import (
    baseline_scores,
    magi_series,
    per_benchmark,
    score_pairs,
    train_stage,
    tensorize,
)
from perf_pred.training.pipelines import RunContext
from perf_pred.training.pipelines.splits import cv_folds
from perf_pred.training.run_config import PipelineResult

__all__ = ["load_data", "run", "markdown"]

SRC, DST = "magi_tp", "magi_desktop"
ARMS = ("pretrain", "no_pretrain")
METRICS = ("log1p_rmse", "shape_kl", "total_rate_logratio")


def _selected(cfg) -> tuple[str, ...]:
    out: list[str] = []
    for arch in cfg.pc_arch:
        if arch not in ARCH_MACHINES:
            raise ValueError(
                f"unknown arch {arch!r}; choose from {sorted(ARCH_MACHINES)}"
            )
        for machine in ARCH_MACHINES[arch]:
            if machine not in out:
                out.append(machine)
    return tuple(out)


def _check_cond(cfg) -> None:
    if int(cfg.cond_dim) != COND_DIM:
        raise ValueError(
            f"cond_dim={cfg.cond_dim} does not match the machine-pair condition "
            f"({COND_DIM}); set cond_dim = {COND_DIM} in the run config"
        )


def load_data(cfg) -> dict:
    """PerfCount pretraining pairs plus the fixed magi pair corpus."""
    machines = _selected(cfg)
    stats = static_stats(tuple(machines) + MAGI_MACHINES)
    _check_cond(cfg)
    from perf_pred.training.machine_data import LR_SCHEDULES

    if cfg.ft_lr_schedule not in LR_SCHEDULES:
        raise ValueError(
            f"ft_lr_schedule={cfg.ft_lr_schedule!r} is not one of {LR_SCHEDULES}"
        )
    T = cfg.pc_bins

    pc_pairs = load_perfcount_pairs(
        machines, T=T, stats=stats, cache_dir=cfg.cache_dir
    )
    magi = magi_series(cfg, MAGI_MACHINES, T)
    shared = sorted(set(magi[SRC]) & set(magi[DST]))
    pairs = [
        Pair(
            src=magi[SRC][b],
            dst=magi[DST][b],
            cond=cond_pair(SRC, DST, stats),
            benchmark=b,
            size=cfg.magi_size,
        )
        for b in shared
    ]
    return {
        "machines": machines,
        "stats": stats,
        "pc_pairs": pc_pairs,
        "pairs": pairs,
    }


def _mean(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def run(ctx: RunContext) -> PipelineResult:
    cfg, spec, data = ctx.cfg, ctx.spec, ctx.data
    variant = spec.variants["scratch"]
    folds = cv_folds(data["pairs"], cfg.folds, cfg.seed)
    arms: dict[str, dict] = {arm: {"folds": [], "per_benchmark": {}} for arm in ARMS}

    for fold, (train, test) in enumerate(folds):
        held = {p.benchmark for p in test}
        # A held-out program must not reach the model through PerfCount either.
        fold_pre = tensorize(
            [p for p in data["pc_pairs"] if p.benchmark not in held]
        )
        for arm in ARMS:
            torch.manual_seed(cfg.seed + fold)  # init is part of the fold's identity
            model = spec.build(cfg, variant).to(ctx.device)
            if arm == "pretrain":
                train_stage(
                    spec,
                    model,
                    fold_pre,
                    cfg=cfg,
                    epochs=cfg.pretrain_epochs,
                    lr=cfg.lr,
                    tag=f"fold{fold}/P",
                    device=ctx.device,
                )
            train_stage(
                spec,
                model,
                tensorize(train),
                cfg=cfg,
                epochs=cfg.ft1_epochs,
                lr=cfg.ft_lr,
                tag=f"fold{fold}/F",
                schedule=cfg.ft_lr_schedule,
                device=ctx.device,
            )
            row = {
                "fold": fold,
                "test_benchmarks": sorted(held),
                "metrics": score_pairs(spec, model, test),
                "baselines": baseline_scores(test),
            }
            arms[arm]["folds"].append(row)
            for name, metrics in per_benchmark(spec, model, test).items():
                arms[arm]["per_benchmark"][f"fold{fold}/{name}"] = metrics

    summary = {}
    for arm in ARMS:
        rows = [f["metrics"] for f in arms[arm]["folds"]]
        summary[arm] = _mean(rows)
    delta = {
        k: summary["pretrain"][k] - summary["no_pretrain"][k]
        for k in summary["pretrain"]
        if k in summary["no_pretrain"]
    }

    report = {
        "protocol": "mixed_pretrain",
        "units": "per_instruction",
        "device": str(ctx.device),
        "claim": "cross program on one fixed machine pair",
        "pc_arch": list(cfg.pc_arch),
        "machines": list(data["machines"]),
        "pair": {"src": SRC, "dst": DST},
        "cond_dim": int(cfg.cond_dim),
        "folds": cfg.folds,
        "pairs": {"perfcount": len(data["pc_pairs"]), "magi": len(data["pairs"])},
        "arms": arms,
        "summary": summary,
        "delta": delta,
    }
    return PipelineResult(
        report=report,
        markdown=markdown(report),
        history={arm: {"folds": arms[arm]["folds"]} for arm in ARMS},
        metrics=summary,
    )


def markdown(r: dict) -> str:
    lines = [
        "# Mixed-pretrain report",
        "",
        f"protocol: `{r['protocol']}`  units: `{r['units']}`",
        "",
        f"claim: {r['claim']}",
        "",
        f"- pair: `{r['pair']['src']} -> {r['pair']['dst']}`",
        f"- PerfCount arch: {', '.join(r['pc_arch'])}",
        f"- pairs: PerfCount {r['pairs']['perfcount']}, magi {r['pairs']['magi']}",
        f"- folds: {r['folds']}",
        "",
        "## Arms (mean over folds)",
        "",
        "| arm | " + " | ".join(METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for arm in ARMS:
        lines.append(
            f"| {arm} | "
            + " | ".join(_f(r["summary"][arm].get(m)) for m in METRICS)
            + " |"
        )
    lines += [
        "",
        "## Delta (pretrain minus no_pretrain; negative is better)",
        "",
        "| " + " | ".join(METRICS) + " |",
        "|" + "---|" * len(METRICS),
        "| " + " | ".join(_f(r["delta"].get(m)) for m in METRICS) + " |",
        "",
        "## Per fold",
        "",
        "| arm | fold | held out | " + " | ".join(METRICS) + " |",
        "|---|---|---|" + "---|" * len(METRICS),
    ]
    for arm in ARMS:
        for f in r["arms"][arm]["folds"]:
            lines.append(
                f"| {arm} | {f['fold']} | {', '.join(f['test_benchmarks'])} | "
                + " | ".join(_f(f["metrics"].get(m)) for m in METRICS)
                + " |"
            )
    return "\n".join(lines) + "\n"


def _f(x) -> str:
    return "-" if x is None else f"{x:.4f}"
