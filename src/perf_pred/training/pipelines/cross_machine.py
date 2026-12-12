"""Cross-machine protocol: PerfCount pretrain, one unseen magi destination.

The claim this report supports is **cross machine, same programs**.  Every
stage uses the same programs; what the model has never seen is ``magi_test``
as a destination.

Stages::

    P    PerfCount same-architecture pairs, both directions, static only
    F1   PerfCount x86 -> magi_train
    F2   magi_test -> magi_train
    T    every selected source -> magi_test

``magi_test`` is unseen as a *destination* only: F2 used it as a source.  The
report says so, and never claims an unseen machine.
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
    perfcount_program_series,
    score_pairs,
    train_stage,
    tensorize,
)
from perf_pred.training.pipelines import RunContext
from perf_pred.training.run_config import PipelineResult
from perf_pred.training.stem_update import StemUpdate

__all__ = ["load_data", "run", "markdown"]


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
    if not out:
        raise ValueError("pc_arch selects no PerfCount machine")
    return tuple(out)


def _check_cond(cfg) -> None:
    """The static condition is fixed by the corpus; a stale config would fail
    deep inside the first forward pass instead of here."""
    if int(cfg.cond_dim) != COND_DIM:
        raise ValueError(
            f"cond_dim={cfg.cond_dim} does not match the machine-pair condition "
            f"({COND_DIM}); set cond_dim = {COND_DIM} in the run config"
        )


def _check_schedule(cfg) -> None:
    from perf_pred.training.machine_data import LR_SCHEDULES

    if cfg.ft_lr_schedule not in LR_SCHEDULES:
        raise ValueError(
            f"ft_lr_schedule={cfg.ft_lr_schedule!r} is not one of {LR_SCHEDULES}"
        )


def _dest(cfg) -> str:
    if cfg.magi_train not in MAGI_MACHINES:
        raise ValueError(f"magi_train must be one of {MAGI_MACHINES}")
    return next(m for m in MAGI_MACHINES if m != cfg.magi_train)


def load_data(cfg) -> dict:
    """PerfCount + magi pairs for the four stages."""
    machines = _selected(cfg)
    magi_train = cfg.magi_train
    magi_test = _dest(cfg)
    T = cfg.pc_bins

    stats = static_stats(tuple(machines) + MAGI_MACHINES)
    _check_cond(cfg)
    _check_schedule(cfg)

    cache: dict = {}
    pc_kwargs = {"series_cache": cache, "cache_dir": cfg.cache_dir}
    pc_pairs = load_perfcount_pairs(machines, T=T, stats=stats, **pc_kwargs)
    magi = magi_series(cfg, MAGI_MACHINES, T)

    x86 = ARCH_MACHINES["x86"]
    wanted = tuple(dict.fromkeys(tuple(machines) + x86))
    pc_series = perfcount_program_series(wanted, cfg.pc_phase, T, **pc_kwargs)

    train_series = magi[magi_train]
    test_series = magi[magi_test]

    def pair(src, dst, benchmark, src_machine, dst_machine) -> Pair:
        return Pair(
            src=src,
            dst=dst,
            cond=cond_pair(src_machine, dst_machine, stats),
            benchmark=benchmark,
            size=cfg.magi_size,
        )

    ft1: list[Pair] = []
    for machine in x86:
        shared = sorted(set(pc_series.get(machine, {})) & set(train_series))
        ft1 += [
            pair(
                pc_series[machine][b],
                train_series[b],
                b,
                machine,
                magi_train,
            )
            for b in shared
        ]

    ft2_shared = sorted(set(test_series) & set(train_series))
    ft2 = [
        pair(test_series[b], train_series[b], b, magi_test, magi_train)
        for b in ft2_shared
    ]

    test: dict[str, list[Pair]] = {}
    for machine in machines:
        shared = sorted(set(pc_series.get(machine, {})) & set(test_series))
        test[machine] = [
            pair(pc_series[machine][b], test_series[b], b, machine, magi_test)
            for b in shared
        ]
    test[magi_train] = [
        pair(train_series[b], test_series[b], b, magi_train, magi_test)
        for b in sorted(set(train_series) & set(test_series))
    ]

    return {
        "machines": machines,
        "magi_train": magi_train,
        "magi_test": magi_test,
        "stats": stats,
        "pc_pairs": pc_pairs,
        "ft1": ft1,
        "ft2": ft2,
        "test": test,
        "x86": x86,
    }


def _group(machine: str, data: dict) -> str:
    if machine in data["x86"]:
        return "seen_in_ft"
    if machine == data["magi_train"]:
        return "reverse_direction"
    return "zero_shot_arch"


def _channels(pairs: list[Pair]) -> list[str]:
    from perf_pred.data.channels import CHANNELS

    if not pairs:
        return []
    mask = np.stack([p.src.coverage.min(axis=1) > 0 for p in pairs]).all(axis=0)
    return [c for c, keep in zip(CHANNELS, mask) if keep]


def run(ctx: RunContext) -> PipelineResult:
    cfg, spec, data = ctx.cfg, ctx.spec, ctx.data
    variant = spec.variants["scratch"]
    torch.manual_seed(cfg.seed)  # weight init is part of the run's identity
    model = spec.build(cfg, variant).to(ctx.device)

    stages: dict[str, dict] = {}

    # P: PerfCount same-architecture pretraining, both directions.
    stages["P"] = train_stage(
        spec,
        model,
        tensorize(data["pc_pairs"]),
        cfg=cfg,
        epochs=cfg.pretrain_epochs,
        lr=cfg.lr,
        tag="P",
        device=ctx.device,
    )

    # F1: PerfCount x86 -> magi_train.
    stem1 = StemUpdate(cfg.stem_update_f1, cfg.stem_momentum)
    stages["F1"] = train_stage(
        spec,
        model,
        tensorize(data["ft1"]),
        cfg=cfg,
        epochs=cfg.ft1_epochs,
        lr=cfg.ft_lr,
        tag="F1",
        stem=stem1,
        schedule=cfg.ft_lr_schedule,
        device=ctx.device,
    )

    f1_check = score_pairs(spec, model, data["ft1"])

    # F2: magi_test -> magi_train, with F1 replay against forgetting.
    stem2 = StemUpdate(cfg.stem_update_f2, cfg.stem_momentum)
    stages["F2"] = train_stage(
        spec,
        model,
        tensorize(data["ft2"]),
        cfg=cfg,
        epochs=cfg.ft2_epochs,
        lr=cfg.ft_lr,
        tag="F2",
        stem=stem2,
        replay=tensorize(data["ft1"]),
        replay_frac=cfg.ft2_replay,
        schedule=cfg.ft_lr_schedule,
        device=ctx.device,
    )
    f2_check = score_pairs(spec, model, data["ft1"])

    sources: dict[str, dict] = {}
    for machine, pairs in data["test"].items():
        sources[machine] = {
            "group": _group(machine, data),
            "programs": len(pairs),
            "channels": _channels(pairs),
            "model": score_pairs(spec, model, pairs),
            "baselines": baseline_scores(pairs),
            "per_benchmark": per_benchmark(spec, model, pairs),
        }

    report = {
        "protocol": "cross_machine",
        "units": "per_instruction",
        "device": str(ctx.device),
        "claim": "same programs, unseen destination machine",
        "pc_arch": list(cfg.pc_arch),
        "pc_phase": cfg.pc_phase,
        "pc_bins": cfg.pc_bins,
        "pc_phases": "all (F1 uses phase " + str(cfg.pc_phase) + ")",
        "machines": list(data["machines"]),
        "magi_train": data["magi_train"],
        "magi_test": data["magi_test"],
        "magi_test_seen_as_source": True,
        "cond_dim": int(cfg.cond_dim),
        "static_stats": {
            "mean": data["stats"][0].tolist(),
            "std": data["stats"][1].tolist(),
        },
        "pairs": {
            "P": len(data["pc_pairs"]),
            "F1": len(data["ft1"]),
            "F2": len(data["ft2"]),
        },
        "stages": stages,
        "forgetting": {"f1_end": f1_check, "f2_end": f2_check},
        "sources": sources,
    }

    return PipelineResult(
        report=report,
        markdown=markdown(report),
        history={k: v for k, v in stages.items()},
        metrics={m: v["model"] for m, v in sources.items()},
    )


def markdown(r: dict) -> str:
    lines = [
        "# Cross-machine report",
        "",
        f"protocol: `{r['protocol']}`  units: `{r['units']}`",
        "",
        f"claim: {r['claim']}",
        "",
        f"- PerfCount arch: {', '.join(r['pc_arch'])}; P uses {r['pc_phases']}",
        f"- magi_train: `{r['magi_train']}`  magi_test: `{r['magi_test']}`",
        f"- pairs: P {r['pairs']['P']}, F1 {r['pairs']['F1']}, F2 {r['pairs']['F2']}",
        "",
        "## Stages",
        "",
        "| stage | epochs | pairs | loss first | loss last | stem | drift |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in r["stages"].items():
        lines.append(
            f"| {name} | {s.get('epochs')} | {s.get('pairs')} | "
            f"{_f(s.get('loss_first'))} | {_f(s.get('loss_last'))} | "
            f"{s.get('stem_mode', '-')} | {_f(s.get('stem_drift'))} |"
        )
    lines += [
        "",
        "## Test: every source -> magi_test",
        "",
        "| group | source | programs | metric | model | identity | affine |",
        "|---|---|---|---|---|---|---|",
    ]
    for machine, s in r["sources"].items():
        for metric in ("log1p_rmse", "shape_kl", "total_rate_logratio"):
            lines.append(
                f"| {s['group']} | {machine} | {s['programs']} | {metric} | "
                f"{_f(s['model'].get(metric))} | "
                f"{_f(s['baselines']['identity'].get(metric))} | "
                f"{_f(s['baselines']['affine'].get(metric))} |"
            )
    lines += [
        "",
        "## Forgetting check (magi_train destination)",
        "",
        "| metric | end of F1 | end of F2 |",
        "|---|---|---|",
    ]
    for metric in ("log1p_rmse", "shape_kl"):
        lines.append(
            f"| {metric} | {_f(r['forgetting']['f1_end'].get(metric))} | "
            f"{_f(r['forgetting']['f2_end'].get(metric))} |"
        )
    return "\n".join(lines) + "\n"


def _f(x) -> str:
    return "-" if x is None else f"{x:.4f}"
