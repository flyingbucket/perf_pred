"""Cross-machine: hold out one destination, optionally finetune on its sources."""

from __future__ import annotations

from dataclasses import dataclass

from perf_pred.config.loader import build_cfg
from perf_pred.training import runner


@dataclass(frozen=True)
class Cfg:
    holdout_machine: str = ""
    epochs: int = 40
    finetune_epochs: int = 10
    lr: float | None = None
    finetune_lr: float | None = None
    strict_holdout: bool = False


def parse(block: dict) -> Cfg:
    cfg = build_cfg(Cfg, block)
    if not cfg.holdout_machine:
        raise ValueError("cross_machine needs holdout_machine")
    return cfg


def run(ctx) -> None:
    cfg: Cfg = ctx.pipeline_cfg
    env = ctx.env()
    pairs = ctx.data.pairs
    if cfg.holdout_machine not in ctx.data.machines:
        raise ValueError(
            f"cross_machine holdout_machine {cfg.holdout_machine!r} is not "
            f"loaded; loaded: {sorted(ctx.data.machines)}"
        )
    train = [
        p for p in pairs
        if p.dst_machine != cfg.holdout_machine
        and (not cfg.strict_holdout or p.src_machine != cfg.holdout_machine)
    ]
    test = [
        p for p in pairs
        if p.dst_machine == cfg.holdout_machine
        and (not cfg.strict_holdout or p.src_machine != cfg.holdout_machine)
    ]
    if not train:
        raise ValueError("cross_machine has no training pair outside the holdout")
    if not test:
        raise ValueError(f"cross_machine has no pair targeting {cfg.holdout_machine!r}")
    finetune = [p for p in train if p.src_machine == cfg.holdout_machine]
    for variant in ctx.variants():
        model, aux = ctx.build(variant)
        runner.fit(
            env,
            ctx.spec,
            model,
            aux,
            variant,
            train,
            cfg.epochs,
            lr=cfg.lr,
            stage="pretrain",
        )
        if finetune:
            runner.fit(
                env,
                ctx.spec,
                model,
                aux,
                variant,
                finetune,
                cfg.finetune_epochs,
                lr=cfg.finetune_lr,
                stage="finetune",
            )
        ctx.reporter.metrics(
            runner.evaluate(env, ctx.spec, model, aux, variant, test, split="test")
        )
        ctx.save(model, aux, f"{ctx.cfg.pipeline}_{variant.name}")
    for name in ctx.spec.baselines:
        ctx.reporter.metrics(runner.baseline(env, name, train, test, split="test"))
