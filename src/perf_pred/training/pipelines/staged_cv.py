"""Staged cross-validation: benchmark k-fold, one model per fold and mode."""

from __future__ import annotations

from dataclasses import dataclass

from perf_pred.config.loader import build_cfg
from perf_pred.training import runner
from perf_pred.training.pipelines.splits import folds


@dataclass(frozen=True)
class Cfg:
    folds: int = 4
    epochs: int = 30
    lr: float | None = None


def parse(block: dict) -> Cfg:
    return build_cfg(Cfg, block)


def run(ctx) -> None:
    cfg: Cfg = ctx.pipeline_cfg
    baseline_env = ctx.env()
    pairs = ctx.data.pairs
    cases = folds({p.bench_name for p in pairs}, cfg.folds, ctx.cfg.seed)
    variants = ctx.variants()
    for fold, (train_names, test_names) in enumerate(cases):
        train = [p for p in pairs if p.bench_name in train_names]
        test = [p for p in pairs if p.bench_name in test_names]
        for variant in variants:
            env = ctx.env(variant)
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
                stage="fit",
                fold=fold,
            )
            ctx.reporter.metrics(
                runner.evaluate(
                    env,
                    ctx.spec,
                    model,
                    aux,
                    variant,
                    test,
                    split="test",
                    fold=fold,
                )
            )
            ctx.save(model, aux, f"{ctx.cfg.pipeline}_{variant.name}_{fold}")
        for name in ctx.spec.baselines:
            ctx.reporter.metrics(
                runner.baseline(
                    baseline_env, name, train, test, split="test", fold=fold
                )
            )
