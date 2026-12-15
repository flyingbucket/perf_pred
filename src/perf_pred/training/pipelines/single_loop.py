"""Single loop: one benchmark train/val/test split with early stopping."""

from __future__ import annotations

from dataclasses import dataclass

from perf_pred.config.loader import build_cfg
from perf_pred.training import runner
from perf_pred.training.pipelines.splits import split


@dataclass(frozen=True)
class Cfg:
    epochs: int = 150
    patience: int = 40
    val_frac: float = 0.15
    test_frac: float = 0.15
    lr: float | None = None


def parse(block: dict) -> Cfg:
    return build_cfg(Cfg, block)


def run(ctx) -> None:
    cfg: Cfg = ctx.pipeline_cfg
    pairs = ctx.data.pairs
    train_names, val_names, test_names = split(
        {p.bench_name for p in pairs}, cfg.val_frac, cfg.test_frac, ctx.cfg.seed
    )
    train = [p for p in pairs if p.bench_name in train_names]
    val = [p for p in pairs if p.bench_name in val_names]
    test = [p for p in pairs if p.bench_name in test_names]
    for variant in ctx.variants():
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
            val_pairs=val,
            patience=cfg.patience,
        )
        ctx.reporter.metrics(
            runner.evaluate(env, ctx.spec, model, aux, variant, test, split="test")
        )
        ctx.save(model, aux, f"{ctx.cfg.pipeline}_{variant.name}")
    env = ctx.env()
    for name in ctx.spec.baselines:
        ctx.reporter.metrics(runner.baseline(env, name, train, test, split="test"))
