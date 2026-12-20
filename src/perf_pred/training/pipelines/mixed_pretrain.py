"""Mixed pretrain: one target machine pair, pretrained vs scratch arms."""

from __future__ import annotations

from dataclasses import dataclass

from perf_pred.config.loader import build_cfg
from perf_pred.training import runner
from perf_pred.training.pipelines.splits import folds


@dataclass(frozen=True)
class Cfg:
    target_src: str = ""
    target_dst: str = ""
    folds: int = 4
    pretrain_epochs: int = 40
    finetune_epochs: int = 10
    lr: float | None = None
    finetune_lr: float | None = None


def parse(block: dict) -> Cfg:
    cfg = build_cfg(Cfg, block)
    if not cfg.target_src or not cfg.target_dst:
        raise ValueError("mixed_pretrain needs target_src and target_dst")
    return cfg


def _is_target(pair, cfg: Cfg) -> bool:
    return pair.src_machine == cfg.target_src and pair.dst_machine == cfg.target_dst


def run(ctx) -> None:
    cfg: Cfg = ctx.pipeline_cfg
    baseline_env = ctx.env()
    pairs = ctx.data.pairs
    target = [p for p in pairs if _is_target(p, cfg)]
    if not target:
        raise ValueError(
            f"mixed_pretrain target pair ({cfg.target_src!r}, {cfg.target_dst!r}) "
            "has no sample; check [pairing].pairs"
        )
    others = [p for p in pairs if not _is_target(p, cfg)]
    cases = folds({p.bench_name for p in target}, cfg.folds, ctx.cfg.seed)
    variants = ctx.variants()
    for fold, (fit_names, test_names) in enumerate(cases):
        fit_target = [p for p in target if p.bench_name in fit_names]
        test_target = [p for p in target if p.bench_name in test_names]
        pretrain = [p for p in others if p.bench_name not in test_names]
        for variant in variants:
            env = ctx.env(variant)
            for arm in ("pretrain", "no_pretrain"):
                model, aux = ctx.build(variant)
                if arm == "pretrain" and pretrain:
                    runner.fit(
                        env,
                        ctx.spec,
                        model,
                        aux,
                        variant,
                        pretrain,
                        cfg.pretrain_epochs,
                        lr=cfg.lr,
                        stage="pretrain",
                        arm=arm,
                        fold=fold,
                    )
                runner.fit(
                    env,
                    ctx.spec,
                    model,
                    aux,
                    variant,
                    fit_target,
                    cfg.finetune_epochs,
                    lr=cfg.finetune_lr,
                    stage="finetune",
                    arm=arm,
                    fold=fold,
                )
                ctx.reporter.metrics(
                    runner.evaluate(
                        env,
                        ctx.spec,
                        model,
                        aux,
                        variant,
                        test_target,
                        split="test",
                        arm=arm,
                        fold=fold,
                    )
                )
                ctx.save(
                    model,
                    aux,
                    f"{ctx.cfg.pipeline}_{arm}_{variant.name}_{fold}",
                )
        for name in ctx.spec.baselines:
            ctx.reporter.metrics(
                runner.baseline(
                    baseline_env,
                    name,
                    fit_target,
                    test_target,
                    split="test",
                    fold=fold,
                )
            )
