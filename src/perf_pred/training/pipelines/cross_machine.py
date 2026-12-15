"""Cross-machine training over explicitly configured directed pairs."""

from __future__ import annotations

from dataclasses import dataclass

from perf_pred.config.loader import build_cfg
from perf_pred.config.pairing import parse_pairing_cfg
from perf_pred.data.schemas import Pair
from perf_pred.pairing.spec import MachinePair, PairingCfg
from perf_pred.training import runner


@dataclass(frozen=True)
class Cfg:
    pretrain_pairs: tuple[MachinePair, ...] = ()
    finetune_pairs: tuple[MachinePair, ...] = ()
    test_pairs: tuple[MachinePair, ...] = ()
    epochs: int = 40
    finetune_epochs: int = 10
    lr: float | None = None
    finetune_lr: float | None = None

    @property
    def pairs(self) -> tuple[MachinePair, ...]:
        return tuple(
            dict.fromkeys(self.pretrain_pairs + self.finetune_pairs + self.test_pairs)
        )

    @property
    def training_machines(self) -> set[str]:
        return {
            machine
            for pair in self.pretrain_pairs + self.finetune_pairs
            for machine in (pair.src, pair.dst)
        }


def parse(block: dict, pairing: PairingCfg | None = None) -> Cfg:
    if pairing is None:
        pairing = PairingCfg()
    if pairing.pairs:
        raise ValueError("cross_machine expects pairs in its stage lists")
    block = dict(block)
    for key in ("pretrain_pairs", "finetune_pairs", "test_pairs"):
        block[key] = parse_pairing_cfg(
            {
                "pairs": block.pop(key, ()),
                "phase_match": pairing.phase_match,
                "length_tol": pairing.length_tol,
            }
        ).pairs
    cfg = build_cfg(Cfg, block)
    if not cfg.pretrain_pairs or not cfg.test_pairs:
        raise ValueError("cross_machine requires pretrain_pairs and test_pairs")
    train_dirs = {(p.src, p.dst) for p in cfg.pretrain_pairs + cfg.finetune_pairs}
    test_dirs = {(p.src, p.dst) for p in cfg.test_pairs}
    if overlap := train_dirs & test_dirs:
        raise ValueError(
            f"cross_machine training and test pairs overlap: {sorted(overlap)}"
        )
    if len(cfg.pairs) != len(train_dirs | test_dirs):
        raise ValueError(
            "cross_machine repeated pairs must use the same pairing settings"
        )
    return cfg


def _select(
    pairs: list[Pair], requested: tuple[MachinePair, ...], stage: str
) -> list[Pair]:
    directions = {(pair.src, pair.dst) for pair in requested}
    selected = [p for p in pairs if (p.src_machine, p.dst_machine) in directions]
    if missing := directions - {(p.src_machine, p.dst_machine) for p in selected}:
        raise ValueError(
            f"cross_machine {stage} pairs have no samples: {sorted(missing)}"
        )
    return selected


def run(ctx) -> None:
    cfg: Cfg = ctx.pipeline_cfg
    pairs = ctx.data.pairs
    pretrain = _select(pairs, cfg.pretrain_pairs, "pretrain")
    finetune = _select(pairs, cfg.finetune_pairs, "finetune")
    test = _select(pairs, cfg.test_pairs, "test")
    for variant in ctx.variants():
        env = ctx.env(variant)
        model, aux = ctx.build(variant)
        runner.fit(
            env,
            ctx.spec,
            model,
            aux,
            variant,
            pretrain,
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
    train = _select(pairs, cfg.pretrain_pairs + cfg.finetune_pairs, "training")
    env = ctx.env()
    for name in ctx.spec.baselines:
        ctx.reporter.metrics(runner.baseline(env, name, train, test, split="test"))
