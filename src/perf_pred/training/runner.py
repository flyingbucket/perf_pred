"""Shared training mechanics: device, loss, optimizer, one stage, evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from perf_pred.data.schemas import MachineData, Pair
from perf_pred.evaluation.metrics import metrics  # noqa: F401 (historical public API)
from perf_pred.evaluation.metrics import (
    batch_metric_totals,
    rate_errors,
    rows_from_log1p,
    rows_from_rates,
)
from perf_pred.models.baselines import fit_affine, identity
from perf_pred.training.checkpoints import ValidationCheckpoints, restore
from perf_pred.training.datasets import PairDataset, loader


def resolve(name: str) -> torch.device:
    text = name.strip()
    if text == "cpu":
        return torch.device("cpu")
    if text != "cuda" and not text.startswith("cuda:"):
        raise ValueError(f"unknown device {name!r}; use 'cuda', 'cuda:N' or 'cpu'")
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device={text!r} was requested but CUDA is not available; "
            'set device = "cpu" explicitly to train without a GPU'
        )
    return torch.device(text)


def demo_loss(
    pred_log1p: Tensor, gt_rates: Tensor, lam: float
) -> tuple[Tensor, Tensor, Tensor]:
    """``L_mag + lam * L_shape``; the KL term alone is magnitude-blind."""
    gt_log1p = torch.log1p(gt_rates).expand_as(pred_log1p)
    mag_bin = F.huber_loss(pred_log1p, gt_log1p, reduction="mean", delta=1.0)
    err, shape = rate_errors(pred_log1p, gt_rates)
    mag_tot = F.huber_loss(err, torch.zeros_like(err), delta=1.0)
    mag = mag_bin + mag_tot
    shape = shape.mean()
    return mag + lam * shape, mag, shape


@dataclass(frozen=True)
class Env:
    cfg: Any
    machines: Mapping[str, MachineData]
    channels: tuple[str, ...]
    probes_t: int
    device: torch.device
    history: Callable[[dict], None]
    checkpoint_dir: Path
    target_probe_library: bool = False
    channel_scales: tuple[float, ...] = ()


def physical_log_rates(logged: Tensor, factors: Tensor) -> Tensor:
    """Undo linear-rate amplification on signed log1p outputs, before clipping."""
    # In double precision expm1 is accurate near zero. Above 40 the second
    # expression avoids overflow and is algebraically identical.
    z = logged.double()
    scales = factors.double()
    low = (z.clamp(max=40).expm1() / scales).log1p()
    high = z - scales.log() + ((scales - 1) * (-z.clamp_min(40)).exp()).log1p()
    return torch.where(scales == 1, z, torch.where(z > 40, high, low)).to(logged.dtype)


def _dataset(env: Env, pairs: list[Pair]) -> PairDataset:
    return PairDataset(
        pairs,
        env.machines,
        env.channels,
        env.probes_t,
        target_probe_library=env.target_probe_library,
    )


def _optimizer(spec, model, aux, weight_decay: float, lr: float):
    no_decay = {id(p) for p in spec.no_decay(model, aux)}
    params = list(model.parameters()) + ([] if aux is None else list(aux.parameters()))
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in params if id(p) not in no_decay],
                "weight_decay": weight_decay,
            },
            {"params": [p for p in params if id(p) in no_decay], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    for group in opt.param_groups:
        group["base_lr"] = group["lr"]
    return opt


def _objective(env, spec, model, aux, variant, batch) -> tuple[Tensor, Tensor | None]:
    pred = None
    if spec.batch_objective is not None:
        loss, signal = spec.batch_objective(
            model, aux, batch, variant.probes, env.cfg.lam
        )
    else:
        forward = spec.training_forward or spec.forward
        pred, signal = forward(model, aux, batch, variant.probes)
        if spec.prediction_loss is None:
            loss = demo_loss(pred, batch.gr, env.cfg.lam)[0]
        else:
            loss = spec.prediction_loss(pred, batch.gr, env.cfg.lam)
    extra = spec.aux_loss(aux, batch, signal, variant.probes)
    if extra is not None:
        loss = loss + env.cfg.aux_coef * extra
    return loss, pred


def _loss(env, spec, model, aux, variant, batch) -> Tensor:
    return _objective(env, spec, model, aux, variant, batch)[0]


def _epoch(env, spec, model, aux, variant, data, opt) -> float:
    model.train()
    if aux is not None:
        aux.train()
    total = torch.zeros((), dtype=torch.float64, device=env.device)
    seen = 0
    for batch in data:
        batch = batch.to(env.device)
        loss = _loss(env, spec, model, aux, variant, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        batch_size = len(batch.pairs)
        total.add_(loss.detach(), alpha=batch_size)
        seen += batch_size
    # Read the device scalar only after all minibatches have been processed.
    return float(total / max(seen, 1))


@torch.no_grad()
def _epoch_scores(
    env, spec, model, aux, variant, data, *, all_metrics=False
) -> dict[str, float]:
    """Evaluate one fixed state and pool channel contributions across batches."""
    model.eval()
    if aux is not None:
        aux.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=env.device)
    totals = {}
    seen = 0
    for batch in data:
        batch = batch.to(env.device)
        loss, pred = _objective(env, spec, model, aux, variant, batch)
        if pred is None:  # Latent objectives expose their point prediction separately.
            pred, _ = spec.forward(model, aux, batch, variant.probes)
        target = batch.gr
        if env.channel_scales:
            factors = pred.new_tensor(env.channel_scales)[:, None]
            physical = physical_log_rates(pred, factors)
            if spec.name == "resnet-film":
                # Preserve any probe-token penalty while comparing checkpoints
                # on the original prediction objective in physical units.
                extra = loss - demo_loss(pred, target, env.cfg.lam)[0]
                loss = demo_loss(physical, target / factors, env.cfg.lam)[0] + extra
            pred, target = physical, target / factors
        for name, parts in batch_metric_totals(
            pred, target, all_metrics=all_metrics
        ).items():
            if name in totals:
                totals[name].add_(parts)
            else:
                totals[name] = parts
        size = len(batch.pairs)
        loss_sum.add_(loss, alpha=size)
        seen += size
    scores = {"loss": loss_sum / seen}
    for name, (num, den) in totals.items():
        valid = den > 0
        scores[name] = (num / den).masked_fill(~valid, 0).sum() / valid.sum()
    return dict(zip(scores, torch.stack(list(scores.values())).tolist(), strict=True))


def fit(
    env: Env,
    spec,
    model,
    aux,
    variant,
    pairs: list[Pair],
    epochs: int,
    *,
    lr: float | None = None,
    stage: str = "fit",
    arm: str = "",
    fold: int = -1,
    seed: int | None = None,
    val_pairs: list[Pair] | None = None,
    patience: int = 0,
) -> Path | None:
    """Train one stage and restore its best finite validation score when available."""
    if not pairs:
        raise ValueError(f"stage {stage!r} has an empty training set")
    if spec.initialize_prior is not None:
        spec.initialize_prior(model, pairs)
    data = loader(
        _dataset(env, pairs),
        env.cfg.batch_size,
        shuffle=True,
        seed=env.cfg.seed if seed is None else seed,
        num_workers=env.cfg.num_workers,
    )
    train_monitor = loader(data.dataset, env.cfg.batch_size, seed=env.cfg.seed)
    validation = (
        loader(_dataset(env, val_pairs), env.cfg.batch_size, seed=env.cfg.seed)
        if val_pairs
        else None
    )
    phases = (
        spec.fit_phases(model, aux, epochs, env.cfg)
        if spec.fit_phases
        else [("", epochs)]
    )
    macro_checkpoint = None
    for phase, count in phases:
        if count == 0:
            continue
        macro_checkpoint = _fit_phase(
            env,
            spec,
            model,
            aux,
            variant,
            data,
            count,
            lr,
            f"{stage}/{phase}" if phase else stage,
            arm,
            fold,
            train_monitor,
            validation,
            patience,
        )
    return macro_checkpoint


def _fit_phase(
    env,
    spec,
    model,
    aux,
    variant,
    data,
    epochs,
    lr,
    stage,
    arm,
    fold,
    train_monitor,
    validation,
    patience,
):
    opt = _optimizer(spec, model, aux, env.cfg.weight_decay, lr or env.cfg.lr)
    directory = env.checkpoint_dir / "validation" / env.cfg.pipeline / variant.name
    if arm:
        directory /= arm
    if fold >= 0:
        directory /= f"fold-{fold}"
    archive = ValidationCheckpoints(directory / stage)
    criterion = env.cfg.checkpoint_metric
    wait = 0
    for epoch in range(epochs):
        scale = min(1.0, (epoch + 1) / max(env.cfg.warmup_epochs, 1))
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * scale
        train_loss = _epoch(env, spec, model, aux, variant, data, opt)
        train_scores = _epoch_scores(env, spec, model, aux, variant, train_monitor)
        val_scores = (
            _epoch_scores(env, spec, model, aux, variant, validation, all_metrics=True)
            if validation is not None
            else {}
        )
        validation_fields = {f"val_{key}": value for key, value in val_scores.items()}
        improved = criterion in archive.update(epoch + 1, validation_fields, model, aux)
        env.history(
            {
                "pipeline": env.cfg.pipeline,
                "arm": arm,
                "mode": variant.name,
                "fold": fold,
                "stage": stage,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_eval_loss": train_scores["loss"],
                "train_macro_nrmse": train_scores["macro_nrmse"],
                **validation_fields,
                "checkpoint_metric": env.cfg.checkpoint_metric
                if validation is not None
                else None,
                "best_so_far": improved if validation is not None else None,
            }
        )
        if validation is None:
            continue
        if improved:
            wait = 0
        else:
            wait += 1
            if patience and wait >= patience:
                break
    if validation is None or not epochs:
        return None
    if criterion not in archive.best:
        raise ValueError(f"no finite {criterion} in stage {stage!r}")
    restore(archive.path(criterion), model, aux)
    if criterion != "val_macro_nrmse" and "val_macro_nrmse" in archive.best:
        return archive.path("val_macro_nrmse")
    return None


def _report_rows(env, pair, metric_rows, mode, split, arm, fold) -> list[dict]:
    base = {
        "pipeline": env.cfg.pipeline,
        "arm": arm,
        "mode": mode,
        "fold": fold,
        "split": split,
        "benchmark": pair.bench_name,
        "src_machine": pair.src_machine,
        "dst_machine": pair.dst_machine,
        "src_freq": pair.src_freq_float,
        "dst_freq": pair.dst_freq_float,
        "src_phase": pair.src_phase,
        "dst_phase": pair.dst_phase,
    }
    return [{**base, **row} for row in metric_rows]


def evaluate(
    env: Env,
    spec,
    model,
    aux,
    variant,
    pairs: list[Pair],
    *,
    split: str,
    arm: str = "",
    fold: int = -1,
) -> list[dict]:
    """Per-pair metric rows for one variant on ``pairs``."""
    if not pairs:
        return []
    model.eval()
    if aux is not None:
        aux.eval()
    rows: list[dict] = []
    with torch.no_grad():
        for batch in loader(_dataset(env, pairs), env.cfg.batch_size):
            batch = batch.to(env.device)
            pred, _ = spec.forward(model, aux, batch, variant.probes)
            targets = batch.gr
            if env.channel_scales:
                factors = pred.new_tensor(env.channel_scales)[:, None]
                pred, targets = physical_log_rates(pred, factors), targets / factors
            for pair, logged, target in zip(
                batch.pairs, pred.float().cpu(), targets.float().cpu(), strict=True
            ):
                rows += _report_rows(
                    env,
                    pair,
                    rows_from_log1p(logged, target, env.channels),
                    variant.name,
                    split,
                    arm,
                    fold,
                )
    return rows


def baseline(
    env: Env,
    name: str,
    train_pairs: list[Pair],
    pairs: list[Pair],
    *,
    split: str,
    arm: str = "",
    fold: int = -1,
) -> list[dict]:
    """Score ``identity`` or an ``affine`` model fitted on ``train_pairs``."""
    if name == "identity":
        predict = identity
    elif name == "affine":
        if not train_pairs:
            raise ValueError("affine baseline needs a non-empty training set")
        predict = fit_affine(train_pairs).predict
    else:
        raise ValueError(f"unknown baseline {name!r}")
    rows: list[dict] = []
    for pair in pairs:
        pred = predict(pair)
        rates, target = torch.as_tensor(pred.rates), torch.as_tensor(pair.dst_rate)
        if env.channel_scales:
            factors = rates.new_tensor(env.channel_scales)[:, None]
            rates, target = rates / factors, target / factors
        rows += _report_rows(
            env,
            pair,
            rows_from_rates(
                rates,
                target,
                env.channels,
            ),
            name,
            split,
            arm,
            fold,
        )
    return rows
