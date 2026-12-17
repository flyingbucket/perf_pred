"""Shared training mechanics: device, loss, optimizer, one stage, evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from perf_pred.data.schemas import MachineData, Pair
from perf_pred.models.baselines import Pred, fit_affine, identity
from perf_pred.training.channel_metrics import channel_rows
from perf_pred.training.datasets import PairDataset, loader

EPS = 1e-6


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


def _rate_errors(pred_log1p: Tensor, gt_rates: Tensor) -> tuple[Tensor, Tensor]:
    """Per-channel total errors and shape KL without materializing exp(pred)."""
    clipped = pred_log1p.clamp_min(0)
    # expm1(x) = exp(x) * (1 - exp(-x)); shift the sum by its maximum.
    shift = clipped.amax(dim=-1, keepdim=True).detach()
    fraction = -torch.expm1(-clipped)
    mass = torch.exp(-shift) + (torch.exp(clipped - shift) * fraction).sum(
        dim=-1, keepdim=True
    )
    log_total = (shift + mass.log()).squeeze(-1)
    err = (log_total - torch.log1p(gt_rates.sum(-1))).abs()
    log_smoothed = clipped + (fraction + EPS * torch.exp(-clipped)).log()
    log_q = log_smoothed.log_softmax(dim=-1)
    p = gt_rates + EPS
    p = p / p.sum(dim=-1, keepdim=True)
    shape = (p * (p.log() - log_q)).sum(dim=-1)
    return err, shape


def demo_loss(
    pred_log1p: Tensor, gt_rates: Tensor, lam: float
) -> tuple[Tensor, Tensor, Tensor]:
    """``L_mag + lam * L_shape``; the KL term alone is magnitude-blind."""
    gt_log1p = torch.log1p(gt_rates).expand_as(pred_log1p)
    mag_bin = F.huber_loss(pred_log1p, gt_log1p, reduction="mean", delta=1.0)
    err, shape = _rate_errors(pred_log1p, gt_rates)
    mag_tot = F.huber_loss(err, torch.zeros_like(err), delta=1.0)
    mag = mag_bin + mag_tot
    shape = shape.mean()
    return mag + lam * shape, mag, shape


def _metrics_from_log1p(pred_log1p: Tensor, gt_rates: Tensor) -> dict[str, float]:
    pred_log1p = pred_log1p.clamp_min(0)
    err = pred_log1p - torch.log1p(gt_rates)
    total, shape = _rate_errors(pred_log1p, gt_rates)
    return {
        "log1p_rmse": float(err.pow(2).mean().sqrt()),
        "log1p_rmse_per_ch": float(err.pow(2).mean(dim=-1).sqrt().mean()),
        "total_rate_logratio": float(total.mean()),
        "shape_kl": float(shape.mean()),
    }


def _baseline_metrics(pred: Pred, gt: Pred) -> dict[str, float]:
    r_hat = torch.as_tensor(pred.rates, dtype=torch.float32)
    r = torch.as_tensor(gt.rates, dtype=torch.float32)
    scores = _metrics_from_log1p(torch.log1p(r_hat), r)
    scores["total_rate_logratio"] = float(
        (torch.log1p(r_hat.sum(-1)) - torch.log1p(r.sum(-1))).abs().mean()
    )
    return scores


def metrics(pred: Pred, gt: Pred) -> dict[str, float]:
    """Single-pair scores. Dataset reports pool channel numerators and references."""
    scores = _baseline_metrics(pred, gt)
    parts = {}
    for row in channel_rows(
        torch.as_tensor(pred.rates), torch.as_tensor(gt.rates), range(len(gt.rates))
    ):
        values = parts.setdefault(row["metric"], [])
        if row["denominator"]:
            values.append(row["value"])
    scores.update(
        {
            name: sum(values) / len(values) if values else float("nan")
            for name, values in parts.items()
        }
    )
    return scores


@dataclass(frozen=True)
class Env:
    cfg: Any
    machines: Mapping[str, MachineData]
    channels: tuple[str, ...]
    probes_t: int
    device: torch.device
    history: Callable[[dict], None]
    target_probe_library: bool = False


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


def _loss(env, spec, model, aux, variant, batch) -> Tensor:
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
    return loss + env.cfg.aux_coef * extra if extra is not None else loss


def _epoch(env, spec, model, aux, variant, data, opt) -> float:
    model.train()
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


def _val_loss(env, spec, model, aux, variant, pairs: list[Pair]) -> float:
    model.eval()
    total, seen = 0.0, 0
    with torch.no_grad():
        for batch in loader(_dataset(env, pairs), env.cfg.batch_size):
            batch = batch.to(env.device)
            loss = _loss(env, spec, model, aux, variant, batch)
            total, seen = (
                total + float(loss) * len(batch.pairs),
                seen + len(batch.pairs),
            )
    return total / max(seen, 1)


def _state(model) -> dict | None:
    if model is None:
        return None
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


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
) -> None:
    """Train one stage; an optional val loss drives early stopping."""
    if not pairs:
        raise ValueError(f"stage {stage!r} has an empty training set")
    data = loader(
        _dataset(env, pairs),
        env.cfg.batch_size,
        shuffle=True,
        seed=env.cfg.seed if seed is None else seed,
        num_workers=env.cfg.num_workers,
    )
    phases = (
        spec.fit_phases(model, aux, epochs, env.cfg)
        if spec.fit_phases
        else [("", epochs)]
    )
    for phase, count in phases:
        _fit_phase(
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
            val_pairs,
            patience,
        )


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
    val_pairs,
    patience,
):
    opt = _optimizer(spec, model, aux, env.cfg.weight_decay, lr or env.cfg.lr)
    best, state, wait = None, None, 0
    for epoch in range(epochs):
        scale = min(1.0, (epoch + 1) / max(env.cfg.warmup_epochs, 1))
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * scale
        train_loss = _epoch(env, spec, model, aux, variant, data, opt)
        val_loss = (
            None
            if not val_pairs
            else _val_loss(env, spec, model, aux, variant, val_pairs)
        )
        env.history(
            {
                "pipeline": env.cfg.pipeline,
                "arm": arm,
                "mode": variant.name,
                "fold": fold,
                "stage": stage,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
        if val_loss is None:
            continue
        if best is None or val_loss < best:
            best, state, wait = val_loss, (_state(model), _state(aux)), 0
        else:
            wait += 1
            if patience and wait >= patience:
                break
    if state is not None:
        model.load_state_dict(state[0])
        if aux is not None and state[1] is not None:
            aux.load_state_dict(state[1])


def _rows(env, pair, scores, pred, target, mode, split, arm, fold) -> list[dict]:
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
    }
    rows = [{**base, "metric": k, "value": v} for k, v in scores.items()]
    rows.extend({**base, **r} for r in channel_rows(pred, target, env.channels))
    return rows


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
    rows: list[dict] = []
    with torch.no_grad():
        for batch in loader(_dataset(env, pairs), env.cfg.batch_size):
            batch = batch.to(env.device)
            pred, _ = spec.forward(model, aux, batch, variant.probes)
            for pair, logged, target in zip(
                batch.pairs, pred.float().cpu(), batch.gr.float().cpu(), strict=True
            ):
                scores = _metrics_from_log1p(logged, target)
                rows += _rows(
                    env,
                    pair,
                    scores,
                    logged.double().clamp_min(0).expm1(),
                    target,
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
        scores = _baseline_metrics(pred, Pred(rates=pair.dst_rate))
        rows += _rows(
            env,
            pair,
            scores,
            torch.as_tensor(pred.rates),
            torch.as_tensor(pair.dst_rate),
            name,
            split,
            arm,
            fold,
        )
    return rows
