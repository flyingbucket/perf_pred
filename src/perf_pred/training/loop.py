"""Training loop and scoring shared by the protocol pipelines.

This module owns the torch side of a stage: turning ``Pair`` objects into an
in-memory tensor bank, running the fit loop, and scoring.  It reads no files
and knows nothing about magi or PerfCount, so a pipeline can pair machines
however its protocol requires and still reuse one loop.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from perf_pred.data.schemas import Pair
from perf_pred.models.baselines import Pred
from perf_pred.models.spec import ModelSpec, pred_from_tensors
from perf_pred.training.device import batch_to, model_device
from perf_pred.training.losses import demo_loss
from perf_pred.training.metrics import _pred_from_series, metrics
from perf_pred.training.stem_update import StemUpdate

COND_DIM = 48
"""``[z(src), z(dst), z(dst) - z(src)]`` over 16 static features."""


def tensorize(pairs: list[Pair]) -> dict[str, Tensor]:
    """Static-conditioned translation batch from ``Pair`` objects."""
    if not pairs:
        empty = torch.zeros(0, 0, 1)
        return {
            "x": empty,
            "cond": torch.zeros(0, COND_DIM),
            "gr": empty,
        }
    return {
        "x": _t([p.src.log_input() for p in pairs]),
        "cond": _t([p.cond for p in pairs]),
        "gr": _t([p.dst.rates for p in pairs]),
    }


def _t(arrays: list[np.ndarray]) -> Tensor:
    return torch.as_tensor(
        np.ascontiguousarray(np.nan_to_num(np.stack(arrays)), dtype=np.float32)
    )


def _device_of(model) -> torch.device:
    """Scoring only needs a device; a stub model in tests has none."""
    return torch.device("cpu") if model is None else model_device(model)


def _gather(data: dict[str, Tensor], idx) -> dict[str, Tensor]:
    sel = torch.as_tensor(idx, dtype=torch.long, device=data["x"].device)
    return {k: v[sel] for k, v in data.items()}


def _merge(a: dict[str, Tensor], b: dict[str, Tensor]) -> dict[str, Tensor]:
    return {k: torch.cat([a[k], b[k]], dim=0) for k in a}


def _batches(data: dict[str, Tensor], cfg, rng) -> list[dict[str, Tensor]]:
    """One epoch of batches, sliced from the in-memory corpus.

    The corpus is already a tensor bank, so a worker process would copy the
    same bytes through an IPC queue and nothing else: no parsing, no decoding,
    no augmentation.  Slicing in-process is both faster and necessary, because
    forking after the CUDA context exists is not safe.
    """
    n = int(data["x"].shape[0])
    order = rng.permutation(n)
    return [
        _gather(data, order[start : start + cfg.batch_size])
        for start in range(0, n, cfg.batch_size)
    ]


# --------------------------------------------------------------------------- #
# fitting


LR_SCHEDULES = ("cosine", "constant")


def _lr_at(schedule: str, base: float, frac: float) -> float:
    """Learning rate at ``frac`` of the stage."""
    if schedule == "constant":
        return base
    if schedule == "cosine":
        return base * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
    raise ValueError(f"unknown lr schedule {schedule!r}; choose from {LR_SCHEDULES}")


def train_stage(
    spec: ModelSpec,
    model,
    data: dict[str, Tensor],
    *,
    cfg,
    epochs: int,
    lr: float,
    tag: str,
    stem: StemUpdate | None = None,
    replay: dict[str, Tensor] | None = None,
    replay_frac: float = 0.0,
    schedule: str = "cosine",
    device: torch.device | None = None,
) -> dict:
    """Fit ``model`` on one machine-pair stage; returns a short history."""
    n = int(data["x"].shape[0])
    if n == 0 or epochs <= 0:
        return {"epochs": 0, "pairs": n}

    device = _device_of(model) if device is None else device
    if replay is not None:
        replay = batch_to(replay, device)
    if stem is not None:
        stem.begin(model)

    params = [p for p in spec.parameters(model, None) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay)
    torch.manual_seed(cfg.seed)
    replay_n = 0 if replay is None else int(replay["x"].shape[0])
    steps = max(1, epochs * ((n + cfg.batch_size - 1) // cfg.batch_size))
    total = 0
    history = []
    step = 0
    model.train()
    for epoch in range(epochs):
        rng = np.random.default_rng(cfg.seed + epoch)
        losses = []
        for batch in _batches(data, cfg, rng):
            batch = batch_to(batch, device)
            k = int(round(replay_frac * batch["x"].shape[0]))
            if replay is not None and k > 0:
                extra = rng.integers(0, replay_n, k)
                batch = _merge(batch, _gather(replay, extra))
            cur_lr = _lr_at(schedule, lr, step / steps)
            for group in opt.param_groups:
                group["lr"] = cur_lr
            pred, _ = spec.forward(model, None, batch, "off")
            loss, _, _ = demo_loss(pred, batch["gr"], lam=cfg.lam, weight=None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if stem is not None:
                stem.after_step(model)
            losses.append(float(loss.detach()))
            total += 1
            step += 1
        history.append(float(np.mean(losses)) if losses else float("nan"))
    model.eval()
    out = {
        "epochs": epochs,
        "pairs": n,
        "steps": total,
        "loss_first": history[0] if history else None,
        "loss_last": history[-1] if history else None,
    }
    out["lr_schedule"] = schedule
    if stem is not None:
        out["stem_mode"] = stem.mode
        out["stem_momentum"] = stem.momentum
        out["stem_drift"] = stem.drift(model)
    if replay_frac > 0 and replay_n:
        out["replay_frac"] = replay_frac
    out["tag"] = tag
    return out


def score_pairs(spec: ModelSpec, model, pairs: list[Pair]) -> dict:
    """Mean ``metrics`` over pairs for one already-trained model."""
    if not pairs:
        return {}
    data = batch_to(tensorize(pairs), _device_of(model))
    with torch.no_grad():
        pred, _ = spec.forward(model, None, data, "off")
    pred_np = pred_from_tensors(pred)
    rows = [
        metrics(_pred_from_series_like(pred_np, i), _pred_from_series(p.dst))
        for i, p in enumerate(pairs)
    ]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def _pred_from_series_like(pred, i: int) -> Pred:
    return Pred(rates=pred.rates[i])


def per_benchmark(spec: ModelSpec, model, pairs: list[Pair]) -> dict:
    """Metric row per program, for reports that must show dispersion."""
    if not pairs:
        return {}
    data = batch_to(tensorize(pairs), _device_of(model))
    with torch.no_grad():
        pred, _ = spec.forward(model, None, data, "off")
    pred_np = pred_from_tensors(pred)
    out = {}
    for i, p in enumerate(pairs):
        m = metrics(_pred_from_series_like(pred_np, i), _pred_from_series(p.dst))
        out[f"{p.benchmark}/{p.role}"] = m
    return out


def baseline_scores(pairs: list[Pair]) -> dict:
    """Identity and per-channel log-affine scores on the same pairs.

    ``affine`` is refitted for every pair with that program left out, so the
    baseline never sees the program it is scored on.
    """
    from perf_pred.models.baselines import fit_affine, identity

    if not pairs:
        return {}
    rows = {"identity": [], "affine": []}
    for i, p in enumerate(pairs):
        fit = [q for j, q in enumerate(pairs) if j != i] or pairs
        model = fit_affine(fit)
        gt = _pred_from_series(p.dst)
        rows["identity"].append(metrics(identity(p), gt))
        rows["affine"].append(metrics(model.predict(p), gt))
    return {
        key: {k: float(np.mean([r[k] for r in vals])) for k in vals[0]}
        for key, vals in rows.items()
    }
