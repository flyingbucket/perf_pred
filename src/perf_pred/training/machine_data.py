"""Shared machinery for the machine-pair protocols.

Both ``cross_machine`` and ``mixed_pretrain`` train one translator on
per-instruction series from several machines.  They differ only in what they
hold out at evaluation time, so the loading, tensorizing and fitting code lives
here once.

Every sample is a static-conditioned pair: the source and destination series
plus ``[z(src), z(dst), z(dst) - z(src)]``.  No probe series is used, and no
machine identity is learnable, so the only signal about the destination is the
hardware vector.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from perf_pred.data.channels import CHANNELS
from perf_pred.data.dataset import model_input
from perf_pred.data.perfcount import pair_cover_mask, perfcount_series
from perf_pred.data.prep import build_manifest
from perf_pred.data.progress import progress_from_parquet
from perf_pred.data.schemas import Pair, ProgressSeries
from perf_pred.models.spec import ModelSpec, pred_from_tensors
from perf_pred.training.device import batch_to, is_cuda, model_device
from perf_pred.training.losses import demo_loss
from perf_pred.training.metrics import _pred_from_series, metrics
from perf_pred.training.stem_update import StemUpdate


# --------------------------------------------------------------------------- #
# magi loading


def magi_series(
    cfg, machines: tuple[str, ...], T: int
) -> dict[str, dict[str, ProgressSeries]]:
    """Per-machine, per-program per-instruction series for one magi size."""
    manifest = build_manifest(
        cfg.processed,
        sizes=(cfg.magi_size,),
        bins=cfg.bins,
        min_rows_per_bin=cfg.min_rows_per_bin,
    )
    out: dict[str, dict[str, ProgressSeries]] = {m: {} for m in machines}
    # Manifest keeps the historical naming: src_run_ids is magi_tp and
    # dst_run_ids is magi_desktop.
    run_keys = {"magi_tp": "dst_run_ids", "magi_desktop": "src_run_ids"}
    for entry in manifest.pairs:
        if entry["dropped_reason"]:
            continue
        bench = entry["benchmark"]
        for machine in machines:
            key = run_keys.get(machine)
            if key is None:
                continue
            path = cfg.processed / machine / f"{bench}_{entry['size']}.parquet"
            if not path.exists():
                continue
            df = pl.read_parquet(path).filter(
                pl.col("run_id").is_in(list(entry[key].values()))
            )
            if df.height == 0:
                continue
            out[machine][bench] = progress_from_parquet(df, CHANNELS, T)
    return out


def perfcount_program_series(
    machines: tuple[str, ...],
    phase: int,
    T: int,
    series_cache: dict | None = None,
    cache_dir=None,
) -> dict[str, dict[str, ProgressSeries]]:
    """(machine, program) -> the PerfCount series for one phase."""
    from perf_pred.data.perfcount import perfcount_index, program_name

    cache: dict = {} if series_cache is None else series_cache
    out: dict[str, dict[str, ProgressSeries]] = {}
    for machine in machines:
        index = perfcount_index(machine)
        by_prog: dict[str, ProgressSeries] = {}
        for (bench, ph), path in sorted(index.items()):
            if ph != str(phase):
                continue
            slot = (machine, (bench, ph))
            if slot not in cache:
                cache[slot] = perfcount_series(path, T, machine, cache_dir=cache_dir)
            by_prog[program_name(bench)] = cache[slot]
        out[machine] = by_prog
    return out


# --------------------------------------------------------------------------- #
# tensors


def tensorize(pairs: list[Pair]) -> dict[str, Tensor]:
    """Static-conditioned translation batch from ``Pair`` objects."""
    if not pairs:
        n = len(CHANNELS)
        empty = torch.zeros(0, n, 1)
        return {
            "x": empty,
            "cond": torch.zeros(0, 40),
            "gr": empty,
            "mask": empty,
        }
    return {
        "x": _t([model_input(p.src) for p in pairs]),
        "cond": _t([p.cond for p in pairs]),
        "gr": _t([p.dst.rates for p in pairs]),
        "mask": _t([pair_cover_mask(p) for p in pairs]),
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


class _BatchDataset(Dataset):
    """Row view over precomputed tensors, so loader workers can do the slicing.

    The tensors stay on the CPU in the main process; a worker hands back one
    pinned batch and the loop copies it to the accelerator.
    """

    def __init__(self, data: dict[str, Tensor]):
        self.data = data

    def __len__(self) -> int:
        return int(self.data["x"].shape[0])

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        return {k: v[i] for k, v in self.data.items()}


def _stack(samples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: torch.stack([s[k] for s in samples]) for k in samples[0]}


def _loader(
    data: dict[str, Tensor], cfg, device: torch.device, epoch: int
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(cfg.seed + epoch)
    workers = int(cfg.num_workers)
    return DataLoader(
        _BatchDataset(data),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=_stack,
        num_workers=workers,
        pin_memory=is_cuda(device),
        persistent_workers=workers > 0,
    )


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
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    replay_n = 0 if replay is None else int(replay["x"].shape[0])
    steps = max(1, epochs * ((n + cfg.batch_size - 1) // cfg.batch_size))
    total = 0
    history = []
    step = 0
    model.train()
    for epoch in range(epochs):
        losses = []
        for batch in _loader(data, cfg, device, epoch):
            batch = batch_to(batch, device)
            k = int(round(replay_frac * batch["x"].shape[0]))
            if replay is not None and k > 0:
                extra = rng.integers(0, replay_n, k)
                batch = _merge(batch, _gather(replay, extra))
            cur_lr = _lr_at(schedule, lr, step / steps)
            for group in opt.param_groups:
                group["lr"] = cur_lr
            pred, _ = spec.forward(model, None, batch, "off")
            loss, _, _ = demo_loss(pred, batch["gr"], lam=cfg.lam, weight=batch["mask"])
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
        metrics(
            _pred_from_series_like(pred_np, i),
            _pred_from_series(p.dst),
            pair_cover_mask(p),
        )
        for i, p in enumerate(pairs)
    ]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def _pred_from_series_like(pred, i: int):
    from perf_pred.models.baselines import Pred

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
        m = metrics(
            _pred_from_series_like(pred_np, i),
            _pred_from_series(p.dst),
            pair_cover_mask(p),
        )
        out[f"{p.benchmark}/{p.size}"] = m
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
        mask = pair_cover_mask(p)
        rows["identity"].append(metrics(identity(p), gt, mask))
        rows["affine"].append(metrics(model.predict(p), gt, mask))
    return {
        key: {k: float(np.mean([r[k] for r in vals])) for k in vals[0]}
        for key, vals in rows.items()
    }


@dataclass
class Pairsets:
    """Training and test pairs a protocol hands to the report."""

    train: dict[str, list[Pair]]
    test: dict[str, list[Pair]]
