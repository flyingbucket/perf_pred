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

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor

from perf_pred.data.channels import CHANNELS
from perf_pred.data.dataset import model_input
from perf_pred.data.perfcount import pair_cover_mask, series_bundle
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


_MAGI_BUNDLE_KEYS = ("programs", "fingerprint", "rates", "coverage", "i_total")


def _magi_bundle_file(cache_dir, machine: str, size: str, T: int) -> Path:
    return Path(cache_dir) / "magi" / f"{machine}_{size}_T{T}.npz"


def _magi_fingerprint(path: Path, run_ids: list[str]) -> str:
    """What the cached series depends on: the parquet and the chosen runs.

    ``hash()`` is randomised per process, so the digest is a stable sha1: a
    fingerprint that changes every run would rebuild the cache every run.
    """
    digest = hashlib.sha1("\n".join(run_ids).encode("utf-8")).hexdigest()
    return f"{path.stat().st_mtime_ns}:{digest}"


def _read_magi_bundle(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        z = np.load(path)
        if any(k not in z for k in _MAGI_BUNDLE_KEYS):
            return None
        return {
            "programs": [str(p) for p in z["programs"]],
            "fingerprint": [str(f) for f in z["fingerprint"]],
            "rates": z["rates"],
            "coverage": z["coverage"],
            "i_total": z["i_total"],
        }
    except (OSError, ValueError):
        return None


def _write_magi_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        programs=np.array(bundle["programs"]),
        fingerprint=np.array(bundle["fingerprint"]),
        rates=bundle["rates"],
        coverage=bundle["coverage"],
        i_total=np.asarray(bundle["i_total"], dtype=np.float64),
    )
    tmp.replace(path)


def _magi_from_bundle(bundle: dict, i: int, machine: str) -> ProgressSeries:
    return ProgressSeries(
        rates=bundle["rates"][i],
        i_total=float(bundle["i_total"][i]),
        coverage=bundle["coverage"][i],
        meta={"machine": machine},
    )


def magi_series(
    cfg, machines: tuple[str, ...], T: int
) -> dict[str, dict[str, ProgressSeries]]:
    """Per-machine, per-program per-instruction series for one magi size.

    One bundle per ``(machine, size, T)``: rebuilding a parquet costs seconds,
    and the bundle is invalidated only when a parquet or its selected runs
    change.
    """
    manifest = build_manifest(
        cfg.processed,
        sizes=(cfg.magi_size,),
        bins=cfg.bins,
        min_rows_per_bin=cfg.min_rows_per_bin,
        cache_dir=getattr(cfg, "cache_dir", None),
    )
    # Manifest keeps the historical naming: src_run_ids is magi_tp and
    # dst_run_ids is magi_desktop.
    run_keys = {"magi_tp": "dst_run_ids", "magi_desktop": "src_run_ids"}
    wanted: dict[str, dict[str, tuple[Path, list[str]]]] = {m: {} for m in machines}
    for entry in manifest.pairs:
        if entry["dropped_reason"]:
            continue
        for machine in machines:
            key = run_keys.get(machine)
            if key is None:
                continue
            path = cfg.processed / machine / f"{entry['benchmark']}_{entry['size']}.parquet"
            if not path.exists():
                continue
            wanted[machine][entry["benchmark"]] = (
                path,
                sorted(entry[key].values()),
            )

    cache_dir = getattr(cfg, "cache_dir", None)
    out: dict[str, dict[str, ProgressSeries]] = {}
    for machine in machines:
        bundle = (
            None
            if cache_dir is None
            else _read_magi_bundle(
                _magi_bundle_file(cache_dir, machine, cfg.magi_size, T)
            )
        )
        slots = {} if bundle is None else {
            p: i for i, p in enumerate(bundle["programs"])
        }
        fingerprints = {} if bundle is None else {
            p: f for p, f in zip(bundle["programs"], bundle["fingerprint"])
        }
        rows: dict[str, ProgressSeries] = {}
        if bundle is not None:
            rows = {
                p: _magi_from_bundle(bundle, i, machine) for p, i in slots.items()
            }
        changed = [
            bench
            for bench, (path, ids) in wanted[machine].items()
            if fingerprints.get(bench) != _magi_fingerprint(path, ids)
        ]
        for bench in changed:
            path, ids = wanted[machine][bench]
            df = pl.read_parquet(path).filter(pl.col("run_id").is_in(ids))
            if df.height == 0:
                rows.pop(bench, None)
                continue
            rows[bench] = progress_from_parquet(df, CHANNELS, T)
        wanted_benches = sorted(wanted[machine])
        rows = {b: rows[b] for b in wanted_benches if b in rows}
        if cache_dir is not None and (changed or bundle is None or slots.keys() != rows.keys()):
            bundle = {
                "programs": list(rows),
                "fingerprint": [
                    _magi_fingerprint(*wanted[machine][b]) for b in rows
                ],
                "rates": np.stack([rows[b].rates for b in rows]),
                "coverage": np.stack([rows[b].coverage for b in rows]),
                "i_total": np.array([rows[b].i_total for b in rows], dtype=np.float64),
            }
            _write_magi_bundle(
                _magi_bundle_file(cache_dir, machine, cfg.magi_size, T), bundle
            )
        out[machine] = rows
    return out


def perfcount_program_series(
    machines: tuple[str, ...],
    phase: int,
    T: int,
    series_cache: dict | None = None,
    cache_dir=None,
) -> dict[str, dict[str, ProgressSeries]]:
    """(machine, program) -> the PerfCount series for one phase."""
    from perf_pred.data.perfcount import program_name

    cache: dict = {} if series_cache is None else series_cache
    out: dict[str, dict[str, ProgressSeries]] = {}
    for machine in machines:
        slot = (machine, "bundle", T)
        if slot not in cache:
            cache[slot] = series_bundle(machine, T, cache_dir=cache_dir)
        bundle = cache[slot]
        by_prog: dict[str, ProgressSeries] = {}
        for key, series in sorted(bundle.items()):
            bench, ph = key
            if ph == str(phase):
                by_prog[program_name(bench)] = series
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
