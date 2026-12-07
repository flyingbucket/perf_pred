"""Plan 6: hybrid pretraining, composition-supervised ranker, big finetune.

Stage 1 learns the cross-machine translator on hybrid microbenchmark pairs with
uniform probe weights.  Stage 2 learns the ranker that maps a source-program
signature to soft weights over the static probe library, supervised by the
hybrid segment-time composition.  Stage 3 finetunes on the 45 big-program pairs
and reports held-out metrics plus a counterfactual probe-drop test.

Loss, FiLM trunk, T=128 and the residual translation head are unchanged from
plans 2/3.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from perf_pred.models.baselines import fit_affine, identity
from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.corpus import DST_MACHINE, SRC_MACHINE, load_pairs_corpus, load_probe_bank
from perf_pred.data.dataset import load_pairs, model_input, pair_mask
from perf_pred.training.losses import demo_loss
from perf_pred.models.cnn import ProgressCNN, reconstruct
from perf_pred.models.ranker import Ranker
from perf_pred.models.variants import BASELINES, TRAINED_VARIANTS, VARIANTS, Variant
from perf_pred.data.features import cond_vector, signature, signature_stats
from perf_pred.data.prep import build_manifest
from perf_pred.data.probe_library import build_library, composition_target, load_library
from perf_pred.data.schemas import Pair, SeriesPair
from perf_pred.config import (
    build_cfg,
    default_stamp,
    load_run_config,
    run_dir as run_path,
    write_config_snapshot,
    write_run_meta,
)
from perf_pred.training.train import metrics, _pred_from_series

_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]


# --------------------------------------------------------------------------- #
# tensor assembly


def _normalize_cond(cond: np.ndarray) -> np.ndarray:
    """Per-sample z-score of the 40 static features.

    A machine pair contributes one constant vector, so cross-sample
    standardization would collapse it to zero.  Per-sample z-scoring keeps the
    relative pattern of the two machines and still removes raw unit scale.
    """
    m = cond.mean(axis=-1, keepdims=True)
    s = cond.std(axis=-1, keepdims=True) + 1e-6
    return (cond - m) / s


def _cond_vector() -> np.ndarray:
    return cond_vector()


def _pair_arrays(pairs: list[SeriesPair], probes: np.ndarray) -> dict[str, np.ndarray]:
    cond = _normalize_cond(_cond_vector())
    return {
        "x": np.stack([model_input(p.src) for p in pairs]),
        "cond": np.stack([cond for _ in pairs]),
        "gr": np.stack([p.dst.rates[_IDX] for p in pairs]),
        "gd": np.stack([p.dst.durations for p in pairs]),
        "mask": np.stack([pair_mask(p.dst) for p in pairs]),
        "sig": np.stack([signature(p.src) for p in pairs]),
        "probes": probes,
    }


def _tensors(arrays: dict[str, np.ndarray], idx: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    def take(a):
        return a[idx] if idx is not None else a

    return {
        "x": torch.tensor(take(arrays["x"]), dtype=torch.float32),
        "cond": torch.tensor(take(arrays["cond"]), dtype=torch.float32),
        "gr": torch.tensor(take(arrays["gr"]), dtype=torch.float32),
        "gd": torch.tensor(take(arrays["gd"]), dtype=torch.float32),
        "mask": torch.tensor(take(arrays["mask"]), dtype=torch.float32),
        "sig": torch.tensor(take(arrays["sig"]), dtype=torch.float32),
        "probes": torch.tensor(arrays["probes"], dtype=torch.float32),
    }


def _expand_probes(probes: torch.Tensor, b: int) -> torch.Tensor:
    return probes.unsqueeze(0).expand(b, -1, -1, -1)


def _forward(model, t: dict[str, torch.Tensor], weights: torch.Tensor | None, use_probes: bool):
    b = t["x"].shape[0]
    ps = _expand_probes(t["probes"], b) if use_probes else None
    pw = weights if use_probes else None
    dr, dd = model(t["x"], t["cond"], probe_series=ps, probe_weights=pw)
    return reconstruct(t["x"], dr, dd)


def _plan(pair: SeriesPair) -> list[tuple[int, tuple[int, ...]]]:
    comp = pair.src_meta.get("composition") or {}
    return [(s["fn"], tuple(s["params"])) for s in comp.get("segments", [])]


def _check_plans(pairs: list[SeriesPair]) -> None:
    """Refuse to train if the two machines executed different segment plans.

    A shared RNG between planning and kernels made later segments diverge by
    machine speed; the fixed collector keeps them identical per seed."""
    bad = [p.bench for p in pairs if _plan(p) != _plan(SeriesPair(
        src=p.dst, dst=p.src, bench=p.bench, src_meta=p.dst_meta, dst_meta=p.src_meta))]
    if bad:
        raise SystemExit(
            f"{len(bad)} hybrid pairs have mismatched segment plans across machines "
            f"(e.g. {bad[:3]}); re-collect with the fixed binary before training"
        )


def _split(items: list, n_test: int, n_val: int, seed: int):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(items)))
    test = [items[i] for i in order[:n_test]]
    val = [items[i] for i in order[n_test : n_test + n_val]]
    train = [items[i] for i in order[n_test + n_val :]]
    return train, val, test


def _split_big(pairs: list[Pair], n_test: int, n_val: int, seed: int):
    """Split by benchmark so ref/test sizes of one program never straddle."""
    benches = sorted({p.benchmark for p in pairs})
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(benches)))
    test_b = {benches[i] for i in order[:n_test]}
    val_b = {benches[i] for i in order[n_test : n_test + n_val]}
    train_b = set(benches) - test_b - val_b
    train = [p for p in pairs if p.benchmark in train_b]
    val = [p for p in pairs if p.benchmark in val_b]
    test = [p for p in pairs if p.benchmark in test_b]
    return train, val, test


# --------------------------------------------------------------------------- #
# stage 1: translator pretraining


@dataclass
class Stage1Result:
    model: ProgressCNN
    best_val: float
    history: list[dict] = field(default_factory=list)


def _probe_weights(pairs: list[SeriesPair], library: dict | None, n_probes: int) -> np.ndarray:
    """Per-program probe weights for stage 1.

    Uniform weights give the encoder the same input for every program, so it
    learns to suppress that input (the probe embedding collapsed in plan 6).
    Hybrid pairs carry the segment composition, which maps to a sharp probe
    mixture; use it to keep the probe pathway informative. Pairs without a
    composition (pure corpora) fall back to uniform.
    """
    uniform = np.full(n_probes, 1.0 / n_probes)
    out = []
    for p in pairs:
        w = composition_target(p.shares, library) if (library and p.shares) else uniform
        out.append(w)
    return np.stack(out)


def train_stage1(
    train: list[SeriesPair],
    val: list[SeriesPair],
    probes: np.ndarray,
    writer: SummaryWriter,
    tag: str,
    library: dict | None = None,
    epochs: int = 150,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    lam: float = 0.1,
    use_probes: bool = True,
    init_state: dict | None = None,
    seed: int = 42,
) -> Stage1Result:
    torch.manual_seed(seed)
    arrays = _pair_arrays(train, probes)
    va = _tensors(_pair_arrays(val, probes))
    tr = _tensors(arrays)
    n = len(train)
    model = ProgressCNN(cond_dim=40, T=128)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    pw_train = torch.tensor(_probe_weights(train, library, probes.shape[0]), dtype=torch.float32)
    pw_val = torch.tensor(_probe_weights(val, library, probes.shape[0]), dtype=torch.float32)
    rng = np.random.default_rng(seed)
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for i in range(0, n, 8):
            idx = order[i : i + 8]
            batch = _tensors(arrays, idx)
            pw = pw_train[idx]
            pr, pd = _forward(model, batch, pw, use_probes)
            loss, _, _ = demo_loss(pr, pd, batch["gr"], batch["gd"], lam=lam, weight=batch["mask"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            pr, pd = _forward(model, va, pw_val, use_probes)
            vl, _, _ = demo_loss(pr, pd, va["gr"], va["gd"], lam=lam, weight=va["mask"])
        vl = float(vl)
        writer.add_scalar(f"{tag}/train_loss", total / n, epoch)
        writer.add_scalar(f"{tag}/val_loss", vl, epoch)
        history.append({"epoch": epoch, "train": total / n, "val": vl})
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return Stage1Result(model=model, best_val=best, history=history)


# --------------------------------------------------------------------------- #
# stage 2: ranker pretraining on composition labels


def train_stage2(
    train: list[SeriesPair],
    val: list[SeriesPair],
    library: dict,
    sig_stats: tuple[np.ndarray, np.ndarray],
    writer: SummaryWriter,
    epochs: int = 150,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[Ranker, dict]:
    mean, std = sig_stats
    n_l = library["n"]

    def targets(pairs):
        out = []
        for p in pairs:
            t = composition_target(p.shares, library) if p.shares else np.full(n_l, 1.0 / n_l)
            out.append(t)
        return torch.tensor(np.stack(out), dtype=torch.float32)

    def sigs(pairs):
        return torch.tensor(np.stack([(signature(p.src) - mean) / std for p in pairs]), dtype=torch.float32)

    tr_s, tr_t = sigs(train), targets(train)
    va_s, va_t = sigs(val), targets(val)

    def kl(t: torch.Tensor, w: torch.Tensor) -> float:
        """KL(t || w); t is a distribution, so H(t) is finite."""
        ce = -(t * torch.log(w + 1e-8)).sum(-1).mean()
        ent = -(t * torch.log(t + 1e-8)).sum(-1).mean()
        return float(ce - ent)

    uniform_kl = float(np.log(n_l)) - float(-(va_t * torch.log(va_t + 1e-8)).sum(-1).mean())

    torch.manual_seed(seed)
    ranker = Ranker(sig_dim=tr_s.shape[1], n_probes=n_l)
    opt = torch.optim.Adam(ranker.parameters(), lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        ranker.train()
        order = rng.permutation(len(train))
        for i in range(0, len(train), 16):
            idx = order[i : i + 16]
            w = ranker(tr_s[idx])
            loss = -(tr_t[idx] * torch.log(w + 1e-8)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        ranker.eval()
        with torch.no_grad():
            w = ranker(va_s)
            vl = kl(va_t, w)
        writer.add_scalar("stage2/val_kl", vl, epoch)
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in ranker.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
    if best_state is not None:
        ranker.load_state_dict(best_state)
    return ranker, {"val_kl": best, "uniform_kl": uniform_kl}


# --------------------------------------------------------------------------- #
# stage 3: big-program finetune


def _big_pairs(processed: Path) -> list[Pair]:
    return [p for p in load_pairs(build_manifest(processed), processed, T=128) if p.benchmark]


def _big_arrays(pairs: list[Pair], probes: np.ndarray, sig_stats) -> dict[str, np.ndarray]:
    cond = _normalize_cond(_cond_vector())
    mean, std = sig_stats
    return {
        "x": np.stack([model_input(p.src) for p in pairs]),
        "cond": np.stack([cond for _ in pairs]),
        "gr": np.stack([p.dst.rates[_IDX] for p in pairs]),
        "gd": np.stack([p.dst.durations for p in pairs]),
        "mask": np.stack([pair_mask(p.dst) for p in pairs]),
        "sig": np.stack([(signature(p.src) - mean) / std for p in pairs]),
        "probes": probes,
    }


def _predict(model, t: dict[str, torch.Tensor], weights, use_probes: bool, i: int):
    """One held-out sample. `weights` is already the (1, L) row for it; the
    probe bank is shared by all samples and must never be sliced by i."""
    batch = {k: v[i : i + 1] for k, v in t.items() if k in ("x", "cond", "gr", "gd", "mask")}
    batch["probes"] = t["probes"]
    with torch.no_grad():
        pr, pd = _forward(model, batch, weights, use_probes)
    return (
        torch.expm1(pr[0]).clamp_min(0).numpy(),
        torch.exp(pd[0]).numpy(),
    )


def train_stage3(
    train: list[Pair],
    val: list[Pair],
    test: list[Pair],
    probes: np.ndarray,
    writer: SummaryWriter,
    variant: Variant,
    init_model: dict | None = None,
    ranker: Ranker | None = None,
    sig_stats=None,
    epochs: int = 200,
    lr: float = 2e-4,
    lam: float = 0.1,
    entropy_coef: float = 0.0,
    seed: int = 42,
):
    torch.manual_seed(seed)
    arrays = _big_arrays(train, probes, sig_stats)
    va = _tensors(_big_arrays(val, probes, sig_stats))
    te = _tensors(_big_arrays(test, probes, sig_stats))
    tr = _tensors(arrays)
    use_probes = variant.probes != "off"
    use_ranker = variant.probes == "ranker"
    n = len(train)
    model = ProgressCNN(cond_dim=40, T=128)
    if init_model is not None:
        model.load_state_dict(init_model)
    params = list(model.parameters())
    if use_ranker:
        assert ranker is not None
        params += list(ranker.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-2)
    uniform = torch.full((n, probes.shape[0]), 1.0 / probes.shape[0])
    rng = np.random.default_rng(seed)
    best, best_state, bad = float("inf"), None, 0

    def weights(t, idx=None):
        if not use_probes:
            return None
        if use_ranker:
            s = t["sig"] if idx is None else t["sig"][idx]
            return ranker(s)
        if idx is None:
            return torch.full((t["x"].shape[0], probes.shape[0]), 1.0 / probes.shape[0])
        return uniform[idx]

    for epoch in range(epochs):
        model.train()
        if use_ranker:
            ranker.train()
        order = rng.permutation(n)
        total = 0.0
        for i in range(0, n, 8):
            idx = order[i : i + 8]
            batch = _tensors(arrays, idx)
            pw = weights(batch, None) if use_ranker else uniform[idx]
            pr, pd = _forward(model, batch, pw, use_probes)
            loss, _, _ = demo_loss(pr, pd, batch["gr"], batch["gd"], lam=lam, weight=batch["mask"])
            if use_ranker and entropy_coef:
                ent = -(pw * torch.log(pw + 1e-8)).sum(-1).mean()
                loss = loss + entropy_coef * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        if use_ranker:
            ranker.eval()
        with torch.no_grad():
            vw = weights(va)
            pr, pd = _forward(model, va, vw, use_probes)
            vl, _, _ = demo_loss(pr, pd, va["gr"], va["gd"], lam=lam, weight=va["mask"])
        vl = float(vl)
        writer.add_scalar(f"stage3-{variant.name}/val_loss", vl, epoch)
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 40:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if use_ranker:
        ranker.eval()

    # held-out metrics
    acc = []
    pw_all = weights(te) if use_probes else None
    for i, p in enumerate(test):
        pr, pd = _predict(model, te, pw_all[i : i + 1] if pw_all is not None else None, use_probes, i)
        pred = type("P", (), {"rates": pr, "durations": pd})()
        gt = _pred_from_series(p.dst)
        acc.append(metrics(pred, gt, pair_mask(p.dst)))
    agg = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}

    drops = None
    if use_ranker:
        drops = _drop_test(model, ranker, te, test, probes.shape[0])
    return agg, model, drops


def _drop_test(model, ranker, te, test: list[Pair], n_probes: int) -> dict:
    full, top, bottom = [], [], []
    with torch.no_grad():
        w_all = ranker(te["sig"])
    for i, p in enumerate(test):
        gt = _pred_from_series(p.dst)
        mask = pair_mask(p.dst)
        w = w_all[i].clone()
        variants = {"full": w}
        for name, pick in (("drop_top", int(torch.argmax(w))), ("drop_bottom", int(torch.argmin(w)))):
            wd = w.clone()
            wd[pick] = 0.0
            if wd.sum() > 0:
                wd = wd / wd.sum()
            variants[name] = wd
        scores = {}
        for name, wd in variants.items():
            batch_w = wd.unsqueeze(0)
            pr, pd = _predict(model, te, batch_w, True, i)
            pred = type("P", (), {"rates": pr, "durations": pd})()
            scores[name] = metrics(pred, gt, mask)["log1p_rmse"]
        full.append(scores["full"])
        top.append(scores["drop_top"] - scores["full"])
        bottom.append(scores["drop_bottom"] - scores["full"])
    return {
        "full_rmse": float(np.mean(full)),
        "drop_top_delta": float(np.mean(top)),
        "drop_bottom_delta": float(np.mean(bottom)),
        "drop_top_worse_frac": float(np.mean(np.array(top) > np.array(bottom))),
        "n": len(test),
    }


# --------------------------------------------------------------------------- #
# orchestration


@dataclass
class Plan6Cfg:
    model: str = "cnn-film"
    slug: str = "run"
    stamp: str | None = None
    config_file: Path | None = None
    run_root: Path = Path("experiments")
    epochs1: int = 150
    epochs2: int = 150
    epochs3: int = 200
    seed: int = 42
    npz: Path = Path("data/demo/micro_npz")
    processed: Path = Path("data/processed")
    library: Path = Path("data/demo/probe_library.json")
    pure_ablation: bool = False
    stage1_checkpoint: Path | None = None
    ranker_checkpoint: Path | None = None
    modes: tuple[str, ...] = TRAINED_VARIANTS


def run(cfg: Plan6Cfg) -> dict:
    stamp = cfg.stamp or default_stamp()
    run_id = f"{stamp}-{cfg.slug}"
    run_dir = run_path(cfg.run_root, cfg.model, cfg.slug, stamp)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    write_config_snapshot(run_dir, cfg)
    run_meta = write_run_meta(run_dir, cfg, cfg.config_file)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    library = load_library(cfg.library) if cfg.library.exists() else build_library(cfg.library)
    probes, missing = load_probe_bank(cfg.npz, library, DST_MACHINE)
    hybrid = load_pairs_corpus(cfg.npz, hybrid=True)
    if not hybrid:
        raise SystemExit("no hybrid pairs; run the hybrid adapter for both machines first")
    _check_plans(hybrid)
    pure = load_pairs_corpus(cfg.npz, hybrid=False)
    big = _big_pairs(cfg.processed)
    big_train, big_val, big_test = _split_big(big, n_test=6, n_val=3, seed=cfg.seed)
    h_train, h_val, h_test = _split(hybrid, n_test=36, n_val=24, seed=cfg.seed)
    p_train, p_val, _p_test = _split(pure, n_test=24, n_val=24, seed=cfg.seed)

    big_sig_stats = signature_stats([signature(p.src) for p in big_train])
    hybrid_sig_stats = signature_stats([signature(p.src) for p in h_train])

    # ---- stage 1
    if cfg.stage1_checkpoint is not None:
        state = torch.load(cfg.stage1_checkpoint, map_location="cpu")
        model = ProgressCNN(cond_dim=40, T=128)
        model.load_state_dict(state)
        s1 = Stage1Result(model=model, best_val=float("nan"))
    else:
        s1 = train_stage1(h_train, h_val, probes, writer, "stage1", library, epochs=cfg.epochs1, seed=cfg.seed)
        torch.save(s1.model.state_dict(), run_dir / "checkpoints" / "stage1.pt")
    h_te = _tensors(_pair_arrays(h_test, probes))
    with torch.no_grad():
        h_test_w = torch.tensor(_probe_weights(h_test, library, probes.shape[0]), dtype=torch.float32)
        pr, pd = _forward(s1.model, h_te, h_test_w, True)
    s1_metrics = {
        "hybrid_test_log1p_rmse": float(
            torch.sqrt((((pr - torch.log1p(h_te["gr"])) ** 2) * h_te["mask"]).sum() / h_te["mask"].sum())
        )
    }

    # pure-only ablation
    pure_model = None
    if cfg.pure_ablation:
        ps1 = train_stage1(p_train, p_val, probes, writer, "stage1-pure", epochs=cfg.epochs1, seed=cfg.seed)
        torch.save(ps1.model.state_dict(), run_dir / "checkpoints" / "stage1_pure.pt")
        pure_model = ps1.model

    # ---- stage 2
    if cfg.ranker_checkpoint is not None:
        ranker = Ranker(sig_dim=hybrid_sig_stats[0].shape[0], n_probes=probes.shape[0])
        ranker.load_state_dict(torch.load(cfg.ranker_checkpoint, map_location="cpu"))
        s2 = {"val_kl": float("nan"), "uniform_kl": float("nan")}
    else:
        ranker, s2 = train_stage2(h_train, h_val, library, hybrid_sig_stats, writer, cfg.epochs2, seed=cfg.seed)
        torch.save(ranker.state_dict(), run_dir / "checkpoints" / "ranker.pt")

    # ---- baselines on big test
    cond = _normalize_cond(_cond_vector())
    base_rows = {}
    for name in BASELINES:
        acc = []
        for p in big_test:
            gt = _pred_from_series(p.dst)
            pair = Pair(src=p.src, dst=p.dst, cond=cond, benchmark=p.benchmark, size=p.size)
            pred = identity(pair) if name == "identity" else fit_affine(big_train).predict(pair)
            acc.append(metrics(pred, gt, pair_mask(p.dst)))
        base_rows[name] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}

    # ---- stage 3 modes
    rows = dict(base_rows)
    drops = {}
    runs = []
    for name in cfg.modes:
        if name not in VARIANTS:
            raise ValueError(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")
        variant = VARIANTS[name]
        if not variant.trainable:
            continue  # identity/affine are computed above
        if variant.init == "none":
            init = None
        elif variant.init == "pure":
            init = (pure_model or s1.model).state_dict()
        else:
            init = s1.model.state_dict()
        use_ranker = variant.probes == "ranker"
        r = train_stage3(
            big_train, big_val, big_test, probes, writer, variant,
            init_model=init, ranker=ranker if use_ranker else None,
            sig_stats=big_sig_stats, epochs=cfg.epochs3, seed=cfg.seed,
        )
        agg, model, drop = r
        rows[variant.name] = agg
        runs.append(model)
        if drop is not None:
            drops[variant.name] = drop
        torch.save(model.state_dict(), run_dir / "checkpoints" / f"stage3_{variant.name}.pt")

    audit = None
    audit_path = Path("data/demo/probe_audit.json")
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())

    report = {
        "run_id": run_id,
        "model": cfg.model,
        "slug": cfg.slug,
        "git": run_meta["git"],
        "direction": f"{SRC_MACHINE} -> {DST_MACHINE}",
        "counts": {
            "hybrid_pairs": len(hybrid),
            "hybrid_train_val_test": [len(h_train), len(h_val), len(h_test)],
            "pure_pairs": len(pure),
            "big_pairs": len(big),
            "big_train_val_test": [len(big_train), len(big_val), len(big_test)],
            "probe_missing": missing,
        },
        "stage1": {**s1_metrics, "best_val": s1.best_val},
        "stage2": s2,
        "stage3": rows,
        "drop": drops,
        "audit": audit,
        "big_test_benchmarks": sorted({p.benchmark for p in big_test}),
        "big_val_benchmarks": sorted({p.benchmark for p in big_val}),
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    (run_dir / "report.md").write_text(_markdown(report))
    writer.close()
    return report


def _markdown(r: dict) -> str:
    cols = ["log1p_rmse", "total_count_logratio", "duration_log_rmse", "runtime_logratio", "shape_kl"]
    lines = [
        "# Plan 6 report: hybrid pretrain + ranker + big finetune",
        "",
        f"run_id: {r['run_id']}",
        f"model: {r.get('model')}/{r.get('slug')}"
        + (f" (code {r['git']['short']}{' dirty' if r['git']['dirty'] else ''})" if r.get("git") else ""),
        f"direction: {r['direction']}",
        f"hybrid pairs {r['counts']['hybrid_pairs']} "
        f"(train/val/test {r['counts']['hybrid_train_val_test']}); "
        f"big pairs {r['counts']['big_pairs']} "
        f"(train/val/test {r['counts']['big_train_val_test']})",
        f"held-out benchmarks: {r['big_test_benchmarks']}",
        "",
        "## Stage 1 (hybrid translator)",
        f"hybrid held-out log1p_rmse: {r['stage1']['hybrid_test_log1p_rmse']:.4f}; "
        f"best val loss: {r['stage1']['best_val']:.4f}",
        "",
        "## Stage 2 (ranker on composition labels)",
        f"val KL: {r['stage2']['val_kl']:.4f}; uniform KL: {r['stage2']['uniform_kl']:.4f}",
        "",
        "## Stage 3 (held-out big programs)",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, m in r["stage3"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.4f}" for c in cols) + " |")
    if r["drop"]:
        lines += ["", "## Counterfactual probe drop", "| mode | full rmse | drop top-1 | drop bottom-1 | top worse frac |", "|---|---|---|---|---|"]
        for mode, d in r["drop"].items():
            lines.append(
                f"| {mode} | {d['full_rmse']:.4f} | {d['drop_top_delta']:+.4f} | "
                f"{d['drop_bottom_delta']:+.4f} | {d['drop_top_worse_frac']:.2f} |"
            )
    if r.get("audit"):
        a = r["audit"]
        lines += [
            "", "## Probe audit",
            f"available {a['available']}/{a['probes']}; missing {a['missing']}",
            f"redundant pairs: {a['redundant_pairs']}",
            f"coverage ratio mean/p90: {a['coverage_ratio_mean']:.3f}/{a['coverage_ratio_p90']:.3f}",
            f"machine gap min/mean: {a['machine_gap_min']:.3f}/{a['machine_gap_mean']:.3f}",
        ]
    lines += [
        "",
        "## Limitations",
        "- One machine pair only; static conditioning is a fixed shift, not program information.",
        "- Composition shares are a prior for ranker utility, not measured usefulness.",
        "- Hybrid pairs share segment plan; per-segment iteration counts still follow wall-time slicing.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None, help="TOML run config, e.g. configs/cnn-film/plan6d.toml")
    ap.add_argument("--model", type=str, default=None, help="override the model directory name")
    ap.add_argument("--slug", type=str, default=None, help="override the run slug")
    ap.add_argument("--stamp", type=str, default=None, help="UTC run stamp; defaults to now")
    ap.add_argument("--run-root", type=Path, default=None)
    ap.add_argument("--epochs1", type=int, default=None)
    ap.add_argument("--epochs2", type=int, default=None)
    ap.add_argument("--epochs3", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--npz", type=Path, default=None)
    ap.add_argument("--processed", type=Path, default=None)
    ap.add_argument("--library", type=Path, default=None)
    ap.add_argument("--pure-ablation", action="store_true")
    ap.add_argument("--stage1-checkpoint", type=Path, default=None)
    ap.add_argument("--ranker-checkpoint", type=Path, default=None)
    ap.add_argument("--modes", type=str, default=None)
    args = ap.parse_args()

    if args.config is not None:
        meta, params = load_run_config(args.config)
        cfg = build_cfg(Plan6Cfg, params)
        cfg.model, cfg.slug = str(meta["model"]), str(meta["slug"])
        cfg.config_file = args.config
    else:
        cfg = Plan6Cfg()
    for name in ("model", "slug", "stamp", "run_root", "epochs1", "epochs2", "epochs3", "seed", "npz", "processed", "library"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.pure_ablation:
        cfg.pure_ablation = True
    if args.stage1_checkpoint is not None:
        cfg.stage1_checkpoint = args.stage1_checkpoint
    if args.ranker_checkpoint is not None:
        cfg.ranker_checkpoint = args.ranker_checkpoint
    if args.modes is not None:
        cfg.modes = tuple(args.modes.split(","))

    report = run(cfg)
    print(json.dumps({k: report[k] for k in ("run_id", "model", "stage1", "stage2", "stage3", "drop")}, indent=2))


if __name__ == "__main__":
    main()
