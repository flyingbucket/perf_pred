"""single_loop: hybrid then big every epoch, early stop, optional ranker aux loss.

cnn-film strategy.  The ranker and translator share one optimizer and one
translation loss.  Every epoch runs one full hybrid pass, then one full big
pass.  Hybrid pairs carry a composition target, so probe weights get a small
cross-entropy auxiliary term that anneals to zero; after that the ranker is
trained only by the translation loss.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


import numpy as np
import polars as pl
import torch

from tqdm import tqdm

from perf_pred.data.channels import CHANNELS
from perf_pred.data.corpus import DST_MACHINE, SRC_MACHINE
from perf_pred.data.dataset import pair_mask
from perf_pred.data.progress import to_progress
from perf_pred.data.schemas import Pair
from perf_pred.models.baselines import fit_affine, identity
from perf_pred.models.registry import _mode_metrics as _spec_mode_metrics
from perf_pred.training.datasets import (
    PairDataset,
    condition_vector,
    full_batch,
    loader,
)
from perf_pred.training.losses import demo_loss
from perf_pred.training.metrics import _pred_from_series, metrics
from perf_pred.training.run_config import PipelineResult, RunCfg


# --------------------------------------------------------------------------- #
# data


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


def _splits(cfg: RunCfg, data: dict) -> dict:
    hybrid, big = data["hybrid"], data["big"]
    n_test = min(36, max(1, len(hybrid) // 5))
    n_val = min(24, max(1, len(hybrid) // 5))
    h_train, h_val, h_test = _split(hybrid, n_test, n_val, cfg.seed)
    n_bench = len({p.benchmark for p in big})
    n_b_test = min(6, max(1, n_bench // 3))
    n_b_val = min(3, max(1, n_bench // 3))
    b_train, b_val, b_test = _split_big(big, n_b_test, n_b_val, cfg.seed)
    for label, part in (
        ("hybrid", (h_train, h_val, h_test)),
        ("big", (b_train, b_val, b_test)),
    ):
        if any(not x for x in part):
            raise SystemExit(
                f"{label} split is empty (train/val/test = {[len(x) for x in part]}); "
                "need at least three disjoint benchmarks"
            )
    return {
        **data,
        "h_train": h_train,
        "h_val": h_val,
        "h_test": h_test,
        "b_train": b_train,
        "b_val": b_val,
        "b_test": b_test,
    }


# --------------------------------------------------------------------------- #
# tensors and modes


def _loss(spec, model, aux, batch, mode, cfg: RunCfg, lam_aux: float = 0.0):
    (pr, pd), signal = spec.forward(model, aux, batch, mode)
    loss, _, _ = demo_loss(
        pr, pd, batch["gr"], batch["gd"], lam=cfg.lam, weight=batch["mask"]
    )
    aux_loss = spec.aux_loss(aux, batch, signal, mode)
    if lam_aux > 0 and aux_loss is not None:
        loss = loss + lam_aux * aux_loss
    return loss


def _train_mode(ctx, variant, split: dict) -> dict:
    cfg = ctx.cfg
    spec = ctx.spec
    writer = ctx.writer
    torch.manual_seed(cfg.seed)
    probes = torch.as_tensor(split["probes"], dtype=torch.float32)
    n_probes = probes.shape[0]
    cond = condition_vector()
    library = split["library"]

    model = spec.build(cfg, variant)
    aux = spec.build_aux(cfg, variant, n_probes)
    params = spec.all_parameters(model, aux)
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    h_tr = PairDataset(split["h_train"], cond, probes=probes, library=library)
    h_va_b = full_batch(PairDataset(split["h_val"], cond, probes=probes))
    b_tr = PairDataset(split["b_train"], cond, probes=probes)
    b_va_b = full_batch(PairDataset(split["b_val"], cond, probes=probes))
    print(
        f"[{variant.name}] start {len(h_tr)} hybrid / {len(b_tr)} big"
        f" | epochs {cfg.epochs} batch {cfg.batch_size}",
        flush=True,
    )

    best, best_epoch, bad = float("inf"), 0, 0
    best_state = None
    history = []
    for epoch in range(cfg.epochs):
        t_epoch = time.perf_counter()
        lam_aux = (
            cfg.aux_coef * max(0.0, 1.0 - epoch / max(1, cfg.aux_epochs))
            if aux is not None
            else 0.0
        )
        model.train()
        if aux is not None:
            aux.train()
        hsum, hsteps = 0.0, 0
        hbar = tqdm(
            loader(h_tr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch),
            desc=f"{variant.name} e{epoch:03d} hybrid",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for batch in hbar:
            loss = _loss(spec, model, aux, batch, variant.probes, cfg, lam_aux)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            hsum += float(loss.detach()) * batch["x"].shape[0]
            hsteps += 1
            hbar.set_postfix(loss=f"{float(loss.detach()):.4f}")
        bsum, bsteps = 0.0, 0
        bbar = tqdm(
            loader(b_tr, cfg.batch_size, shuffle=True, seed=cfg.seed + epoch),
            desc=f"{variant.name} e{epoch:03d} big",
            leave=False,
            disable=None,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        for batch in bbar:
            loss = _loss(spec, model, aux, batch, variant.probes, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            bsum += float(loss.detach()) * batch["x"].shape[0]
            bsteps += 1
            bbar.set_postfix(loss=f"{float(loss.detach()):.4f}")

        model.eval()
        if aux is not None:
            aux.eval()
        with torch.no_grad():
            hv = float(_loss(spec, model, aux, h_va_b, variant.probes, cfg))
            bv = float(_loss(spec, model, aux, b_va_b, variant.probes, cfg))
        writer.add_scalar(
            f"{variant.name}/hybrid_train", hsum / max(1, len(h_tr)), epoch
        )
        writer.add_scalar(f"{variant.name}/big_train", bsum / max(1, len(b_tr)), epoch)
        writer.add_scalar(f"{variant.name}/hybrid_val", hv, epoch)
        writer.add_scalar(f"{variant.name}/big_val", bv, epoch)
        writer.add_scalar(f"{variant.name}/aux", lam_aux, epoch)
        history.append(
            {
                "epoch": epoch,
                "hybrid_train": hsum / max(1, len(h_tr)),
                "big_train": bsum / max(1, len(b_tr)),
                "hybrid_val": hv,
                "big_val": bv,
                "aux": lam_aux,
                "hybrid_steps": hsteps,
                "big_steps": bsteps,
            }
        )
        if bv < best - 1e-6:
            best, best_epoch, bad = bv, epoch, 0
            best_state = {
                "model": {k: v.clone() for k, v in model.state_dict().items()},
                "aux": (
                    {k: v.clone() for k, v in aux.state_dict().items()}
                    if aux is not None
                    else None
                ),
            }
        else:
            bad += 1
        elapsed = time.perf_counter() - t_epoch
        print(
            f"[{variant.name}] e{epoch:03d}/{cfg.epochs}"
            f" | h_tr {hsum / max(1, len(h_tr)):.4f}"
            f" h_val {hv:.4f}"
            f" | b_tr {bsum / max(1, len(b_tr)):.4f}"
            f" b_val {bv:.4f}"
            f" | aux {lam_aux:.4f}"
            f" | best e{best_epoch:03d} | {elapsed:.1f}s",
            flush=True,
        )
        if bad >= cfg.patience:
            print(
                f"[{variant.name}] early stop e{epoch:03d}"
                f" | best e{best_epoch:03d} big_val={best:.4f}",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state["model"])
        if aux is not None:
            aux.load_state_dict(best_state["aux"])
    model.eval()
    if aux is not None:
        aux.eval()
    print(
        f"[{variant.name}] done: {len(history)} epochs"
        f" | best e{best_epoch:03d} big_val={best:.4f}",
        flush=True,
    )
    return {
        "model": model,
        "aux": aux,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "history": history,
    }


# --------------------------------------------------------------------------- #
# evaluation


def _mode_metrics(spec, model, aux, mode, full, pairs) -> dict:
    return _spec_mode_metrics(spec, model, aux, mode, full, pairs)


def _drop_test(spec, model, aux, full, pairs, mode) -> dict:
    return spec.drop_test(model, aux, full, pairs, mode)


def _weight_report(spec, model, aux, full, pairs, library, mode) -> dict:
    return spec.weight_report(model, aux, full, pairs, library, mode)


def _noise_floor(cfg: RunCfg) -> dict | None:
    acc = []
    for bench in cfg.noise_benchmarks:
        base = cfg.raw_desktop / bench / "ref"
        if not base.exists():
            continue

        def single_runs(rep: str, base: Path = base) -> list[Path]:
            return [
                d
                for d in sorted(base.glob(f"*_{rep}"))
                if "rate_single" in d.name and (d / "stat.csv").exists()
            ]

        if not single_runs("r01") or not single_runs("r02"):
            continue
        dfs = {}
        for rep in ("r01", "r02"):
            dfs[rep] = pl.concat(
                [pl.read_csv(d / "stat.csv") for d in single_runs(rep)]
            )
        a = to_progress(dfs["r01"], CHANNELS, cfg.bins["ref"])
        b = to_progress(dfs["r02"], CHANNELS, cfg.bins["ref"])
        acc.append(metrics(_pred_from_series(a), _pred_from_series(b), pair_mask(b)))
    if not acc:
        return None
    return {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}


# --------------------------------------------------------------------------- #
# orchestration


def run(ctx) -> PipelineResult:
    cfg = ctx.cfg
    spec = ctx.spec
    data = ctx.data
    run_dir = ctx.run_dir
    run_meta = ctx.run_meta
    modes = cfg.modes or spec.trained_variants
    run_id = run_dir.name

    split = _splits(cfg, data)
    cond = condition_vector()
    probes = split["probes"]

    # baselines
    rows, train, drops = {}, {}, {}
    affine = fit_affine(split["b_train"]) if "affine" in spec.baselines else None
    for name in spec.baselines:
        acc = []
        for p in split["b_test"]:
            pair = Pair(
                src=p.src, dst=p.dst, cond=cond, benchmark=p.benchmark, size=p.size
            )
            if name == "identity":
                pred = identity(pair)
            else:
                pred = affine.predict(pair)
            acc.append(metrics(pred, _pred_from_series(p.dst), pair_mask(p.dst)))
        rows[name] = {k: float(np.mean([m[k] for m in acc])) for k in acc[0]}

    h_test = full_batch(
        PairDataset(split["h_test"], cond, probes=probes, library=split["library"])
    )
    b_test = full_batch(PairDataset(split["b_test"], cond, probes=probes))
    hybrid_test = {}

    for mode_index, name in enumerate(modes, start=1):
        if name not in spec.variants:
            raise ValueError(
                f"unknown variant {name!r}; choose from {sorted(spec.variants)}"
            )
        variant = spec.variants[name]
        if not variant.trainable:
            continue
        print(f"=== mode {name} ({mode_index}/{len(modes)}) ===", flush=True)
        out = _train_mode(ctx, variant, split)
        model, aux = out["model"], out["aux"]
        rows[name] = _mode_metrics(
            spec, model, aux, variant.probes, b_test, split["b_test"]
        )
        hybrid_test[name] = _mode_metrics(
            spec, model, aux, variant.probes, h_test, split["h_test"]
        )
        train[name] = out
        if aux is not None:
            drops[name] = _drop_test(
                spec, model, aux, b_test, split["b_test"], variant.probes
            )
        torch.save(
            spec.checkpoint(model, aux),
            run_dir / "checkpoints" / f"end2end_{name}.pt",
        )
        if aux is not None:
            wrep = _weight_report(
                spec,
                model,
                aux,
                b_test,
                split["b_test"],
                split["library"],
                variant.probes,
            )
            (run_dir / "checkpoints" / "probe_weights.json").write_text(
                json.dumps(wrep, indent=2)
            )

    noise = _noise_floor(cfg)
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
            "hybrid": len(split["hybrid"]),
            "big": len(split["big"]),
            "split": {
                "hybrid": [
                    len(split["h_train"]),
                    len(split["h_val"]),
                    len(split["h_test"]),
                ],
                "big": [
                    len(split["b_train"]),
                    len(split["b_val"]),
                    len(split["b_test"]),
                ],
            },
            "probe_missing": split.get("probe_missing", []),
        },
        "train": {
            name: {
                "epochs_run": t["epochs_run"],
                "best_epoch": t["best_epoch"],
                "history": t["history"],
            }
            for name, t in train.items()
        },
        "heldout": rows,
        "hybrid_test": hybrid_test,
        "drop": drops,
        "weights": _weight_report(
            spec,
            train["ranker"]["model"],
            train["ranker"]["aux"],
            b_test,
            split["b_test"],
            split["library"],
            "ranker",
        )
        if "ranker" in train
        else None,
        "noise_floor": noise,
        "audit": audit,
        "big_test_benchmarks": sorted({p.benchmark for p in split["b_test"]}),
        "big_val_benchmarks": sorted({p.benchmark for p in split["b_val"]}),
    }
    return PipelineResult(
        report=report,
        markdown=markdown(report),
        history={k: v["history"] for k, v in train.items()},
        metrics=rows,
    )


def markdown(r: dict) -> str:
    cols = [
        "log1p_rmse",
        "total_count_logratio",
        "duration_log_rmse",
        "runtime_logratio",
        "shape_kl",
    ]
    lines = [
        "# End-to-end ranker + FiLM-CNN report",
        "",
        f"run_id: {r['run_id']}",
        f"model: {r['model']}/{r['slug']}"
        + (
            f" (code {r['git']['short']}{' dirty' if r['git']['dirty'] else ''})"
            if r.get("git")
            else ""
        ),
        f"direction: {r['direction']}",
        (
            f"hybrid {r['counts']['hybrid']} (train/val/test {r['counts']['split']['hybrid']}); "
            f"big {r['counts']['big']} (train/val/test {r['counts']['split']['big']})"
        ),
        f"held-out benchmarks: {r['big_test_benchmarks']}",
        "",
        "## Training",
        "| mode | epochs | best epoch |",
        "|---|---|---|",
    ]
    for name, t in r["train"].items():
        lines.append(f"| {name} | {t['epochs_run']} | {t['best_epoch']} |")
    lines += [
        "",
        "## Big held-out",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for name, m in r["heldout"].items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.4f}" for c in cols) + " |")
    lines += ["", "## Hybrid held-out (log1p_rmse)"]
    for name, m in r["hybrid_test"].items():
        lines.append(f"- {name}: {m['log1p_rmse']:.4f}")
    if r["drop"]:
        lines += [
            "",
            "## Counterfactual probe drop",
            "| mode | full rmse | drop top-1 | drop bottom-1 | top worse frac |",
            "|---|---|---|---|---|",
        ]
        for mode, d in r["drop"].items():
            lines.append(
                f"| {mode} | {d['full_rmse']:.4f} | {d['drop_top_delta']:+.4f} | "
                f"{d['drop_bottom_delta']:+.4f} | {d['drop_top_worse_frac']:.2f} |"
            )
    if r.get("weights"):
        w = r["weights"]
        lines += [
            "",
            "## Ranker weights",
            (
                f"entropy mean/min: {w['entropy_mean']:.3f}/{w['entropy_min']:.3f} "
                f"(uniform = {np.log(w['n_probes']):.3f})"
            ),
            f"top-1 counts: {w['top1_counts']}",
        ]
    if r.get("noise_floor"):
        lines += [
            "",
            (
                f"noise floor log1p_rmse: {r['noise_floor']['log1p_rmse']:.4f} "
                "(aggregated progress; bin-level variation is averaged out)"
            ),
        ]
    lines += [
        "",
        "## Limitations",
        "- One machine pair only; static conditioning is a fixed shift, not program information.",
        "- Composition shares are a prior, not a measured probe utility.",
        "- Big held-out has few pairs; read per-benchmark deltas, not only means.",
    ]
    return "\n".join(lines) + "\n"
