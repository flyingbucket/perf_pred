"""Audit SPEC target sparsity and compare ranker-proj checkpoints in physical units."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from perf_pred.config import RunCfg, build_cfg, load_experiment
from perf_pred.evaluation.metrics import rate_errors
from perf_pred.models.resnet_spec import RESNET_SPEC
from perf_pred.training.checkpoints import restore
from perf_pred.training.datasets import PairDataset, loader
from perf_pred.training.pipelines.cross_machine import _select
from perf_pred.training.run import load_run_data

HISTORICAL_RATE_EPS = 1e-6
CONFIG = Path("configs/resnet-film")
BASE = CONFIG / "cross_machine_spec_invocations_proj_cosine.toml"
SMALL = CONFIG / "spec_small_six.toml"
SCALED = CONFIG / "spec_scaled_twelve.toml"
RUNS = Path("experiments/resnet-film")
HISTORICAL = RUNS / "20261218T061708Z-resnet-proj-cosine-spec-invocations-12ch"


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stages(config):
    data = load_run_data(config.data, config.pairing, target_probe_library=True)
    splits = {
        name: _select(data.pairs, getattr(config.pipeline, name + "_pairs"), name)
        for name in ("train", "val", "test")
    }
    assert [len(group) for group in splits.values()] == [496, 76, 76]
    return data, splits


def truth_table(args):
    config = load_experiment(BASE)
    _, splits = stages(config)
    rows = []
    for split, pairs in splits.items():
        targets = np.stack([pair.dst_rate for pair in pairs])
        assert np.isfinite(targets).all() and (targets >= 0).all()
        for name, group in zip(
            config.data.channels, targets.transpose(1, 0, 2), strict=True
        ):
            y = group.astype("d")
            n = y.shape[-1]
            mean = y.mean(-1)
            active = y[mean > 0]
            density = (y > 0).mean(-1)
            k = int(np.ceil(n * 0.01))
            peak_share = np.sort(active, axis=-1)[:, -k:].sum(-1) / active.sum(-1)
            rows.append(
                {
                    "split": split,
                    "channel": name,
                    "pairs": len(y),
                    "silent": int((mean == 0).sum()),
                    "zero_bin_fraction": (y == 0).mean(),
                    "positive_below_eps": ((y > 0) & (y <= HISTORICAL_RATE_EPS)).mean(),
                    "majority_zero_curves": int((density < 0.5).sum()),
                    "mean_rate_median": np.median(mean),
                    "top_one_pct_mass_median": np.median(peak_share),
                    "eps_uniform_weight_median": np.median(
                        HISTORICAL_RATE_EPS / (HISTORICAL_RATE_EPS + mean)
                    ),
                    "eps_dominant_curves": int((mean < HISTORICAL_RATE_EPS).sum()),
                }
            )
    save(args.out / "target_audit.csv", rows)


def pair_key(p):
    return (
        p.bench_name,
        p.src_machine,
        p.dst_machine,
        p.src_freq_float,
        p.dst_freq_float,
        p.src_phase,
        p.dst_phase,
    )


def audit_gradient(logged, target, names):
    z = logged.detach().requires_grad_()
    err, kl = rate_errors(z, target)
    losses = {
        "bin_huber": F.huber_loss(z, target.log1p(), reduction="none").mean(-1),
        "total_huber": F.huber_loss(err, torch.zeros_like(err), reduction="none"),
        "weighted_kl": 0.1 * kl,
    }
    rows = []
    for term, loss in losses.items():
        (grad,) = torch.autograd.grad(loss.sum(), z, retain_graph=True)
        for j, name in enumerate(names):
            rows.append(
                {
                    "channel": name,
                    "term": term,
                    "loss_sum": loss[:, j].sum().item(),
                    "abs_output_gradient": grad[:, j].abs().sum().item(),
                    "all_strict_negative": int((z[:, j].amax(-1) < 0).sum()),
                    "samples": len(z),
                }
            )
    return rows


def predictions(config, data, pairs, checkpoint):
    channels = config.data.channels
    settings = config.params["model_variants"]["ranker-proj"]
    cfg = build_cfg(RunCfg, settings.params)
    variant = RESNET_SPEC.variants[settings.mode]
    model = RESNET_SPEC.build(cfg, variant, len(channels))
    aux = RESNET_SPEC.build_aux(cfg, variant, 0, len(channels), channel_names=channels)
    restore(checkpoint, model, aux)
    model.eval()
    aux.eval()
    ds = PairDataset(
        pairs,
        data.machines,
        channels,
        config.data.bins["probe"],
        target_probe_library=True,
    )
    with torch.no_grad():
        return torch.cat(
            [
                RESNET_SPEC.forward(model, aux, batch, variant.probes)[0]
                for batch in loader(ds, 16)
            ]
        )


def compare(args):
    baseline = load_experiment(BASE)
    _, reference = stages(baseline)
    small = set(load_experiment(SMALL).data.channels)
    results, gradient_rows = [], []
    for arm, path, run in [
        ("baseline", BASE, HISTORICAL),
        ("six", SMALL, RUNS / (args.stamp + "-spec-small-six")),
        ("scaled", SCALED, RUNS / (args.stamp + "-spec-scaled-twelve")),
    ]:
        config = load_experiment(path)
        data, splits = stages(config)
        names = config.data.channels
        indices = [baseline.data.channels.index(c) for c in names]
        scale = torch.tensor(
            [config.data.channel_scales.get(c, 1) for c in names], dtype=torch.float64
        )[:, None]
        for split, pairs in splits.items():
            expected = {pair_key(p): p for p in reference[split]}
            assert set(map(pair_key, pairs)) == set(expected) and len(expected) == len(
                pairs
            )
            target = torch.from_numpy(
                np.stack([expected[pair_key(p)].dst_rate[indices] for p in pairs])
            ).double()
            for field in ("src_rate", "dst_rate"):
                original = np.stack(
                    [getattr(expected[pair_key(p)], field)[indices] for p in pairs]
                )
                transformed = np.stack([getattr(p, field) for p in pairs])
                np.testing.assert_allclose(
                    transformed / scale.numpy(), original, rtol=2e-6
                )
            if split == "train" and arm != "baseline":
                continue
            logged = predictions(
                config, data, pairs, run / "checkpoints/cross_machine_ranker-proj.pt"
            )
            if split == "train":
                gradient_rows = audit_gradient(logged, target.float(), names)
                continue
            pred = logged.double().clamp_min(0).expm1() / scale
            assert torch.isfinite(pred).all()
            mean, target_mean = pred.mean(-1), target.mean(-1)
            _, kl = rate_errors(pred.log1p(), target)

            def distribution(x):
                mass = x.sum(-1, keepdim=True)
                return torch.where(mass > 0, x / mass.clamp_min(1e-300), 1 / x.size(-1))

            w1 = (
                (distribution(pred) - distribution(target))
                .cumsum(-1)[..., :-1]
                .abs()
                .mean(-1)
            )
            for j, c in enumerate(names):
                active = target_mean[:, j] > 0
                truth, guess = target[:, j], pred[:, j]
                ratio = mean[active, j] / target_mean[active, j]
                num = (guess - truth).square().mean(-1).sqrt().sum()
                den = truth.square().mean(-1).sqrt().sum()
                results.append(
                    {
                        "arm": arm,
                        "split": split,
                        "channel": c,
                        "group": "small" if c in small else "large",
                        "active": int(active.sum()),
                        "false_zero": int((ratio == 0).sum()),
                        "below_one_pct": int((ratio < 0.01).sum()),
                        "median_mass_ratio": float(ratio.median()),
                        "macro_nrmse": float(num / den),
                        "amplitude_wape": float(
                            (mean[:, j] - target_mean[:, j]).abs().sum()
                            / target_mean[:, j].sum()
                        ),
                        "shape_kl": float(kl[:, j].mean()),
                        "w1_uniform_fallback": float(w1[active, j].mean()),
                    }
                )
    save(args.out / "channel_comparison.csv", results)
    save(args.out / "baseline_train_gradients.csv", gradient_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["truth", "compare"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--stamp")
    args = parser.parse_args()
    torch.set_num_threads(1)
    (truth_table if args.action == "truth" else compare)(args)
