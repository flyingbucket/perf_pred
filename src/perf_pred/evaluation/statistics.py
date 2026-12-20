"""Paired benchmark-level inference for the pooled macro NRMSE."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from perf_pred.evaluation.layout import log_files
from perf_pred.evaluation.summary import _write_csv

PAIR = (
    "benchmark",
    "src_machine",
    "dst_machine",
    "src_freq",
    "dst_freq",
    "src_phase",
    "dst_phase",
    "fold",
)
GROUP = ("pipeline", "split", "arm", "mode")
FIELDS = (
    "pipeline",
    "split",
    "arm",
    "model",
    "baseline",
    "candidate_run",
    "reference_run",
    "status",
    "model_only_pairs",
    "baseline_only_pairs",
    "nonfinite_pairs",
    "pairs",
    "benchmarks",
    "model_macro_nrmse",
    "baseline_macro_nrmse",
    "delta",
    "ci_low",
    "ci_high",
    "p",
    "p_holm",
    "permutations",
    "permutation_method",
    "bootstrap_valid",
    "draws",
    "seed",
)
BENCH_FIELDS = (
    "pipeline",
    "split",
    "arm",
    "model",
    "baseline",
    "candidate_run",
    "reference_run",
    "benchmark",
    "pairs",
    "delta",
)


class MissingPairKey(ValueError):
    """A legacy metric table cannot identify paired samples."""


def read_scores(run: Path):
    groups = defaultdict(dict)
    for path in log_files(run, "metrics"):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["metric"] != "macro_nrmse" or not row.get("channel"):
                    continue
                group = groups[tuple(row[k] for k in GROUP)]
                if any(row.get(k) in (None, "") for k in PAIR):
                    raise MissingPairKey(
                        f"{path}: paired inference needs complete phase-labelled sample keys"
                    )
                pair = tuple(row[k] for k in PAIR)
                channels = group.setdefault(pair, {})
                if row["channel"] in channels:
                    raise ValueError(
                        f"{path}: duplicate macro_nrmse for {pair} / {row['channel']}"
                    )
                channels[row["channel"]] = (
                    float(row["numerator"]),
                    float(row["denominator"]),
                )
    return groups


def _macro(num, den):
    """Pool within each channel, then average channels with positive references."""
    valid = den > 0
    return np.divide(num, den, where=valid, out=np.zeros_like(num)).sum(
        axis=-1
    ) / valid.sum(axis=-1)


def _inference(a, b, den, draws, seed):
    # Rows are benchmark sums. Swapping both models across an entire benchmark
    # preserves the common target denominator of each channel in the full sample.
    total = den.sum(axis=0)
    active = total > 0
    a, b, den, total = (x[..., active] for x in (a, b, den, total))
    score_a, score_b = _macro(a.sum(0), total), _macro(b.sum(0), total)
    rng = np.random.default_rng(seed)
    n = len(a)
    contribution = ((a - b) / total).mean(axis=1)
    observed = abs(contribution.sum())
    exact = n <= 16
    trials = (1 << n) if exact else draws
    extreme = 0
    boot = []
    # Bound intermediate allocations for larger benchmark suites.
    batch = max(1, min(512, 100_000 // n))
    for start in range(0, trials, batch):
        count = min(batch, trials - start)
        if exact:
            bits = (np.arange(start, start + count)[:, None] >> np.arange(n)) & 1
        else:
            bits = rng.integers(0, 2, size=(count, n))
        permuted = np.abs((2 * bits - 1) @ contribution)
        extreme += np.count_nonzero(
            (permuted >= observed) | np.isclose(permuted, observed, rtol=1e-12, atol=0)
        )
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=count)
        references = weights @ den
        # Keep the original set of estimable channels for the interval.
        ok = (references > 0).all(axis=1)
        boot.extend(_macro(weights[ok] @ (a - b), references[ok]))
    low, high = np.quantile(boot, (0.025, 0.975)) if boot else ("", "")
    return {
        "model_macro_nrmse": score_a,
        "baseline_macro_nrmse": score_b,
        "delta": score_a - score_b,
        "ci_low": low,
        "ci_high": high,
        "p": extreme / trials if exact else (1 + extreme) / (1 + trials),
        "permutation_method": "exact" if exact else "monte_carlo",
        "permutations": trials,
        "bootstrap_valid": len(boot),
    }


def _compare(model, base, info, draws, seed):
    row = dict(
        info,
        status="ok",
        model_only_pairs=len(model.keys() - base.keys()),
        baseline_only_pairs=len(base.keys() - model.keys()),
        draws=draws,
        seed=seed,
    )
    if row["model_only_pairs"] or row["baseline_only_pairs"]:
        return dict(row, status="different pair coverage"), []
    channels = sorted(next(iter(model.values())))
    clusters = {}
    dropped = 0
    for key in sorted(model):
        if model[key].keys() != base[key].keys() or set(channels) != model[key].keys():
            return dict(row, status="different channel coverage"), []
        a, da = np.array([model[key][ch] for ch in channels]).T
        b, db = np.array([base[key][ch] for ch in channels]).T
        if not np.array_equal(da, db, equal_nan=True):
            return dict(row, status="different target references"), []
        if not np.isfinite([a, b, da]).all():
            dropped += 1
            continue
        if key[0] not in clusters:
            clusters[key[0]] = [np.zeros((3, len(channels))), 0]
        cluster = clusters[key[0]]
        cluster[0] += [a, b, da]
        cluster[1] += 1
    row.update(
        nonfinite_pairs=dropped, pairs=len(model) - dropped, benchmarks=len(clusters)
    )
    points = []
    for bench, ((a, b, d), count) in clusters.items():
        if d.any():
            points.append(
                dict(info, benchmark=bench, pairs=count, delta=_macro(a - b, d))
            )
    if not points:
        return dict(row, status="no positive target references"), points
    a, b, d = np.stack([v[0] for v in clusters.values()], axis=1)
    if len(clusters) < 2:
        return dict(
            row,
            status="one benchmark",
            model_macro_nrmse=_macro(a[0], d[0]),
            baseline_macro_nrmse=_macro(b[0], d[0]),
            delta=points[0]["delta"],
        ), points
    return dict(row, **_inference(a, b, d, draws, seed)), points


def _holm(rows):
    valid = sorted((r for r in rows if "p" in r), key=lambda r: r["p"])
    previous = 0.0
    for i, row in enumerate(valid):
        previous = min(1.0, max(previous, (len(valid) - i) * row["p"]))
        row["p_holm"] = previous


@dataclass
class Comparison:
    tests: list
    benchmarks: list

    def write(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for name, fields, rows in (
            ("comparisons", FIELDS, self.tests),
            ("benchmark_deltas", BENCH_FIELDS, self.benchmarks),
        ):
            _write_csv(
                directory / f"{name}.csv",
                [fields, *([r.get(k, "") for k in fields] for r in rows)],
            )


def compare(
    groups,
    *,
    reference=None,
    model=None,
    baselines=None,
    draws=10000,
    seed=42,
):
    """Compare only matching pipeline/split/arm groups, pooling out-of-fold pairs."""
    if draws < 1:
        raise ValueError("draws must be positive")
    external = reference is not None
    default_report = baselines is None and not external
    if baselines is None:
        baselines = ("identity", "affine")
    reference = groups if reference is None else reference
    rows, points = [], []
    for (pipeline, split, arm, mode), data in sorted(groups.items()):
        if (model is not None and mode != model) or (
            model is None and mode in baselines
        ):
            continue
        references = baselines
        if default_report:
            variant, suffix, criterion = mode.partition("@")
            if variant != "scratch":
                references = (*baselines, f"scratch{suffix}{criterion}")
        for name in references:
            base = reference.get((pipeline, split, arm, name))
            if (
                base is None
                and pipeline == "mixed_pretrain"
                and name in ("identity", "affine")
            ):
                base = reference.get((pipeline, split, "", name))
            info = {
                "pipeline": pipeline,
                "split": split,
                "arm": arm,
                "model": mode,
                "baseline": name,
            }
            if base is None:
                rows.append(dict(info, status="missing reference group"))
                continue
            row, bench = _compare(data, base, info, draws, seed)
            rows.append(row)
            points.extend(bench)
    if external and not rows:
        raise ValueError("no matching candidate groups")
    _holm(rows)
    return Comparison(rows, points)
