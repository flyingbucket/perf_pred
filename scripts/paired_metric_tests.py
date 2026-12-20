"""Benchmark-paired tests of the overall metric estimates in a ranking slide."""

import csv
import math
from collections import defaultdict

import numpy as np

from perf_pred.evaluation import METRICS
from perf_pred.evaluation.layout import log_files
from perf_pred.evaluation.statistics import PAIR, _holm


def read_terms(run, modes):
    terms = defaultdict(lambda: defaultdict(dict))
    for path in log_files(run, "metrics"):
        with path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                mode, metric = r["mode"], r["metric"]
                if (
                    mode not in modes
                    or metric not in METRICS
                    or (r["pipeline"], r["split"], r["arm"])
                    != ("cross_machine", "test", "")
                ):
                    continue
                key = tuple(r[k] for k in PAIR)
                cells = terms[mode, metric][key]
                channel = r["channel"]
                if "" in key or channel in cells:
                    raise ValueError(
                        f"Missing or duplicate pair key for {mode}/{metric}: {key}"
                    )
                cells[channel] = (
                    (float(r["numerator"]), float(r["denominator"]))
                    if channel
                    else (float(r["value"]), 1.0)
                )
    return terms


def pooled(totals):
    num, den = totals[..., 0], totals[..., 1]
    valid = den > 0
    ratios = np.divide(num, den, where=valid, out=np.zeros_like(num))
    count = valid.sum(axis=-1)
    return np.divide(
        ratios.sum(axis=-1), count, where=count > 0, out=np.full(count.shape, np.nan)
    )


def paired_test(candidate, baseline, draws=10_000, seed=42):
    if not candidate or candidate.keys() != baseline.keys():
        raise ValueError("Missing or mismatched pair coverage")
    channels = sorted(next(iter(candidate.values())))
    banks = {}
    count = 0
    for pair in sorted(candidate):
        if sorted(candidate[pair]) != channels or sorted(baseline[pair]) != channels:
            raise ValueError(f"Channel mismatch at {pair}")
        parts = np.array(
            [[group[pair][ch] for ch in channels] for group in (candidate, baseline)]
        )
        if np.isfinite(parts).all():
            banks.setdefault(pair[0], np.zeros_like(parts))
            banks[pair[0]] += parts
            count += 1
    n = len(banks)
    result = {"pairs": count, "benchmarks": n}
    if not n:
        return result
    bank = np.stack(list(banks.values()))
    a, b = bank[:, 0], bank[:, 1]
    x, y = pooled(a.sum(axis=0)).item(), pooled(b.sum(axis=0)).item()
    if not math.isfinite(x) or not math.isfinite(y):
        return result
    delta = x - y
    result.update(candidate_value=x, baseline_value=y, delta=delta)
    if n < 2:
        return result
    exact = n <= 16
    trials = 2**n if exact else draws
    rng = np.random.default_rng(seed)
    extreme = 0
    # Swap complete benchmark records, including model-dependent denominators.
    def switched(bits, first, other):
        totals = bits @ first.reshape(n, -1) + (1 - bits) @ other.reshape(n, -1)
        return pooled(totals.reshape(len(bits), len(channels), 2))

    for start in range(0, trials, 512):
        size = min(512, trials - start)
        bits = (
            (np.arange(start, start + size)[:, None] >> np.arange(n)) & 1
            if exact
            else rng.integers(0, 2, size=(size, n))
        )

        perm = np.abs(switched(bits, a, b) - switched(bits, b, a))
        if not np.isfinite(perm).all():
            raise ValueError("Undefined estimator after a benchmark swap")
        extreme += np.count_nonzero(
            (perm >= abs(delta)) | np.isclose(perm, abs(delta), rtol=1e-12, atol=0)
        )
    result["p"] = extreme / trials if exact else (1 + extreme) / (1 + trials)
    return result


def baseline_tests(run, scores, target, baselines):
    modes = {
        policy: target if policy == "val_loss" else f"{target}@{policy}"
        for policy in scores
    }
    terms = read_terms(run, {*modes.values(), *baselines})
    tests = []
    for policy, mode in modes.items():
        for metric in METRICS:
            for base in baselines:
                result = paired_test(terms[mode, metric], terms[base, metric])
                for key, name in (
                    ("candidate_value", target),
                    ("baseline_value", base),
                ):
                    if not np.isclose(
                        result.get(key, np.nan),
                        scores[policy][name][metric],
                        rtol=1e-7,
                        atol=1e-14,
                        equal_nan=True,
                    ):
                        raise ValueError(
                            f"Paired score differs from summary: {policy}/{name}/{metric}"
                        )
                tests.append(
                    dict(result, checkpoint_metric=policy, metric=metric, baseline=base)
                )
    _holm(tests)
    return tests
