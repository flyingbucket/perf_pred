"""Baselines: identity and per-channel log-affine translation.

Affine fits live in log(rate + eps) space so a pure machine scaling is exactly
representable; log1p would distort it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perf_pred.data.schemas import Pair

EPS = 1e-6


@dataclass
class Pred:
    rates: np.ndarray  # (C, T) linear space, per instruction


def identity(pair: Pair) -> Pred:
    return Pred(rates=pair.src.rates.copy())


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xm, ym = x.mean(), y.mean()
    denom = ((x - xm) ** 2).sum()
    a = ((x - xm) * (y - ym)).sum() / denom if denom > 0 else 0.0
    return float(a), float(ym - a * xm)


class AffineModel:
    def __init__(self, coefs: list[tuple[float, float]]):
        self.coefs = coefs

    def predict(self, pair: Pair) -> Pred:
        rates = np.empty((pair.src.rates.shape[0], pair.src.rates.shape[1]))
        for ci, (a, b) in enumerate(self.coefs):
            x = np.log(pair.src.rates[ci] + EPS)
            rates[ci] = np.clip(np.exp(a * x + b) - EPS, 0, None)
        return Pred(rates=rates)


def fit_affine(train: list[Pair]) -> AffineModel:
    coefs = []
    for ci in range(train[0].src.rates.shape[0]):
        xs, ys = [], []
        for p in train:
            s, d = p.src.rates[ci], p.dst.rates[ci]
            pos = (s > 0) & (d > 0)  # log-affine undefined at zero; skip those bins
            xs.append(np.log(s[pos] + EPS))
            ys.append(np.log(d[pos] + EPS))
        coefs.append(_fit(np.concatenate(xs), np.concatenate(ys)))
    return AffineModel(coefs)
