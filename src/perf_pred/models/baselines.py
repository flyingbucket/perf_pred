"""Baselines: identity and per-channel log-affine translation (Task 5).

Affine fits live in log(rate + eps) space so a pure machine scaling is exactly
representable; log1p would distort it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.schemas import Pair

EPS = 1e-6
_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]


@dataclass
class Pred:
    rates: np.ndarray  # (6, T) linear space
    durations: np.ndarray  # (T,) linear space


def identity(pair: Pair) -> Pred:
    return Pred(rates=pair.src.rates[_IDX].copy(), durations=pair.src.durations.copy())


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xm, ym = x.mean(), y.mean()
    denom = ((x - xm) ** 2).sum()
    a = ((x - xm) * (y - ym)).sum() / denom if denom > 0 else 0.0
    return float(a), float(ym - a * xm)


class AffineModel:
    def __init__(self, coefs: list[tuple[float, float]], dur_coef: tuple[float, float]):
        self.coefs = coefs
        self.dur_coef = dur_coef

    def predict(self, pair: Pair) -> Pred:
        rates = np.empty((len(TARGET_CHANNELS), pair.src.rates.shape[1]))
        for ci, (a, b) in enumerate(self.coefs):
            x = np.log(pair.src.rates[_IDX[ci]] + EPS)
            rates[ci] = np.clip(np.exp(a * x + b) - EPS, 0, None)
        a, b = self.dur_coef
        dur = np.exp(a * np.log(pair.src.durations + EPS) + b) - EPS
        return Pred(rates=rates, durations=np.clip(dur, 1e-9, None))


def fit_affine(train: list[Pair]) -> AffineModel:
    coefs = []
    for ci in range(len(TARGET_CHANNELS)):
        xs, ys = [], []
        for p in train:
            s, d = p.src.rates[_IDX[ci]], p.dst.rates[_IDX[ci]]
            pos = (s > 0) & (d > 0)  # log-affine undefined at zero; skip those bins
            xs.append(np.log(s[pos] + EPS))
            ys.append(np.log(d[pos] + EPS))
        coefs.append(_fit(np.concatenate(xs), np.concatenate(ys)))
    x = np.concatenate([np.log(p.src.durations + EPS) for p in train])
    y = np.concatenate([np.log(p.dst.durations + EPS) for p in train])
    return AffineModel(coefs, _fit(x, y))
