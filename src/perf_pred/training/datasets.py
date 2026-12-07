"""Torch dataset adapters over the numpy data schemas.

``perf_pred.data`` builds ``Pair`` / ``SeriesPair`` / probe banks in numpy;
this module is the only place that turns them into tensor samples and batches.
Samples are dictionaries with a fixed key set:

    x      (8, T)    source log1p rates + log duration
    cond   (40,)     static machine-pair features
    gr     (6, T)    target rates in TARGET_CHANNELS order
    gd     (T,)      target bin durations
    mask   (6, T)    coverage mask over target channels
    sig    (16,)     source signature, optionally standardized
    target (L,)      probe distribution (ranker only)
    weights(L,)      probe weights, uniform without a composition target
    probes (L,7,Tm)  shared probe bank, attached once per batch
    micros (M,7,32)  legacy per-benchmark micro series (demo only)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.dataset import model_input, pair_mask
from perf_pred.data.features import cond_vector, signature
from perf_pred.data.probe_library import composition_target
from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair

_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]
_STACKED = ("x", "cond", "gr", "gd", "mask", "sig", "target", "weights")


def _tensor(a: Any) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32))


def normalize_cond(cond: np.ndarray) -> np.ndarray:
    """Per-sample z-score of the 40 static features.

    A machine pair contributes one constant vector, so cross-sample
    standardization would collapse it to zero.  Per-sample z-scoring keeps the
    relative pattern of the two machines and still removes raw unit scale.
    """
    m = cond.mean(axis=-1, keepdims=True)
    s = cond.std(axis=-1, keepdims=True) + 1e-6
    return (cond - m) / s


def condition_vector() -> np.ndarray:
    """Normalized (40,) condition shared by every sample of a machine pair."""
    return normalize_cond(cond_vector())


def probe_weights(
    pairs: list[SeriesPair], library: dict | None, n_probes: int
) -> np.ndarray:
    """Per-program probe weights for stage 1.

    Uniform weights give the encoder the same input for every program.  Hybrid
    pairs carry the segment composition, which maps to a sharp probe mixture.
    """
    uniform = np.full(n_probes, 1.0 / n_probes)
    out = []
    for p in pairs:
        w = composition_target(p.shares, library) if (library and p.shares) else uniform
        out.append(w)
    return np.stack(out)


def _series_sample(
    src: ProgressSeries,
    dst: ProgressSeries,
    cond: np.ndarray,
    sig_stats=None,
    *,
    include_sig: bool = True,
) -> dict[str, Any]:
    sample = {
        "x": _tensor(model_input(src)),
        "cond": _tensor(cond),
        "gr": _tensor(dst.rates[_IDX]),
        "gd": _tensor(dst.durations),
        "mask": _tensor(pair_mask(dst)),
    }
    if include_sig:
        sig = signature(src)
        if sig_stats is not None:
            mean, std = sig_stats
            sig = (sig - mean) / std
        sample["sig"] = _tensor(sig)
    return sample


class PairDataset(Dataset):
    """src/dst series -> tensor samples for the translator stages.

    Works for big ``Pair`` and hybrid ``SeriesPair``: both expose ``src``,
    ``dst`` and ``shares`` is only read when ``library`` is given.
    """

    def __init__(
        self,
        pairs: list[Pair] | list[SeriesPair],
        cond: np.ndarray,
        probes: np.ndarray | None = None,
        sig_stats: tuple[np.ndarray, np.ndarray] | None = None,
        library: dict | None = None,
    ):
        self.pairs = pairs
        self.cond = cond
        self.sig_stats = sig_stats
        self.probes = _tensor(probes) if probes is not None else None
        self.weights = (
            probe_weights(pairs, library, probes.shape[0])
            if probes is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        pair = self.pairs[i]
        sample = _series_sample(pair.src, pair.dst, self.cond, self.sig_stats)
        if self.probes is not None:
            sample["probes"] = self.probes
        if self.weights is not None:
            sample["weights"] = _tensor(self.weights[i])
        return sample


class RankerDataset(Dataset):
    """Signature -> probe distribution, supervised by hybrid composition."""

    def __init__(
        self,
        pairs: list[SeriesPair],
        sig_stats: tuple[np.ndarray, np.ndarray],
        library: dict,
    ):
        mean, std = sig_stats
        n_l = library["n"]
        uniform = np.full(n_l, 1.0 / n_l)
        self.sig = np.stack([(signature(p.src) - mean) / std for p in pairs]).astype(
            np.float32
        )
        self.target = np.stack(
            [
                composition_target(p.shares, library) if p.shares else uniform
                for p in pairs
            ]
        ).astype(np.float32)

    def __len__(self) -> int:
        return len(self.sig)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        return {
            "sig": torch.from_numpy(self.sig[i]),
            "target": torch.from_numpy(self.target[i]),
        }


class LegacyPairDataset(Dataset):
    """Plan 2/3 demo: pair -> sample, optionally reversed, with micro series."""

    def __init__(self, pairs: list[Pair], reverse: bool = False):
        self.pairs = pairs
        self.reverse = reverse

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        p = self.pairs[i]
        src, dst = (p.dst, p.src) if self.reverse else (p.src, p.dst)
        cond = np.concatenate([p.cond[20:], p.cond[:20]]) if self.reverse else p.cond
        micros = p.micros if not self.reverse else np.zeros((0, 7, 32))
        sample = _series_sample(src, dst, cond, include_sig=False)
        sample["micros"] = _tensor(micros)
        return sample


def _pad_micros(items: list[Tensor]) -> Tensor:
    m_max = max([m.shape[0] for m in items] + [0])
    out = torch.zeros((len(items), m_max, 7, 32))
    for i, m in enumerate(items):
        out[i, : m.shape[0]] = m
    return out


def collate(samples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stack per-sample tensors; keep the shared probe bank in one copy."""
    batch = {
        k: torch.stack([s[k] for s in samples]) for k in _STACKED if k in samples[0]
    }
    if "micros" in samples[0]:
        batch["micros"] = _pad_micros([s["micros"] for s in samples])
    if "probes" in samples[0]:
        batch["probes"] = samples[0]["probes"]
    return batch


def loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader:
    """Single-process loader with a seeded shuffle.

    The datasets are small and live in memory, so workers would only add
    overhead and copy the probe bank per process.
    """
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(0 if seed is None else seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate,
        num_workers=0,
    )


def full_batch(dataset: Dataset) -> dict[str, Tensor]:
    """Whole dataset as one batch, for evaluation and early stopping."""
    return collate([dataset[i] for i in range(len(dataset))])
