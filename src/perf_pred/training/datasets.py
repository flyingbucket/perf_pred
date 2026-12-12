"""Torch dataset adapters over the numpy data schemas.

``perf_pred.data`` builds ``Pair`` / ``SeriesPair`` / probe banks in numpy;
this module is the only place that turns them into tensor samples and batches.

One sample:

    x      (C, T)    source log1p per-instruction rates
    cond   (40,)     static machine-pair features
    gr     (C, T)    target per-instruction rates in TARGET_CHANNELS order
    mask   (C, T)    coverage mask over target channels
    target (L,)      probe distribution from composition shares, else uniform
    probes (L,C,Tm)  shared probe bank, attached once per batch
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from perf_pred.data.channels import CHANNELS, TARGET_CHANNELS
from perf_pred.data.dataset import model_input, pair_mask
from perf_pred.data.features import cond_vector
from perf_pred.data.probe_library import composition_target
from perf_pred.data.schemas import Pair, ProgressSeries, SeriesPair

_IDX = [CHANNELS.index(c) for c in TARGET_CHANNELS]
_STACKED = ("x", "cond", "gr", "mask", "target")


def _tensor(a: Any) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(np.nan_to_num(a), dtype=np.float32))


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


def _series_sample(
    src: ProgressSeries,
    dst: ProgressSeries,
    cond: np.ndarray,
) -> dict[str, Any]:
    return {
        "x": _tensor(model_input(src)),
        "cond": _tensor(cond),
        "gr": _tensor(dst.rates[_IDX]),
        "mask": _tensor(pair_mask(dst)),
    }


def composition_targets(
    pairs: list[Pair] | list[SeriesPair],
    library: dict | None,
    n_probes: int,
) -> np.ndarray:
    """(N, L) probe distributions; uniform when a pair has no composition."""
    uniform = np.full(n_probes, 1.0 / n_probes)
    out = [
        composition_target(p.shares, library) if (library and p.shares) else uniform
        for p in pairs
    ]
    return np.stack(out)


class PairDataset(Dataset):
    """src/dst series -> translation sample plus probe target.

    Works for big ``Pair`` and hybrid ``SeriesPair``: both expose ``src`` and
    ``dst``; ``shares`` is only read when ``library`` is given.
    """

    def __init__(
        self,
        pairs: list[Pair] | list[SeriesPair],
        cond: np.ndarray,
        probes: np.ndarray | None = None,
        library: dict | None = None,
    ):
        self.pairs = pairs
        self.cond = cond
        self.probes = _tensor(probes) if probes is not None else None
        self.targets = (
            composition_targets(pairs, library, probes.shape[0])
            if probes is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        pair = self.pairs[i]
        sample = _series_sample(pair.src, pair.dst, self.cond)
        if self.probes is not None:
            sample["probes"] = self.probes
            sample["target"] = _tensor(self.targets[i])
        return sample


def collate(samples: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stack per-sample tensors; keep the shared probe bank in one copy."""
    if not samples:
        return {}
    widths = {int(s["x"].shape[-1]) for s in samples if "x" in s}
    if len(widths) > 1:
        raise ValueError(
            f"batch mixes series widths {sorted(widths)}; a batch must be "
            "equal-width. Set the same bins value for every size read by one "
            "pipeline (train/ref/test), or split by width before collating."
        )
    batch = {
        k: torch.stack([s[k] for s in samples]) for k in _STACKED if k in samples[0]
    }
    if "probes" in samples[0]:
        batch["probes"] = samples[0]["probes"]
    return batch


def loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Seeded loader; workers do the per-sample CPU work off the main process.

    ``persistent_workers`` keeps the worker pool alive across epochs so the
    probe bank is copied once per run, not once per epoch.
    """
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(0 if seed is None else seed)
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def full_batch(dataset: Dataset) -> dict[str, Tensor]:
    """Whole dataset as one batch, for evaluation and early stopping."""
    return collate([dataset[i] for i in range(len(dataset))])


def slice_batch(batch: dict[str, Tensor], i: int) -> dict[str, Tensor]:
    """One sample of a full batch; the probe bank stays whole."""
    out = {
        k: v[i : i + 1]
        for k, v in batch.items()
        if k in ("x", "cond", "gr", "mask")
    }
    out["probes"] = batch["probes"]
    return out
