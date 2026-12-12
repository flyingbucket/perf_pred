"""Torch dataset adapters over the numpy data schemas.

``perf_pred.data`` builds ``Pair`` objects in numpy; this module is the only
place that turns them into tensor samples and batches.

One sample:

    x      (C, T)    source log1p per-instruction rates
    cond   (48,)     the pair's own static machine-pair condition
    gr     (C, T)    target per-instruction rates over every channel
    target (L,)      uniform probe distribution, present only with a probe bank
    probes (L,C,Tm)  shared probe bank, attached once per batch

There is no coverage mask: a series that missed a channel is dropped while the
machine is assembled, so every sample has the same channels as its batch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from perf_pred.data.schemas import Pair

_STACKED = ("x", "cond", "gr", "target")


def _tensor(a: Any) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(np.nan_to_num(a), dtype=np.float32))


def _pair_sample(pair: Pair) -> dict[str, Any]:
    return {
        "x": _tensor(pair.src.log_input()),
        "cond": _tensor(pair.cond),
        "gr": _tensor(pair.dst.rates),
    }


class PairDataset(Dataset):
    """``Pair`` -> translation sample plus an optional uniform probe target."""

    def __init__(self, pairs: list[Pair], probes: np.ndarray | None = None):
        self.pairs = pairs
        self.probes = _tensor(probes) if probes is not None else None
        self.targets = (
            np.full((len(pairs), probes.shape[0]), 1.0 / probes.shape[0])
            if probes is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        sample = _pair_sample(self.pairs[i])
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
    out = {k: v[i : i + 1] for k, v in batch.items() if k in ("x", "cond", "gr")}
    if "probes" in batch:
        out["probes"] = batch["probes"]
    return out
