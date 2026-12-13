"""Run hyperparameters shared by every model family and pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunCfg:
    model: str = "transformer"
    pipeline: str | None = None
    slug: str = "end2end"
    stamp: str | None = None
    config_file: Path | None = None
    run_root: Path = Path("experiments")

    device: str = "cuda"
    num_workers: int = 4
    threads: int = 1
    deterministic: bool = True
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    lam: float = 0.1
    seed: int = 42
    modes: tuple[str, ...] | None = None
    warmup_epochs: int = 2
    aux_coef: float = 0.1

    tokens: int = 256
    patch: int = 4
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 1
    dropout: float = 0.05
    window: int = 0
    stem_channels: int = 32
    probe_hidden: int = 24
