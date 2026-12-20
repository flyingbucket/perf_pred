"""Run hyperparameters shared by every model family and pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RANKER_INPUT_MODES = ("raw", "normalized", "concat", "linear")


@dataclass(frozen=True)
class ModelVariantCfg:
    mode: str
    params: dict[str, Any]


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
    mode_workers: int | None = None
    deterministic: bool = True
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    lam: float = 0.1
    seed: int = 42
    modes: tuple[str, ...] | None = None
    warmup_epochs: int = 2
    checkpoint_metric: str = "val_loss"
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

    skip_prior: str = "identity"
    shape_fraction: float = 0.0
    ranker_input_mode: str = "raw"
    ranker_aux_loss: bool = False
    ranker_cosine_margin: float = 0.2
    model_variants: dict[str, ModelVariantCfg] = field(default_factory=dict)
    explicit_model_variants: bool = False

    def __post_init__(self) -> None:
        if self.checkpoint_metric not in {"val_loss", "val_macro_nrmse"}:
            raise ValueError("checkpoint_metric must be val_loss or val_macro_nrmse")
        if self.skip_prior not in {"identity", "affine"}:
            raise ValueError("skip_prior must be identity or affine")
        if not 0 <= self.shape_fraction < 1:
            raise ValueError("shape_fraction must be in [0, 1)")
        if self.mode_workers is not None and (
            type(self.mode_workers) is not int or self.mode_workers < 1
        ):
            raise ValueError("mode_workers must be positive")
        if self.ranker_input_mode not in RANKER_INPUT_MODES:
            raise ValueError(f"ranker input_mode must be one of {RANKER_INPUT_MODES}")
        if not isinstance(self.ranker_aux_loss, bool):
            raise TypeError("ranker aux_loss must be a boolean")
        margin = self.ranker_cosine_margin
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not 0 <= margin < 1
        ):
            raise ValueError("ranker cosine_margin must be in [0, 1)")
