"""Run configuration shared by every model family and pipeline.

Field names are stable because a run's ``config.json`` is a frozen record of
what produced a checkpoint.  The dataclass is intentionally a superset of the
two current families; a config only supplies the keys its pair uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunCfg:
    model: str = "transformer"
    pipeline: str | None = None
    slug: str = "end2end"
    stamp: str | None = None
    config_file: Path | None = None
    run_root: Path = Path("experiments")

    # execution placement.  Tensor math runs on ``device`` only; CPU is opt-in
    # so a misconfigured GPU run fails instead of silently slowing down.
    device: str = "cuda"
    # Loader workers are the only CPU work in the loop; one thread each keeps
    # them from fighting the accelerator host threads.
    num_workers: int = 4
    threads: int = 1
    #: Two runs of the same config must agree; GPU kernels default otherwise.
    deterministic: bool = True

    # shared training knobs
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-2
    lam: float = 0.1
    seed: int = 42
    bins: dict[str, int] = field(
        default_factory=lambda: {
            "spec": 1024,
            "hybrid": 1024,
            "probe": 64,
        }
    )
    min_rows_per_bin: float = 2.0
    npz: Path = Path("data/demo/micro_npz")
    #: Parsed-corpus cache.  The PerfCount CSVs are wide, so parsing them once
    #: and reusing the small npz keeps repeat runs off the CPU.
    cache_dir: Path = Path("data/cache")
    perfcount_root: Path = Path("data/PerfCount_processed")
    channels: tuple[str, ...] = (
        "cycles:u",
        "branches:u",
        "branch-misses:u",
        "l1-dcache-loads:u",
        "l1-dcache-load-misses:u",
        "dtlb-load-misses:u",
    )
    machines: tuple[str, ...] = ()
    probe_machine: str = ""
    phase_roles: dict[int, str] = field(
        default_factory=lambda: {0: "train", 1: "test", 2: "ref"}
    )
    freq_policy: str = "max"
    max_missing_frac: float = 0.1
    noise_floor_path: Path = Path("data/noise_floor.json")
    processed: Path = Path("data/processed")
    library: Path = Path("data/demo/probe_library.json")
    raw_desktop: Path = (
        Path.home() / "CODE/perf_data/data/raw/magi_desktop/gcc16_native_base"
    )
    noise_benchmarks: tuple[str, ...] = ("505.mcf_r",)
    modes: tuple[str, ...] | None = None

    # staged_cv (shared four-fold protocol)
    stage_epochs: tuple[int, ...] = (30, 60, 90, 150)
    stage_hybrid_frac: tuple[float, ...] = (1.0, 0.6, 0.3, 0.0)
    stage2_lr: float = 1e-4
    folds: int = 4
    pretrain_sizes: tuple[str, ...] = ("train", "test")
    min_pairs_per_size: int = 6
    tokens: int = 256
    patch: int = 4
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 1
    dropout: float = 0.05
    warmup_epochs: int = 2
    window: int = 0
    stem_channels: int = 32
    probe_hidden: int = 24

    # cnn-film ranker auxiliary loss (single_loop and staged_cv)
    aux_coef: float = 0.1
    aux_epochs: int = 30

    # single_loop early stop
    epochs: int = 150
    patience: int = 40

    # cross-machine protocols (PerfCount pretrain, magi translation target)
    pc_arch: tuple[str, ...] = ("x86",)
    pc_phase: int = 0
    pc_bins: int = 128
    magi_train: str = "magi_desktop"
    magi_size: str = "ref"
    cond_dim: int = 48
    pretrain_epochs: int = 40
    ft1_epochs: int = 20
    ft2_epochs: int = 10
    ft_lr: float = 1e-4
    ft_lr_schedule: str = "cosine"
    stem_update_f1: str = "train"
    stem_update_f2: str = "train"
    stem_momentum: float = 0.99
    ft2_replay: float = 0.3
    holdout_benchmarks: tuple[str, ...] = ()


@dataclass
class Report:
    path: str
    history: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)


@dataclass
class PipelineResult:
    report: dict
    markdown: str
    history: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
