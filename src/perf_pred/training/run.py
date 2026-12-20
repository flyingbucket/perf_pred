"""Run data, context and driver: load machines once, then dispatch a pipeline."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from perf_pred.config import (
    DataCfg,
    Reporter,
    RunCfg,
    default_stamp,
    run_dir as run_path,
    write_config_snapshot,
    write_run_meta,
)
from perf_pred.config.loader import LoadedConfig
from perf_pred.data.machine_data import load_data
from perf_pred.data.schemas import MachineData, Pair
from perf_pred.models.registry import ModelSpec, get_model
from perf_pred.models.static import fit_static_stats
from perf_pred.models.variants import Variant
from perf_pred.pairing import PairingCfg, pair_all
from perf_pred.training import runner
from perf_pred.training.checkpoints import restore
from perf_pred.training.pipelines import get_pipeline
from perf_pred.training.runner import Env


@dataclass(frozen=True)
class RunData:
    machines: dict[str, MachineData]
    pairs: list[Pair]


def _check_probes(machines: dict[str, MachineData]) -> None:
    """Non-empty probe libraries must agree; machines without probes are allowed."""
    have = {n: m for n, m in machines.items() if m.probe_library.names()}
    if not have:
        return
    reference, first = next(iter(have.items()))
    expected = set(first.probe_library.names())
    for name, machine in have.items():
        got = set(machine.probe_library.names())
        if got != expected:
            raise ValueError(
                f"machine {name!r} probe names differ from {reference!r}: "
                f"missing {sorted(expected - got)}, extra {sorted(got - expected)}"
            )


def load_run_data(
    data_cfg: DataCfg, pairing_cfg: PairingCfg, target_probe_library: bool = False
) -> RunData:
    """Load every configured machine, validate probe libraries, then pair."""
    machines = {m.machine: m for m in load_data(data_cfg)}
    if not machines:
        raise ValueError(
            f"no machine loaded from {sorted(getattr(data_cfg, 'machines', ()))}; "
            "check [data].machines and the collection roots"
        )
    if not target_probe_library:
        _check_probes(machines)
    pairs = pair_all(machines, pairing_cfg)
    if not pairs:
        raise ValueError(
            "pairing produced no samples; check [pairing].pairs, shared "
            "benchmarks and phase/length settings"
        )
    return RunData(machines=machines, pairs=pairs)


def _variants(cfg: RunCfg, spec: ModelSpec) -> list[Variant]:
    available = {
        name: variant for name, variant in spec.variants.items() if variant.trainable
    }
    if cfg.explicit_model_variants:
        available.clear()
    for name, settings in cfg.model_variants.items():
        if name in spec.variants and (
            not cfg.explicit_model_variants or settings.mode != name
        ):
            raise ValueError(f"model variant {name!r} conflicts with a built-in mode")
        if settings.mode not in spec.trained_variants:
            raise ValueError(
                f"unknown base mode {settings.mode!r} for model variant {name!r}"
            )
        available[name] = replace(spec.variants[settings.mode], name=name)

    variants = []
    default_modes = available if cfg.explicit_model_variants else spec.trained_variants
    for name in dict.fromkeys(cfg.modes or default_modes):
        if name not in available:
            raise ValueError(
                f"mode {name!r} is not a trainable variant of {spec.name!r}; "
                f"choose from {sorted(available)}"
            )
        variants.append(available[name])
    return variants


@dataclass
class RunContext:
    cfg: RunCfg
    data_cfg: DataCfg
    data: RunData
    spec: ModelSpec
    pipeline_cfg: Any
    stats: tuple[Tensor, Tensor]
    device: torch.device
    run_dir: Path
    reporter: Reporter

    def _variant_cfg(self, variant: Variant) -> RunCfg:
        settings = self.cfg.model_variants.get(variant.name)
        return (
            replace(self.cfg, **settings.params) if settings is not None else self.cfg
        )

    def env(self, variant: Variant | None = None) -> Env:
        return Env(
            cfg=self._variant_cfg(variant) if variant is not None else self.cfg,
            machines=self.data.machines,
            channels=self.data_cfg.channels,
            probes_t=self.data_cfg.bins["probe"],
            device=self.device,
            history=self.reporter.history,
            checkpoint_dir=self.run_dir / "checkpoints",
            target_probe_library=self.spec.target_probe_library,
            channel_scales=tuple(
                self.data_cfg.channel_scales[c] for c in self.data_cfg.channels
            )
            if self.data_cfg.channel_scales
            else (),
        )

    def variants(self) -> list[Variant]:
        return _variants(self.cfg, self.spec)

    def build(self, variant: Variant) -> tuple[Any, Any | None]:
        cfg = self._variant_cfg(variant)
        channels = len(self.data_cfg.channels)
        model = self.spec.build(cfg, variant, channels)
        self.spec.attach_static(model, self.stats)
        if self.spec.target_probe_library:
            aux = self.spec.build_aux(
                cfg,
                variant,
                self._n_probes(),
                channels,
                channel_names=self.data_cfg.channels,
            )
        else:
            aux = self.spec.build_aux(cfg, variant, self._n_probes(), channels)
        model.to(self.device)
        if aux is not None:
            aux.to(self.device)
        return model, aux

    def save(self, model, aux, name: str) -> None:
        def cpu(state):
            return (
                None
                if state is None
                else {k: v.detach().cpu() for k, v in state.items()}
            )

        torch.save(
            {
                "model": cpu(model.state_dict()),
                "aux": cpu(None if aux is None else aux.state_dict()),
            },
            self.run_dir / "checkpoints" / f"{name}.pt",
        )

    def test_checkpoints(self, env, model, aux, variant, pairs, macro_checkpoint):
        self.save(model, aux, f"{self.cfg.pipeline}_{variant.name}")
        self.reporter.metrics(
            runner.evaluate(env, self.spec, model, aux, variant, pairs, split="test")
        )
        if macro_checkpoint is not None:
            restore(macro_checkpoint, model, aux)
            alternate = replace(variant, name=f"{variant.name}@val_macro_nrmse")
            self.reporter.metrics(
                runner.evaluate(
                    env, self.spec, model, aux, alternate, pairs, split="test"
                )
            )

    def _n_probes(self) -> int:
        # The two machines' banks are concatenated along the probe axis.
        return 2 * len(next(iter(self.data.machines.values())).probe_library)


@dataclass(frozen=True)
class _RunInputs:
    cfg: RunCfg
    data_cfg: DataCfg
    data: RunData
    pipeline_cfg: Any
    stats: tuple[np.ndarray, np.ndarray]
    device: torch.device
    run_dir: Path


def _run_mode(inputs: _RunInputs, mode: str, include_baselines: bool) -> None:
    # Registry hooks include lambdas, so resolve them inside the spawned process.
    cfg = replace(inputs.cfg, modes=(mode,))
    spec = get_model(cfg.model)
    if not include_baselines:
        spec = replace(spec, baselines=())
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.manual_seed(cfg.seed)
    reporter = Reporter(inputs.run_dir, mode)
    try:
        ctx = RunContext(
            cfg,
            inputs.data_cfg,
            inputs.data,
            spec,
            inputs.pipeline_cfg,
            (torch.from_numpy(inputs.stats[0]), torch.from_numpy(inputs.stats[1])),
            inputs.device,
            inputs.run_dir,
            reporter,
        )
        get_pipeline(cfg.pipeline).run(ctx)
    finally:
        reporter.close()


def run(cfg: RunCfg, loaded: LoadedConfig) -> Path:
    """Load and pair once, dispatch independent modes, then summarize the run."""
    spec = get_model(cfg.model)
    pipeline = get_pipeline(cfg.pipeline or spec.default_pipeline)
    if pipeline.name not in spec.allowed_pipelines:
        raise ValueError(
            f"model {cfg.model!r} does not support pipeline {pipeline.name!r}; "
            f"allowed: {sorted(spec.allowed_pipelines)}"
        )
    cfg.pipeline = pipeline.name
    variants = _variants(cfg, spec)
    device = runner.resolve(cfg.device)
    run_dir = run_path(cfg.run_root, cfg.model, cfg.slug, cfg.stamp or default_stamp())
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    write_config_snapshot(run_dir, cfg)
    write_run_meta(run_dir, cfg, cfg.config_file)
    data = load_run_data(loaded.data, loaded.pairing, spec.target_probe_library)
    stats_machines = data.machines
    if pipeline.name == "cross_machine":
        training_machines = loaded.pipeline.training_machines
        stats_machines = {
            name: machine
            for name, machine in data.machines.items()
            if name in training_machines
        }
    # Copy the two small CPU vectors with the NumPy data, avoiding tensor IPC.
    mean, std = fit_static_stats(stats_machines)
    inputs = _RunInputs(
        cfg,
        loaded.data,
        data,
        loaded.pipeline,
        (mean.numpy(), std.numpy()),
        device,
        run_dir,
    )
    workers = min(cfg.mode_workers or len(variants), len(variants))
    # Only the first mode evaluates the shared baselines, once per split/fold.
    if workers == 1:
        for index, variant in enumerate(variants):
            _run_mode(inputs, variant.name, index == 0)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(_run_mode, inputs, variant.name, index == 0)
                for index, variant in enumerate(variants)
            ]
            for future in futures:
                future.result()
    # Render reports only in the parent, after all worker CSVs are closed.
    from perf_pred.evaluation.report import report

    report(run_dir)
    return run_dir
