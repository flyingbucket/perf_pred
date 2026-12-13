"""Run data: one machine map, raw pairs, probe-name validation."""

from __future__ import annotations

import numpy as np
import pytest

from perf_pred.data.schemas import MachineData, ProbeLibrary, ProgressSeries
from perf_pred.pairing import PairingCfg, MachinePair
from perf_pred.training import run as mod


def _machine(name: str, probes=("p0", "p1"), bench: str = "b0") -> MachineData:
    series = ProgressSeries(rates=np.ones((6, 8), dtype=np.float32))
    tree = {bench: {"3.0GHz": {0: series}}}
    library = {p: {"3.0GHz": {0: series}} for p in probes}
    return MachineData(
        machine=name,
        data=tree,
        static=np.zeros(20),
        probe_library=ProbeLibrary(library),
    )


def _pairing() -> PairingCfg:
    return PairingCfg(mode="directed", pairs=(MachinePair("a", "b"),))


def test_load_run_data_returns_machines_and_pairs(monkeypatch):
    machines = [_machine("a"), _machine("b")]
    monkeypatch.setattr(mod, "load_data", lambda cfg: machines)
    run = mod.load_run_data(object(), _pairing())
    assert sorted(run.machines) == ["a", "b"]
    assert len(run.pairs) == 1
    assert run.pairs[0].src_machine == "a"


def test_mismatched_probe_names_are_rejected(monkeypatch):
    machines = [_machine("a"), _machine("b", probes=("p0", "other"))]
    monkeypatch.setattr(mod, "load_data", lambda cfg: machines)
    with pytest.raises(ValueError, match="probe names differ"):
        mod.load_run_data(object(), _pairing())


def test_machine_without_probes_is_allowed(monkeypatch):
    machines = [_machine("a"), _machine("b", probes=())]
    monkeypatch.setattr(mod, "load_data", lambda cfg: machines)
    assert mod.load_run_data(object(), _pairing()).pairs


def test_no_machine_is_an_error(monkeypatch):
    monkeypatch.setattr(mod, "load_data", lambda cfg: [])
    with pytest.raises(ValueError, match="no machine"):
        mod.load_run_data(object(), _pairing())


def test_no_pair_is_an_error(monkeypatch):
    machines = [_machine("a"), _machine("b", bench="different")]
    monkeypatch.setattr(mod, "load_data", lambda cfg: machines)
    with pytest.raises(ValueError, match="no sample"):
        mod.load_run_data(object(), _pairing())
