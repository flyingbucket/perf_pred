"""Pairing rules, phase math and the rule registry."""

from __future__ import annotations

import numpy as np
import pytest

from perf_pred.data.schemas import MachineData, ProgressSeries
from perf_pred.pairing import freq_ghz, phase_combinations
from perf_pred.pairing.directed import DIRECTED_SPEC, directed_pairs, pair_machines
from perf_pred.pairing.registry import (
    PAIRINGS,
    get_pairing,
    pair_all,
    register_pairing,
)
from perf_pred.pairing.spec import (
    MachinePair,
    PairingCfg,
    PairingContext,
    PairingSpec,
)


def _ps(t: int = 4, c: int = 1, value: float = 1.0, instructions: float = 0.0):
    return ProgressSeries(
        rates=np.full((c, t), value, dtype=np.float32),
        instructions=instructions,
    )


def _phases(**instructions: float) -> dict[int, ProgressSeries]:
    return {
        int(phase.removeprefix("p")): _ps(instructions=value)
        for phase, value in instructions.items()
    }


def test_freq_ghz_parses_the_modulation_value():
    assert freq_ghz("4.2GHz") == 4.2
    assert freq_ghz("4.10GHz") == 4.1
    with pytest.raises(ValueError, match="frequency"):
        freq_ghz("4200MHz")


def test_all_phases_cross_product_is_ordered():
    got = phase_combinations(
        _phases(p1=100, p0=100), _phases(p0=100, p1=100), "all", 0.1
    )
    assert got == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_length_keeps_close_totals_and_drops_far_ones():
    src = _phases(p0=100)
    assert phase_combinations(src, _phases(p0=105), "length", 0.1) == [(0, 0)]
    assert phase_combinations(src, _phases(p0=130), "length", 0.1) == []


def test_length_keeps_both_directions():
    assert phase_combinations(_phases(p0=105), _phases(p0=100), "length", 0.1) == [
        (0, 0)
    ]


def test_length_skips_unknown_instruction_totals():
    assert phase_combinations(_phases(p0=0), _phases(p0=10), "length", 1.0) == []


def test_unknown_phase_mode_names_the_field():
    with pytest.raises(ValueError, match="phase_match"):
        phase_combinations(_phases(p0=1), _phases(p0=1), "closest", 0.1)


def test_same_phase_preserves_only_shared_workloads():
    assert phase_combinations(
        {-2: None, 0: None, 1: None}, {-2: None, 1: None}, "same", 0
    ) == [(-2, -2), (1, 1)]


# --- directed rule ----------------------------------------------------------


def _data(**freqs):
    """``freqs`` maps frequency -> {phase: instructions}."""
    return {
        freq: {phase: _ps(instructions=ins) for phase, ins in phases.items()}
        for freq, phases in freqs.items()
    }


def _machine(name: str, data: dict) -> MachineData:
    return MachineData(machine=name, data=data, static=np.zeros(20))


def _pair(**kw) -> MachinePair:
    fields = {"src": "src", "dst": "dst"}
    fields.update(kw)
    return MachinePair(**fields)


def test_directed_pairs_all_phase_combinations():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 10, 1: 20}})})
    dst = _machine("dst", {"b": _data(**{"4.8GHz": {0: 30, 1: 40}})})
    got = pair_machines(src, dst, _pair())
    assert [(p.src_phase, p.dst_phase) for p in got] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert {(p.src_machine, p.dst_machine) for p in got} == {("src", "dst")}
    assert {p.src_freq_float for p in got} == {4.2}
    assert {p.dst_freq_float for p in got} == {4.8}
    assert all(p.bench_name == "b" for p in got)
    assert got[0].src_rate.shape == (1, 4)


def test_directed_pairs_frequency_cartesian_product():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 10}, "4.8GHz": {0: 10}})})
    dst = _machine("dst", {"b": _data(**{"3.5GHz": {0: 10}, "4.0GHz": {0: 10}})})
    got = pair_machines(src, dst, _pair())
    assert [(p.src_freq_float, p.dst_freq_float) for p in got] == [
        (4.2, 3.5),
        (4.2, 4.0),
        (4.8, 3.5),
        (4.8, 4.0),
    ]


def test_directed_pairs_skip_missing_bench_and_phase():
    src = _machine(
        "src",
        {
            "a": _data(**{"4.2GHz": {0: 10}}),
            "b": _data(**{"4.2GHz": {0: 10}}),
        },
    )
    dst = _machine(
        "dst",
        {
            "a": _data(**{"4.8GHz": {0: 20, 1: 30}}),
            "c": _data(**{"4.8GHz": {0: 1}}),
        },
    )
    got = pair_machines(src, dst, _pair())
    assert [p.bench_name for p in got] == ["a", "a"]
    assert [(p.src_phase, p.dst_phase) for p in got] == [(0, 0), (0, 1)]


def test_directed_pairs_length_mode_uses_instructions():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 100, 1: 500}})})
    dst = _machine("dst", {"b": _data(**{"4.2GHz": {0: 105, 1: 550}})})
    got = pair_machines(src, dst, _pair(phase_match="length", length_tol=0.1))
    assert [(p.src_phase, p.dst_phase) for p in got] == [(0, 0), (1, 1)]


def test_directed_spec_is_registered_shape():
    assert DIRECTED_SPEC.name == "directed"
    assert DIRECTED_SPEC.build is directed_pairs


def test_directed_walks_every_configured_pair_in_order():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 10}})})
    mid = _machine("mid", {"b": _data(**{"4.2GHz": {0: 10}})})
    cfg = PairingCfg(
        pairs=(
            MachinePair("src", "mid"),
            MachinePair("mid", "src"),
            MachinePair("src", "dst"),
        )
    )
    got = directed_pairs(PairingContext({"src": src, "mid": mid, "dst": mid}, cfg))
    assert [(p.src_machine, p.dst_machine) for p in got] == [
        ("src", "mid"),
        ("mid", "src"),
        ("src", "dst"),
    ]


def test_directed_warns_once_per_missing_machine_pair():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 10}})})
    cfg = PairingCfg(pairs=(MachinePair("src", "absent"), MachinePair("src", "src")))
    with pytest.warns(RuntimeWarning, match="absent"):
        got = directed_pairs(PairingContext({"src": src}, cfg))
    assert len(got) == 1


# --- registry ---------------------------------------------------------------


def test_registry_exposes_directed():
    assert get_pairing("directed") is DIRECTED_SPEC
    assert "directed" in PAIRINGS


def test_unknown_mode_names_the_available_rules():
    with pytest.raises(ValueError, match="unknown pairing mode"):
        get_pairing("nope")
    with pytest.raises(ValueError, match="directed"):
        get_pairing("nope")


def test_pair_all_dispatches_to_the_configured_mode(monkeypatch):
    calls = []

    def fake_build(ctx):
        calls.append(ctx.cfg.mode)
        return []

    monkeypatch.setitem(PAIRINGS, "fake", PairingSpec("fake", fake_build))
    src = _machine("src", {})
    assert pair_all({"src": src}, PairingCfg(mode="fake")) == []
    assert calls == ["fake"]


def test_register_pairing_rejects_a_duplicate_name():
    with pytest.raises(ValueError, match="already registered"):
        register_pairing(PairingSpec("directed", lambda ctx: []))


def test_register_pairing_adds_a_new_rule():
    spec = PairingSpec("temporary", lambda ctx: [])
    register_pairing(spec)
    try:
        assert get_pairing("temporary") is spec
    finally:
        PAIRINGS.pop("temporary", None)
