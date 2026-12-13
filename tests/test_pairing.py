"""Pairing math, phase rules, probe layout and the rule registry."""

from __future__ import annotations

import numpy as np
import pytest

from perf_pred.data.schemas import MachineData, ProbeLibrary, ProgressSeries
from perf_pred.pairing import (
    STATIC_FEATURES,
    CondStats,
    cond_pair,
    fit_cond_stats,
    phase_combinations,
    probe_bank,
)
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


def _md(machine: str, static: np.ndarray | None = None) -> MachineData:
    return MachineData(
        machine=machine,
        data={},
        static=np.zeros(20) if static is None else static,
        probe_library=ProbeLibrary(),
    )


def test_static_features_is_the_full_feature_order():
    assert len(STATIC_FEATURES) == 20


def test_cond_is_60_dim_and_encodes_difference():
    stats = fit_cond_stats([np.ones(20), np.zeros(20)])
    c = cond_pair(np.ones(20), np.zeros(20), stats)
    assert c.shape == (60,)
    assert np.allclose(c[:20], 1.0)
    assert np.allclose(c[40:], -2.0)


def test_cond_requires_20_dim_vectors():
    stats = fit_cond_stats([np.ones(20)])
    with pytest.raises(ValueError, match="shape"):
        cond_pair(np.ones(16), np.ones(20), stats)
    with pytest.raises(ValueError, match="20"):
        fit_cond_stats([np.ones(16)])


def test_zero_std_is_floored():
    stats = fit_cond_stats([np.ones(20), np.ones(20)])
    assert np.all(stats.std > 0)
    assert np.allclose(stats.mean, 1.0)


def test_fit_cond_stats_needs_a_vector():
    with pytest.raises(ValueError, match="at least one"):
        fit_cond_stats([])


def _phases(**instructions: float) -> dict[int, ProgressSeries]:
    return {
        int(phase.removeprefix("p")): _ps(instructions=value)
        for phase, value in instructions.items()
    }


def test_all_phases_cross_product_is_ordered():
    got = phase_combinations(_phases(p1=100, p0=100), _phases(p0=100, p1=100), "all", 0.1)
    assert got == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_length_keeps_close_totals_and_drops_far_ones():
    src = _phases(p0=100)
    dst = _phases(p0=105)
    assert phase_combinations(src, dst, "length", 0.1) == [(0, 0)]
    assert phase_combinations(src, _phases(p0=130), "length", 0.1) == []


def test_length_keeps_both_directions():
    assert phase_combinations(_phases(p0=105), _phases(p0=100), "length", 0.1) == [
        (0, 0)
    ]


def test_length_skips_unknown_instruction_totals():
    src = _phases(p0=0)
    assert phase_combinations(src, _phases(p0=10), "length", 1.0) == []


def test_unknown_phase_mode_names_the_field():
    with pytest.raises(ValueError, match="phase_match"):
        phase_combinations(_phases(p0=1), _phases(p0=1), "closest", 0.1)


def test_probe_bank_is_named_and_shaped():
    md = MachineData(
        machine="magi_tp",
        data={},
        static=np.zeros(20),
        probe_library=ProbeLibrary(
            {
                "b": {
                    "4.2GHz": {1: _ps(t=2, c=2, value=2)},
                    "4.8GHz": {0: _ps(t=2, c=2, value=3)},
                },
                "a": {"1.0GHz": {0: _ps(t=2, c=2, value=1)}},
            }
        ),
    )
    names, values = probe_bank(md, ["cycles", "branches"], 2)
    assert names == ("a", "b")
    assert values.shape == (2, 2, 2)
    assert np.allclose(values[0], 1)
    assert np.allclose(values[1], 3)


def test_probe_bank_rejects_wrong_width_or_channels():
    md = MachineData(
        machine="magi_tp",
        data={},
        static=np.zeros(20),
        probe_library=ProbeLibrary({"a": {"1.0GHz": {0: _ps(t=3, c=2)}}}),
    )
    with pytest.raises(ValueError, match="width"):
        probe_bank(md, ["cycles", "branches"], 2)
    with pytest.raises(ValueError, match="channels"):
        probe_bank(md, ["cycles"], 3)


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
    stats = fit_cond_stats([src.static, dst.static])
    got = pair_machines(src, dst, _pair(), stats)
    assert [(p.src_phase, p.dst_phase) for p in got] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert {p.src_freq for p in got} == {"4.2GHz"}
    assert {p.dst_freq for p in got} == {"4.8GHz"}
    assert all(p.cond.shape == (60,) for p in got)
    assert got[0].role == "0->0"


def test_directed_pairs_frequency_cartesian_product():
    src = _machine(
        "src", {"b": _data(**{"4.2GHz": {0: 10}, "4.8GHz": {0: 10}})}
    )
    dst = _machine(
        "dst", {"b": _data(**{"3.5GHz": {0: 10}, "4.0GHz": {0: 10}})}
    )
    stats = fit_cond_stats([src.static, dst.static])
    got = pair_machines(src, dst, _pair(), stats)
    assert [(p.src_freq, p.dst_freq) for p in got] == [
        ("4.2GHz", "3.5GHz"),
        ("4.2GHz", "4.0GHz"),
        ("4.8GHz", "3.5GHz"),
        ("4.8GHz", "4.0GHz"),
    ]


def test_directed_pairs_skip_missing_bench_and_phase():
    src = _machine("src", {"a": _data(**{"4.2GHz": {0: 10}}), "b": _data(**{"4.2GHz": {0: 10}})})
    dst = _machine("dst", {"a": _data(**{"4.8GHz": {0: 20, 1: 30}}), "c": _data(**{"4.8GHz": {0: 1}})})
    stats = fit_cond_stats([src.static, dst.static])
    got = pair_machines(src, dst, _pair(), stats)
    assert [p.benchmark for p in got] == ["a", "a"]
    assert [(p.src_phase, p.dst_phase) for p in got] == [(0, 0), (0, 1)]


def test_directed_pairs_length_mode_uses_instructions():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 100, 1: 500}})})
    dst = _machine("dst", {"b": _data(**{"4.2GHz": {0: 105, 1: 550}})})
    stats = fit_cond_stats([src.static, dst.static])
    got = pair_machines(src, dst, _pair(phase_match="length", length_tol=0.1), stats)
    assert [(p.src_phase, p.dst_phase) for p in got] == [(0, 0), (1, 1)]


def test_directed_spec_is_registered_shape():
    assert DIRECTED_SPEC.name == "directed"
    assert DIRECTED_SPEC.build is directed_pairs


def test_directed_walks_every_configured_pair_in_order():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 10}})})
    mid = _machine("mid", {"b": _data(**{"4.2GHz": {0: 10}})})
    machines = {"src": src, "mid": mid, "dst": mid}
    cfg = PairingCfg(
        pairs=(
            MachinePair("src", "mid"),
            MachinePair("mid", "src"),
            MachinePair("src", "dst"),
        )
    )
    ctx = PairingContext(machines, cfg, fit_cond_stats([src.static, mid.static]))
    got = directed_pairs(ctx)
    assert [(p.src_freq, p.dst_freq) for p in got] == [
        ("4.2GHz", "4.2GHz"),
        ("4.2GHz", "4.2GHz"),
        ("4.2GHz", "4.2GHz"),
    ]


def test_directed_warns_once_per_missing_machine_pair():
    src = _machine("src", {"b": _data(**{"4.2GHz": {0: 10}})})
    cfg = PairingCfg(
        pairs=(MachinePair("src", "absent"), MachinePair("src", "src"))
    )
    ctx = PairingContext({"src": src}, cfg, fit_cond_stats([src.static]))
    with pytest.warns(RuntimeWarning, match="absent"):
        got = directed_pairs(ctx)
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
    cfg = PairingCfg(mode="fake")
    got = pair_all({"src": src}, cfg, fit_cond_stats([src.static]))
    assert got == [] and calls == ["fake"]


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

