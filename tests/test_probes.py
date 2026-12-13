"""Probe tensor assembly from a machine's probe library."""

from __future__ import annotations

import numpy as np
import pytest

from perf_pred.data.schemas import MachineData, ProbeLibrary, ProgressSeries
from perf_pred.training.probes import probe_bank


def _ps(t: int = 4, c: int = 1, value: float = 1.0) -> ProgressSeries:
    return ProgressSeries(rates=np.full((c, t), value, dtype=np.float32))


def _md(library: ProbeLibrary) -> MachineData:
    return MachineData(
        machine="magi_tp", data={}, static=np.zeros(20), probe_library=library
    )


def test_probe_bank_is_named_and_shaped():
    md = _md(
        ProbeLibrary(
            {
                "b": {
                    "4.2GHz": {1: _ps(t=2, c=2, value=2)},
                    "4.8GHz": {0: _ps(t=2, c=2, value=3)},
                },
                "a": {"1.0GHz": {0: _ps(t=2, c=2, value=1)}},
            }
        )
    )
    names, values = probe_bank(md, ["cycles", "branches"], 2)
    assert names == ("a", "b")
    assert values.shape == (2, 2, 2)
    assert np.allclose(values[0], 1)
    assert np.allclose(values[1], 3)


def test_probe_bank_rejects_wrong_width_or_channels():
    md = _md(ProbeLibrary({"a": {"1.0GHz": {0: _ps(t=3, c=2)}}}))
    with pytest.raises(ValueError, match="width"):
        probe_bank(md, ["cycles", "branches"], 2)
    with pytest.raises(ValueError, match="channels"):
        probe_bank(md, ["cycles"], 3)
