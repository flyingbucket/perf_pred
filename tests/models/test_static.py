"""Static normalization lives in the model and travels with its buffers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from perf_pred.data.schemas import MachineData
from perf_pred.models.static import (
    STATIC_NORMED_DIM,
    StaticNorm,
    fit_static_stats,
    static_normed,
)


def _machine(name: str, values: list[float]) -> MachineData:
    return MachineData(machine=name, data={}, static=np.asarray(values))


def test_fit_uses_per_feature_mean_and_floored_std():
    machines = {
        "a": _machine("a", [1.0] * 20),
        "b": _machine("b", [3.0] * 20),
    }
    mean, std = fit_static_stats(machines)
    assert mean.shape == (20,) and std.shape == (20,)
    assert torch.allclose(mean, torch.full((20,), 2.0))
    assert torch.allclose(std, torch.full((20,), 1.0))


def test_constant_feature_std_is_floored():
    mean, std = fit_static_stats({"a": _machine("a", [5.0] * 20)})
    assert torch.allclose(mean, torch.full((20,), 5.0))
    assert torch.allclose(std, torch.full((20,), 1e-6))


def test_fit_rejects_no_machines():
    with pytest.raises(ValueError, match="at least one"):
        fit_static_stats({})


def test_normed_is_zsrc_zdst_and_difference():
    src = torch.tensor([[1.0, 2.0]])
    dst = torch.tensor([[3.0, 4.0]])
    mean = torch.tensor([0.0, 0.0])
    std = torch.tensor([1.0, 2.0])
    got = static_normed(src, dst, mean, std)
    assert got.shape == (1, 6)
    a = src / std
    b = dst / std
    assert torch.allclose(got, torch.cat([a, b, b - a], dim=-1))


def test_normed_output_width():
    got = static_normed(
        torch.zeros(4, 20), torch.ones(4, 20), torch.zeros(20), torch.ones(20)
    )
    assert got.shape == (4, STATIC_NORMED_DIM)


def test_buffer_set_stats_is_used_by_forward():
    norm = StaticNorm()
    norm.set_stats(torch.full((20,), 2.0), torch.full((20,), 2.0))
    out = norm(torch.full((1, 20), 4.0), torch.full((1, 20), 0.0))
    assert torch.allclose(out[0, :20], torch.ones(20))
    assert torch.allclose(out[0, 20:40], -torch.ones(20))
