"""Device placement: tensor math on the accelerator, checkpoints on the host."""

from __future__ import annotations

import pytest
import torch

from perf_pred.training.device import (
    batch_to,
    configure_threads,
    cpu_state,
    model_device,
    resolve,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def test_cpu_is_always_available():
    assert resolve("cpu") == torch.device("cpu")


def test_unknown_device_is_a_typo_not_a_fallback():
    with pytest.raises(ValueError, match="unknown device"):
        resolve("gpu")


def test_missing_cuda_fails_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve("cuda")


def test_cuda_index_beyond_the_device_count_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="only 2 CUDA device"):
        resolve("cuda:2")


def test_configure_threads_sets_the_intra_op_count():
    before = torch.get_num_threads()
    try:
        configure_threads(2)
        assert torch.get_num_threads() == 2
        with pytest.raises(ValueError):
            configure_threads(0)
    finally:
        torch.set_num_threads(before)


def test_batch_to_cpu_keeps_values():
    batch = {"x": torch.ones(2, 3), "cond": torch.zeros(2, 4)}
    out = batch_to(batch, torch.device("cpu"))
    assert set(out) == set(batch)
    for key, value in out.items():
        assert value.device.type == "cpu"
        assert torch.equal(value, batch[key])


def test_model_device_follows_parameters():
    model = torch.nn.Linear(2, 2)
    assert model_device(model) == torch.device("cpu")


def test_cpu_state_detaches_and_recurses():
    state = {
        "model": {"w": torch.ones(2, requires_grad=True)},
        "aux": None,
        "extra": [torch.zeros(1)],
    }
    out = cpu_state(state)
    assert out["model"]["w"].device.type == "cpu"
    assert not out["model"]["w"].requires_grad
    assert out["aux"] is None
    assert out["extra"][0].device.type == "cpu"


def test_checkpoint_written_from_a_device_state_loads_on_cpu(tmp_path):
    from perf_pred.models.registry import get_model
    from perf_pred.training.run_config import RunCfg

    spec = get_model("transformer")
    cfg = RunCfg(model="transformer", slug="s", device="cpu", cond_dim=48)
    model = spec.build(cfg, spec.variants["scratch"])
    path = tmp_path / "ckpt.pt"
    torch.save(cpu_state(spec.checkpoint(model, None)), path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    for value in state["model"].values():
        assert value.device.type == "cpu"
    reloaded, aux = spec.load(cfg, spec.variants["scratch"], 0, state)
    assert aux is None
    assert torch.equal(
        reloaded.out.weight.detach(), model.out.weight.detach()
    )


@CUDA
def test_cuda_batch_and_model_agree_on_device():
    model = torch.nn.Linear(2, 2).to("cuda")
    batch = {"x": torch.ones(2, 2)}
    moved = batch_to(batch, model_device(model))
    assert moved["x"].device.type == "cuda"
    assert model(moved["x"]).device.type == "cuda"
    state = cpu_state({"model": model.state_dict()})
    assert all(v.device.type == "cpu" for v in state["model"].values())


@CUDA
def test_cuda_model_train_step_then_cpu_state():
    from perf_pred.models.transformer import ProgressTransformer

    model = ProgressTransformer(cond_dim=48, tokens=8, patch=4, d_model=16,
                                n_heads=2, n_layers=1).to("cuda")
    x = torch.log1p(torch.rand(2, 6, 32, device="cuda"))
    cond = torch.randn(2, 48, device="cuda")
    dr, _ = model(x, cond, mode="off")
    assert dr.device.type == "cuda"
    state = cpu_state(model.state_dict())
    assert all(v.device.type == "cpu" for v in state.values())
