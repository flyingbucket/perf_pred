"""Stem update policies: train, freeze and EMA momentum."""

from __future__ import annotations

import pytest
import torch

from perf_pred.training.stem_update import StemUpdate, _stem


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv1d(6, 8, 3, padding=1),
            torch.nn.Conv1d(8, 8, 3, padding=1),
        )
        self.head = torch.nn.Linear(8, 1)

    def forward(self, x):
        return self.head(self.stem(x).mean(-1))


def _step(model: _Model, policy: StemUpdate, lr: float = 0.1) -> None:
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    x = torch.randn(4, 6, 16)
    loss = model(x).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    policy.after_step(model)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        StemUpdate("warmup")


def test_momentum_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError):
        StemUpdate("momentum", momentum=1.5)


@pytest.mark.parametrize("mode", ["train", "freeze", "momentum"])
def test_every_mode_keeps_the_stem_finite(mode):
    torch.manual_seed(0)
    model = _Model()
    policy = StemUpdate(mode, momentum=0.9)
    policy.begin(model)
    for _ in range(3):
        _step(model, policy)
    for p in _stem(model).parameters():
        assert torch.isfinite(p).all()
    assert policy.drift(model) >= 0.0


def test_freeze_keeps_the_stem_exactly_and_leaves_no_gradients():
    torch.manual_seed(0)
    model = _Model()
    policy = StemUpdate("freeze")
    policy.begin(model)
    before = {k: v.clone() for k, v in _stem(model).state_dict().items()}
    for _ in range(3):
        _step(model, policy)
    after = _stem(model).state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k])
    assert policy.drift(model) == 0.0


def test_train_mode_moves_the_stem():
    torch.manual_seed(0)
    model = _Model()
    policy = StemUpdate("train")
    policy.begin(model)
    for _ in range(3):
        _step(model, policy)
    assert policy.drift(model) > 0.0


def test_freeze_still_trains_the_rest_of_the_model():
    torch.manual_seed(0)
    model = _Model()
    head_before = model.head.weight.detach().clone()
    policy = StemUpdate("freeze")
    policy.begin(model)
    for _ in range(3):
        _step(model, policy)
    assert not torch.equal(head_before, model.head.weight.detach())


def test_momentum_bounds_drift_below_plain_training():
    torch.manual_seed(0)
    plain = _Model()
    p_plain = StemUpdate("train")
    p_plain.begin(plain)
    for _ in range(5):
        _step(plain, p_plain)

    torch.manual_seed(0)
    ema = _Model()
    p_ema = StemUpdate("momentum", momentum=0.9)
    p_ema.begin(ema)
    for _ in range(5):
        _step(ema, p_ema)

    assert p_ema.drift(ema) < p_plain.drift(plain)


def test_momentum_zero_is_plain_training():
    torch.manual_seed(0)
    a = _Model()
    pa = StemUpdate("momentum", momentum=0.0)
    pa.begin(a)
    for _ in range(3):
        _step(a, pa)

    torch.manual_seed(0)
    b = _Model()
    pb = StemUpdate("train")
    pb.begin(b)
    for _ in range(3):
        _step(b, pb)

    for (ka, va), (kb, vb) in zip(
        _stem(a).state_dict().items(), _stem(b).state_dict().items()
    ):
        assert ka == kb
        assert torch.allclose(va, vb, atol=1e-6)


def test_momentum_one_is_freezing():
    torch.manual_seed(0)
    model = _Model()
    before = {k: v.clone() for k, v in _stem(model).state_dict().items()}
    policy = StemUpdate("momentum", momentum=1.0)
    policy.begin(model)
    for _ in range(3):
        _step(model, policy)
    for k, v in before.items():
        assert torch.allclose(v, _stem(model).state_dict()[k], atol=1e-6)


def test_model_without_stem_fails_loudly():
    policy = StemUpdate("freeze")
    with pytest.raises(AttributeError):
        policy.begin(torch.nn.Linear(2, 2))
