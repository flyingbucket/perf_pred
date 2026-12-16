from types import SimpleNamespace

import pytest
import torch

from perf_pred.training import runner


def test_epoch_weights_partial_batch_and_reads_one_scalar(monkeypatch):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    env = SimpleNamespace(device=torch.device("cpu"))
    batches = [
        SimpleNamespace(pairs=[None] * size, loss=value)
        for size, value in ((4, 2.0), (1, 8.0))
    ]
    for batch in batches:
        batch.to = lambda device, batch=batch: batch

    def loss(env, spec, model, aux, variant, batch):
        return model.weight.sum() * 0 + batch.loss

    reads = []
    original_float = torch.Tensor.__float__

    def track_float(tensor):
        reads.append(tensor.requires_grad)
        return original_float(tensor)

    monkeypatch.setattr(runner, "_loss", loss)
    monkeypatch.setattr(torch.Tensor, "__float__", track_float)
    average = runner._epoch(env, None, model, None, None, batches, optimizer)

    assert average == pytest.approx((4 * 2 + 8) / 5)
    assert reads == [False]
