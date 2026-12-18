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


@pytest.mark.parametrize(
    ("criterion", "best_weight", "epochs_run"),
    (("val_loss", 1, 2), ("val_macro_nrmse", 2, 3)),
)
def test_selection_restores_monitor_and_stops_after_patience(
    monkeypatch, criterion, best_weight, epochs_run
):
    model, aux = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    history = []
    env = SimpleNamespace(
        cfg=SimpleNamespace(
            weight_decay=0.0,
            lr=0.01,
            warmup_epochs=0,
            pipeline="test",
            checkpoint_metric=criterion,
        ),
        history=history.append,
    )

    def epoch(*args):
        current = len(history) + 1
        model.weight.data.fill_(current)
        aux.weight.data.fill_(-current)
        return 1.0

    val = object()

    def scores(*args, all_metrics=False):
        idx = len(history)
        loss, nrmse = (
            ((1.0, 2.0, 3.0)[idx], (3.0, 1.0, 2.0)[idx])
            if args[-1] is val
            else (0.5, 0.4)
        )

        return {"loss": loss, "macro_nrmse": nrmse}

    monkeypatch.setattr(runner, "_epoch", epoch)
    monkeypatch.setattr(runner, "_epoch_scores", scores)
    runner._fit_phase(
        env,
        SimpleNamespace(no_decay=lambda *_: []),
        model,
        aux,
        SimpleNamespace(name="m"),
        [],
        3,
        0.01,
        "fit",
        "",
        -1,
        object(),
        val,
        1,
    )
    assert len(history) == epochs_run
    assert model.weight.item() == best_weight and aux.weight.item() == -best_weight
    assert history[best_weight - 1]["best_so_far"] is True
