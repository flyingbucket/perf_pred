import csv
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
    monkeypatch, tmp_path, criterion, best_weight, epochs_run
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
        checkpoint_dir=tmp_path,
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
    extra = runner._fit_phase(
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
    directory = tmp_path / "validation/test/m/fit"
    for epoch in (1, 2):
        state = torch.load(directory / f"epoch-{epoch}.pt", weights_only=True)
        assert state["epoch_1based"] == epoch
        assert state["model"]["weight"].item() == epoch
        assert state["aux"]["weight"].item() == -epoch
    assert extra == (directory / "epoch-2.pt" if criterion == "val_loss" else None)


def test_metric_minima_share_snapshots_and_retire_superseded_epochs(tmp_path):
    from perf_pred.training.checkpoints import ValidationCheckpoints

    archive = ValidationCheckpoints(tmp_path)
    model = torch.nn.Linear(1, 1)
    for epoch, (a, b) in enumerate([(3, 4), (2, 4), (2, 1)], 1):
        archive.update(epoch, {"a": a, "b": b, "silent": float("nan")}, model, None)
    with (tmp_path / "minima.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["metric"], r["epoch_1based"]) for r in rows] == [("a", "2"), ("b", "3")]
    assert {p.name for p in tmp_path.glob("*.pt")} == {"epoch-2.pt", "epoch-3.pt"}
    archive.update(4, {"a": 0, "b": 0}, model, None)
    assert archive.path("a") == archive.path("b")
    assert list(tmp_path.glob("*.pt")) == [archive.path("a")]


def test_channel_amplification_decodes_in_linear_units():
    factors = torch.tensor([[1.0], [1e5]])
    rates = torch.tensor([[0.0, 0.4, 0.01], [1e-12, 2e-6, 0.0]])
    decoded = runner.physical_log_rates((rates * factors).log1p(), factors)
    torch.testing.assert_close(decoded.expm1(), rates, atol=1e-18, rtol=2e-6)
    z = torch.tensor([[-100.0, 100.0], [-100.0, 100.0]])
    decoded = runner.physical_log_rates(z, factors)
    assert decoded.isfinite().all()
    torch.testing.assert_close(decoded[0], z[0])
    torch.testing.assert_close(
        decoded[1].double(), (z[1].double().expm1() / 1e5).log1p(), check_dtype=False
    )


def test_scaled_ranker_backpropagates_amplified_loss_and_monitors_physical_loss():
    device = torch.device("cpu")
    factor = 100_000.0
    target = torch.tensor([[[2e-7, 3e-7, 5e-7]]])
    batch = SimpleNamespace(gr=target * factor, pairs=[None])
    batch.to = lambda device: batch
    logged = torch.nn.Parameter((target * factor * 2).log1p())
    model = torch.nn.ParameterList([logged])
    spec = SimpleNamespace(
        name="resnet-film",
        batch_objective=None,
        prediction_loss=None,
        training_forward=None,
        forward=lambda model, *args: (model[0], None),
        aux_loss=lambda *args: None,
    )
    env = SimpleNamespace(
        cfg=SimpleNamespace(lam=0.1), device=device, channel_scales=(factor,)
    )
    variant = SimpleNamespace(probes="ranker")
    expected = runner.demo_loss(logged, target * factor, env.cfg.lam)[0]
    (expected_gradient,) = torch.autograd.grad(expected, logged)
    runner._epoch(
        env,
        spec,
        model,
        None,
        variant,
        [batch],
        torch.optim.SGD(model.parameters(), lr=0),
    )
    torch.testing.assert_close(logged.grad, expected_gradient)
    physical = runner.physical_log_rates(logged.detach(), torch.tensor([[factor]]))
    expected_monitor = runner.demo_loss(physical, target, env.cfg.lam)[0].item()
    monitor = runner._epoch_scores(env, spec, model, None, variant, [batch])
    assert monitor["loss"] == pytest.approx(expected_monitor, abs=1e-12)
    assert expected.item() > expected_monitor + 1e-6
