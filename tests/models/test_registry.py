"""Model registry: both families build, forward and own static buffers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from perf_pred.data.schemas import ProbeLibrary, ProgressSeries
from perf_pred.models.registry import MODELS, get_model
from perf_pred.models.variants import CNN_VARIANTS, VARIANTS

C = 6


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        tokens=32,
        patch=4,
        d_model=16,
        n_heads=2,
        n_layers=1,
        dropout=0.0,
        stem_channels=8,
        probe_hidden=8,
        window=0,
    )


def _batch(l: int = 4, t: int = 32) -> SimpleNamespace:
    b = 2
    dst_probe = torch.rand(b, l, C, 8)
    return SimpleNamespace(
        x=torch.randn(b, C, t),
        gr=torch.rand(b, C, t),
        src_static=torch.randn(b, 20),
        dst_static=torch.randn(b, 20),
        src_probe=torch.rand(b, l, C, 8),
        dst_probe=dst_probe,
        pairs=[
            SimpleNamespace(src_freq_float=2.0, dst_freq_float=3.0) for _ in range(b)
        ],
        dst_libraries=tuple(
            ProbeLibrary(
                {
                    f"p{i}": {"3.0GHz": {0: ProgressSeries(row.numpy())}}
                    for i, row in enumerate(bank)
                }
            )
            for bank in dst_probe
        ),
    )


def test_models_are_registered():
    assert set(MODELS) == {
        "transformer",
        "cnn-film",
        "resnet-film",
        "resnet_sep",
        "gaussian_cvae",
    }
    assert MODELS["transformer"].allowed_pipelines == frozenset(
        {"staged_cv", "cross_machine", "mixed_pretrain"}
    )
    assert MODELS["cnn-film"].allowed_pipelines == frozenset(
        {"staged_cv", "single_loop"}
    )
    assert MODELS["cnn-film"].trained_variants == ("scratch", "uniform", "ranker")


def test_unknown_model_lists_valid_names():
    try:
        get_model("missing")
    except ValueError as exc:
        assert "unknown model" in str(exc) and "transformer" in str(exc)
    else:
        raise AssertionError("missing model should fail")


def test_both_families_forward_at_several_widths():
    for name, variant in (("transformer", "attn"), ("cnn-film", "ranker")):
        spec = MODELS[name]
        model = spec.build(_cfg(), spec.variants[variant], C)
        for t in (16, 64, 128):
            batch = _batch(t=t)
            pr, _ = spec.forward(model, None, batch, "off")
            assert pr.shape == (2, C, t)


def test_cnn_ranker_builds_aux_and_returns_weights():
    spec = MODELS["cnn-film"]
    variant = CNN_VARIANTS["ranker"]
    model = spec.build(_cfg(), variant, C)
    aux = spec.build_aux(_cfg(), variant, 8, C)
    assert aux is not None
    pr, signal = spec.forward(model, aux, _batch(l=4), "ranker")
    assert pr.shape == (2, C, 32)
    assert signal.shape == (2, 8)


def test_cnn_ranker_aux_loss_is_uniform_cross_entropy():
    spec = MODELS["cnn-film"]
    uniform = torch.full((2, 8), 1.0 / 8)
    loss = spec.aux_loss(None, _batch(), uniform, "ranker")
    expected = -(torch.full((2, 8), 1.0 / 8) * torch.log(uniform + 1e-8)).sum(-1).mean()
    assert torch.allclose(loss, expected)


def test_scratch_has_no_aux():
    spec = MODELS["cnn-film"]
    assert spec.build_aux(_cfg(), CNN_VARIANTS["scratch"], 4, C) is None


def test_attach_static_sets_the_model_buffer():
    spec = MODELS["transformer"]
    model = spec.build(_cfg(), VARIANTS["scratch"], C)
    mean, std = torch.full((20,), 2.0), torch.full((20,), 3.0)
    spec.attach_static(model, (mean, std))
    assert torch.allclose(model.static_norm.mean, mean)
    assert torch.allclose(model.static_norm.std, std)


def test_empty_probe_bank_degrades_to_no_probe_path():
    for name, variant in (
        ("transformer", "attn"),
        ("cnn-film", "ranker"),
        ("resnet-film", "ranker"),
    ):
        spec = MODELS[name]
        model = spec.build(_cfg(), spec.variants[variant], C)
        aux = spec.build_aux(_cfg(), spec.variants[variant], 0, C)
        batch = _batch(l=0)
        pr, signal = spec.forward(model, aux, batch, spec.variants[variant].probes)
        assert pr.shape == (2, C, 32)
        assert signal is None


def test_resnet_ranker_scores_target_probes_per_bin_and_receives_gradients():
    spec = get_model("resnet-film")
    variant = spec.variants["ranker"]
    model = spec.build(_cfg(), variant, C)
    aux = spec.build_aux(_cfg(), variant, 8, C)
    batch = _batch(t=35)
    pred, weights = spec.forward(model, aux, batch, variant.probes)
    assert torch.equal(pred, batch.x)
    assert weights.shape == (2, 35, 4)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 35))

    # The zero-initialized head blocks backbone gradients on the first step.
    with torch.no_grad():
        model.rate_head.weight.fill_(0.1)
    pred, _ = spec.forward(model, aux, batch, variant.probes)
    pred.square().mean().backward()
    assert aux.attention.q.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "mode,channels", [("raw", 3), ("normalized", 2), ("concat", 5), ("linear", 3)]
)
def test_resnet_ranker_input_modes(mode, channels):
    spec = get_model("resnet-film")
    cfg = SimpleNamespace(ranker_input_mode=mode)
    ranker = spec.build_aux(
        cfg,
        spec.variants["ranker"],
        0,
        3,
        channel_names=("cycles", "branches", "dtlb_load_misses"),
    )
    rates = torch.tensor(
        [[[[10.0], [2.0], [4.0]], [[11.0], [4.0], [8.0]], [[12.0], [7.0], [14.0]]]]
    )
    actual = ranker._encoder_input(rates, [2, 1])
    centered = rates[:, :, 1:] - torch.tensor([[[[5.0], [10.0]]]])
    expected = {
        "raw": rates,
        "normalized": centered,
        "concat": torch.cat([rates, centered], dim=2),
        "linear": rates,
    }
    assert ranker.encoder.c1.in_channels == channels
    torch.testing.assert_close(actual, expected[mode])
    assert ranker.encoder(actual).shape == (1, 3, 32)


def test_resnet_cosine_loss_uses_same_frequency_tokens():
    spec = get_model("resnet-film")
    cfg = SimpleNamespace(ranker_aux_loss=True, ranker_cosine_margin=0.2)
    aux = spec.build_aux(cfg, spec.variants["ranker"], 0, C)
    tokens = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 0.0]], requires_grad=True)
    signal = [(tokens, torch.tensor([3.0, 3.0, 4.0]))]
    loss = spec.aux_loss(aux, None, signal, "ranker")
    torch.testing.assert_close(loss, (tokens.new_tensor(0.5).sqrt() - 0.2).square())
    loss.backward()
    assert tokens.grad[:2].abs().sum() > 0
    assert tokens.grad[2].abs().sum() == 0
    assert spec.aux_loss(aux, None, signal, "uniform") is None
    assert spec.aux_loss(aux, None, [], "ranker") is None
    aux.use_aux_loss = False
    assert spec.aux_loss(aux, None, signal, "ranker") is None


def test_separated_resnet_preserves_mass_and_trains_on_silent_channels():
    spec = get_model("resnet_sep")
    model = spec.build(_cfg(), spec.variants["scratch"], C)
    batch = _batch()
    batch.x = batch.x.abs()
    batch.x[:, 0] = 0
    batch.gr[:, 1] = 0
    logged, _ = spec.forward(model, None, batch, "off")
    expected = batch.x.expm1().mean(-1).clamp_min(1e-8)
    torch.testing.assert_close(logged.expm1().mean(-1), expected)
    with torch.no_grad():
        model.rate_head.weight.normal_()
    reshaped, _ = spec.forward(model, None, batch, "off")
    torch.testing.assert_close(reshaped.expm1().mean(-1), expected)
    loss = spec.prediction_loss(reshaped, batch.gr, 0.1)
    loss.backward()
    for head in (model.amplitude[-1], model.rate_head):
        assert torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum() > 0


def test_separated_loss_matches_samplewise_reconstruction_rmse():
    spec = get_model("resnet_sep")
    target = torch.tensor([[[1.0, 0.0], [0.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]])
    # Flipping time preserves all amplitudes. One sample remains exactly correct.
    logged = target.flip(-1).log1p().requires_grad_()
    loss = spec.prediction_loss(logged, target, 0.0)
    expected = (logged.detach() - target.log1p()).square().mean((1, 2)).sqrt().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logged.grad[0].abs().sum() > 0
    torch.testing.assert_close(logged.grad[1], torch.zeros_like(logged.grad[1]))


def test_cvae_inference_uses_only_source_and_samples_positive_variance():
    spec = get_model("gaussian_cvae")
    model = spec.build(_cfg(), spec.variants["ranker"], C)
    batch = _batch()
    batch.x = batch.x.abs()
    batch.x[:, 0] = 0.0
    batch.gr[:, 0] = 0.0
    aux = spec.build_aux(_cfg(), spec.variants["ranker"], 4, C)
    loss, _ = spec.batch_objective(model, aux, batch, "ranker", 0.1)
    loss.backward()
    for layer in (
        model.posterior[-1],
        model.prior,
        model.dispersion,
        model.amplify[-1],
        model.loading,
    ):
        assert (
            torch.isfinite(layer.weight.grad).all()
            and layer.weight.grad.abs().sum() > 0
        )
    model.eval()
    curve, _, _, _ = model.distribution(batch, aux, "ranker")
    mean, var = curve.moments()
    assert (var > 0).all() and torch.isfinite(var).all()
    assert curve.sample().shape == batch.x.shape
    del batch.gr
    pred, _ = spec.forward(model, aux, batch, "ranker")
    torch.testing.assert_close(pred, mean.clamp_min(0).log1p())


def test_gaussian_phases_freeze_shape_and_ranker_during_amplification():
    spec = get_model("gaussian_cvae")
    model = spec.build(_cfg(), spec.variants["ranker"], C)
    aux = spec.build_aux(_cfg(), spec.variants["ranker"], 0, C)
    phases = spec.fit_phases(model, aux, 5, SimpleNamespace(shape_fraction=0.4))
    assert next(phases) == ("shape", 2)
    assert (
        not model.amplify[-1].weight.requires_grad and model.prior.weight.requires_grad
    )
    assert next(phases) == ("amplitude", 3)
    assert (
        model.amplify[-1].weight.requires_grad and not model.prior.weight.requires_grad
    )
    assert not any(p.requires_grad for p in aux.parameters())
    assert list(phases) == [] and model.phase == "joint"


def test_affine_sep_initializes_from_training_pairs_and_restores_prior():
    from perf_pred.models.baselines import fit_affine

    spec = get_model("resnet_sep")
    variant = spec.variants["scratch"]
    cfg = SimpleNamespace(skip_prior="affine")
    model = spec.build(cfg, variant, C)
    batch = _batch()
    source = torch.linspace(0, 0.5, 32).expand(2, C, -1).clone()
    target = source.square() * torch.arange(1, C + 1)[None, :, None]
    train = [
        SimpleNamespace(src_rate=x.numpy(), dst_rate=y.numpy())
        for x, y in zip(source, target)
    ]
    spec.initialize_prior(model, train)
    independent = fit_affine(train)
    source[0, 0] = 0
    batch.x = source.log1p()
    expected = torch.stack(
        [
            torch.from_numpy(
                independent.predict(SimpleNamespace(src_rate=x.numpy())).rates
            )
            for x in source
        ]
    ).float()
    logged, _ = spec.forward(model, None, batch, "off")
    torch.testing.assert_close(logged.expm1(), expected, rtol=2e-5, atol=3e-8)
    spec.prediction_loss(logged, batch.gr, 0.1).backward()
    for head in (model.rate_head, model.amplitude[-1]):
        assert (
            torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0
        )
    restored = spec.build(cfg, variant, C)
    restored.load_state_dict(model.state_dict())
    spec.initialize_prior(restored, [])  # Subsequent stages keep the fitted prior.
    torch.testing.assert_close(restored.affine_coefs, model.affine_coefs)
    assert "affine_coefs" not in dict(model.named_parameters())
