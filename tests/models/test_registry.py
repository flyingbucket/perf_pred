"""Model registry: both families build, forward and own static buffers."""

from __future__ import annotations

from types import SimpleNamespace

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
    assert set(MODELS) == {"transformer", "cnn-film", "resnet-film"}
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
