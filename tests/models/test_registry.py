"""Model registry: both families build, forward and round-trip checkpoints."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from perf_pred.data.channels import CHANNELS

from perf_pred.models.registry import MODELS, get_model
from perf_pred.models.variants import CNN_VARIANTS, VARIANTS


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        tokens=256,
        patch=4,
        d_model=48,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
        stem_channels=32,
        probe_hidden=24,
        window=0,
    )


def test_both_models_are_registered():
    assert set(MODELS) == {"transformer", "cnn-film"}
    assert MODELS["transformer"].allowed_pipelines == frozenset(
        {"staged_cv", "cross_machine", "mixed_pretrain"}
    )
    assert MODELS["cnn-film"].allowed_pipelines == frozenset(
        {"staged_cv", "single_loop"}
    )
    assert MODELS["cnn-film"].default_pipeline == "staged_cv"
    assert MODELS["cnn-film"].trained_variants == ("scratch", "uniform", "ranker")


def test_unknown_model_lists_valid_names():
    try:
        get_model("missing")
    except ValueError as exc:
        assert "unknown model" in str(exc) and "transformer" in str(exc)
    else:
        raise AssertionError("missing model should fail")


def test_transformer_forward_follows_width():
    spec = MODELS["transformer"]
    model = spec.build(_cfg(), VARIANTS["attn"])
    for t in (32, 128, 256):
        batch = {"x": torch.randn(2, len(CHANNELS), t), "cond": torch.randn(2, 40)}
        pr, signal = spec.forward(model, None, batch, "off")
        assert pr.shape == (2, 6, t)
        assert signal is None


def test_cnn_forward_follows_width():
    spec = MODELS["cnn-film"]
    model = spec.build(_cfg(), CNN_VARIANTS["scratch"])
    for t in (32, 128, 256):
        batch = {"x": torch.randn(2, len(CHANNELS), t), "cond": torch.randn(2, 40)}
        pr, signal = spec.forward(model, None, batch, "off")
        assert pr.shape == (2, 6, t)
        assert signal is None


def test_cnn_ranker_variant_builds_aux_and_returns_weights():
    spec = MODELS["cnn-film"]
    variant = CNN_VARIANTS["ranker"]
    model = spec.build(_cfg(), variant)
    aux = spec.build_aux(_cfg(), variant, 4)
    assert aux is not None
    batch = {
        "x": torch.randn(2, len(CHANNELS), 128),
        "cond": torch.randn(2, 40),
        "probes": torch.rand(4, len(CHANNELS), 32),
    }
    pr, signal = spec.forward(model, aux, batch, "ranker")
    assert pr.shape == (2, 6, 128)
    assert signal.shape == (2, 4)


def test_cnn_scratch_has_no_aux():
    spec = MODELS["cnn-film"]
    assert spec.build_aux(_cfg(), CNN_VARIANTS["scratch"], 4) is None


def test_checkpoint_round_trip_for_both_models():
    for name, variant_name in (
        ("transformer", "attn"),
        ("cnn-film", "ranker"),
    ):
        spec = MODELS[name]
        variant = spec.variants[variant_name]
        model = spec.build(_cfg(), variant)
        aux = spec.build_aux(_cfg(), variant, 4)
        state = spec.checkpoint(model, aux)
        loaded, loaded_aux = spec.load(_cfg(), variant, 4, state)
        for key, value in model.state_dict().items():
            assert torch.equal(value, loaded.state_dict()[key])
        if aux is not None:
            assert loaded_aux is not None
