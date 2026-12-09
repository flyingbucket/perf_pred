"""Model registry: five reported variants, probe attention is the main model."""

from perf_pred.models.variants import (
    BASELINES,
    CNN_BASELINES,
    CNN_TRAINED_VARIANTS,
    CNN_VARIANTS,
    MAIN_VARIANT,
    TRAINED_VARIANTS,
    VARIANTS,
)


def test_registry_covers_requested_variants():
    assert set(VARIANTS) == {
        "identity",
        "affine",
        "scratch",
        "uniform",
        "attn",
    }
    assert MAIN_VARIANT == "attn"
    assert set(BASELINES) == {"identity", "affine"}
    assert TRAINED_VARIANTS == ("scratch", "uniform", "attn")


def test_attn_is_the_only_learned_probe_attention_variant():
    probe_modes = {name: v.probes for name, v in VARIANTS.items()}
    assert [n for n, m in probe_modes.items() if m == "attn"] == [MAIN_VARIANT]
    assert VARIANTS["scratch"].probes == "off"
    assert VARIANTS["uniform"].probes == "uniform"


def test_variants_are_immutable():
    v = VARIANTS["attn"]
    try:
        v.name = "mutated"  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("Variant should be frozen")


def test_cnn_registry_keeps_ranker_and_no_attn():
    assert set(CNN_VARIANTS) == {
        "identity",
        "affine",
        "scratch",
        "uniform",
        "ranker",
    }
    assert set(CNN_BASELINES) == {"identity", "affine"}
    assert CNN_TRAINED_VARIANTS == ("scratch", "uniform", "ranker")
    assert "attn" not in CNN_VARIANTS
    assert CNN_VARIANTS["ranker"].probes == "ranker"
    assert CNN_VARIANTS["scratch"].probes == "off"


def test_transformer_and_cnn_variant_tables_are_independent():
    assert VARIANTS is not CNN_VARIANTS
    assert set(VARIANTS) != set(CNN_VARIANTS)
