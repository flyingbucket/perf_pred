"""Model registry: five reported variants, probe attention is the main model."""

from perf_pred.models.variants import (
    BASELINES,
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
