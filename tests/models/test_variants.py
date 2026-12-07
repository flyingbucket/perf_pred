"""Model registry: five reported variants, ranker is the main model."""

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
        "ranker",
        "pure-uniform",
    }
    assert MAIN_VARIANT == "ranker"
    assert set(BASELINES) == {"identity", "affine"}
    assert TRAINED_VARIANTS == ("scratch", "uniform", "ranker")


def test_ranker_is_the_only_probe_ranker_variant():
    probe_modes = {name: v.probes for name, v in VARIANTS.items()}
    assert [n for n, m in probe_modes.items() if m == "ranker"] == [MAIN_VARIANT]
    assert VARIANTS["scratch"].probes == "off"
    assert VARIANTS["uniform"].probes == "uniform"


def test_variants_are_immutable():
    v = VARIANTS["ranker"]
    try:
        v.name = "mutated"  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("Variant should be frozen")
