"""The model variants compared by the pipeline.

``attn`` is the main model: a transformer translator whose probe
cross-attention is trained by the translation loss alone.  The other names are
baselines or ablations:

- ``identity``  source series copied to the target (no parameters)
- ``affine``    per-channel linear fit from source to target
- ``scratch``   transformer trained with no probe path
- ``uniform``   transformer conditioned on a uniform probe mixture
"""

from __future__ import annotations

from dataclasses import dataclass

MAIN_VARIANT = "attn"


@dataclass(frozen=True)
class Variant:
    name: str
    # probe path used by the translator
    probes: str = "attn"  # off | uniform | attn
    baseline: bool = False

    @property
    def trainable(self) -> bool:
        return not self.baseline


VARIANTS: dict[str, Variant] = {
    "identity": Variant("identity", probes="off", baseline=True),
    "affine": Variant("affine", probes="off", baseline=True),
    "scratch": Variant("scratch", probes="off"),
    "uniform": Variant("uniform", probes="uniform"),
    "attn": Variant(MAIN_VARIANT, probes="attn"),
}

BASELINES = tuple(v.name for v in VARIANTS.values() if v.baseline)
TRAINED_VARIANTS = ("scratch", "uniform", "attn")

# cnn-film keeps its own probe conditioning path; the transformer's ``attn``
# variant must not leak into a cnn run.
CNN_VARIANTS: dict[str, Variant] = {
    "identity": Variant("identity", probes="off", baseline=True),
    "affine": Variant("affine", probes="off", baseline=True),
    "scratch": Variant("scratch", probes="off"),
    "uniform": Variant("uniform", probes="uniform"),
    "ranker": Variant("ranker", probes="ranker"),
}
CNN_BASELINES = tuple(v.name for v in CNN_VARIANTS.values() if v.baseline)
CNN_TRAINED_VARIANTS = ("scratch", "uniform", "ranker")
