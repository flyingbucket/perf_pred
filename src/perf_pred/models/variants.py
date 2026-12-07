"""The model variants compared by the pipeline.

``ranker`` is the main model: a series-encoder ranker over the probe library
conditions the CNN translator. The other names are baselines or ablations:

- ``identity``  source series copied to the target (no parameters)
- ``affine``    per-channel linear fit from source to target
- ``scratch``   CNN trained with no probe conditioning
- ``uniform``   CNN conditioned on a uniform probe mixture
"""

from __future__ import annotations

from dataclasses import dataclass

MAIN_VARIANT = "ranker"


@dataclass(frozen=True)
class Variant:
    name: str
    # probe conditioning used by the CNN
    probes: str = "ranker"  # off | uniform | ranker
    baseline: bool = False

    @property
    def trainable(self) -> bool:
        return not self.baseline


VARIANTS: dict[str, Variant] = {
    "identity": Variant("identity", probes="off", baseline=True),
    "affine": Variant("affine", probes="off", baseline=True),
    "scratch": Variant("scratch", probes="off"),
    "uniform": Variant("uniform", probes="uniform"),
    "ranker": Variant(MAIN_VARIANT, probes="ranker"),
}

BASELINES = tuple(v.name for v in VARIANTS.values() if v.baseline)
TRAINED_VARIANTS = ("scratch", "uniform", "ranker")
