"""The model variants compared by the pipeline.

``ranker`` is the main model: a signature-driven ranker over the probe library
conditions the CNN translator. The other names are baselines or ablations:

- ``identity``  source series copied to the target (no parameters)
- ``affine``    per-channel linear fit from source to target
- ``scratch``   CNN trained on big pairs only, no probes
- ``uniform``   CNN pretrained on hybrids, uniform probe mixture
- ``pure-uniform``  same, pretrained on pure micro runs (optional ablation)
"""

from __future__ import annotations

from dataclasses import dataclass

MAIN_VARIANT = "ranker"


@dataclass(frozen=True)
class Variant:
    name: str
    # how the CNN is initialised before big-program finetuning
    init: str = "stage1"  # none | stage1 | pure
    # probe conditioning used by the CNN
    probes: str = "ranker"  # off | uniform | ranker
    baseline: bool = False

    @property
    def trainable(self) -> bool:
        return not self.baseline


VARIANTS: dict[str, Variant] = {
    "identity": Variant("identity", init="none", probes="off", baseline=True),
    "affine": Variant("affine", init="none", probes="off", baseline=True),
    "scratch": Variant("scratch", init="none", probes="off"),
    "uniform": Variant("uniform", init="stage1", probes="uniform"),
    "ranker": Variant(MAIN_VARIANT, init="stage1", probes="ranker"),
    "pure-uniform": Variant("pure-uniform", init="pure", probes="uniform"),
}

BASELINES = tuple(v.name for v in VARIANTS.values() if v.baseline)
# Default comparison set; pure-uniform stays an opt-in ablation.
TRAINED_VARIANTS = ("scratch", "uniform", MAIN_VARIANT)
