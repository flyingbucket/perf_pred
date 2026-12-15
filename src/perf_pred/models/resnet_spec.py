"""ModelSpec for the 1D FiLM ResNet and its local probe ranker."""

from perf_pred.models.cnn import reconstruct
from perf_pred.models.resnet import LocalProbeRanker, ProgressResNet
from perf_pred.models.spec import ModelSpec, Prediction
from perf_pred.models.variants import CNN_BASELINES, CNN_TRAINED_VARIANTS, CNN_VARIANTS


def _forward(model, aux, batch, mode: str) -> Prediction:
    delta, weights = model(
        batch.x,
        batch.src_static,
        batch.dst_static,
        batch.src_probe,
        batch.dst_probe,
        ranker=None if mode == "off" else aux,
        uniform=mode == "uniform",
    )
    return reconstruct(batch.x, delta), weights


def _attach_static(model, stats) -> None:
    model.static_norm.set_stats(*stats)


RESNET_SPEC = ModelSpec(
    name="resnet-film",
    default_pipeline="staged_cv",
    allowed_pipelines=frozenset({"staged_cv", "cross_machine"}),
    variants=CNN_VARIANTS,
    baselines=CNN_BASELINES,
    trained_variants=CNN_TRAINED_VARIANTS,
    build=lambda cfg, variant, channels: ProgressResNet(channels),
    build_aux=lambda cfg, variant, n_probes, channels: (
        None if variant.probes == "off" else LocalProbeRanker(channels)
    ),
    forward=_forward,
    aux_loss=lambda aux, batch, signal, mode: None,
    no_decay=lambda model, aux: [],
    attach_static=_attach_static,
)
