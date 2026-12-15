"""ModelSpec for the 1D FiLM ResNet and its local probe ranker."""

from perf_pred.models.cnn import reconstruct
from perf_pred.models.resnet import LocalProbeRanker, ProgressResNet
from perf_pred.models.spec import ModelSpec, Prediction
from perf_pred.models.variants import CNN_BASELINES, CNN_TRAINED_VARIANTS, CNN_VARIANTS


def _forward(model, aux, batch, mode: str) -> Prediction:
    pair_freqs = batch.x.new_tensor(
        [(pair.src_freq_float, pair.dst_freq_float) for pair in batch.pairs]
    )
    program = model.encode_program(batch.x)
    probe, weights = None, None
    if mode != "off" and aux is not None:
        probe, weights = aux(
            program, batch.dst_libraries, pair_freqs, uniform=mode == "uniform"
        )
    delta = model(program, batch.src_static, batch.dst_static, pair_freqs, probe)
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
    target_probe_library=True,
)
