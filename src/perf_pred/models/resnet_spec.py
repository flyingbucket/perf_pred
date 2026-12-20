"""ModelSpec for the 1D FiLM ResNet and its local probe ranker."""

import torch
import torch.nn.functional as F

from perf_pred.models.cnn import reconstruct
from perf_pred.models.resnet import LocalProbeRanker, ProgressResNet
from perf_pred.models.spec import ModelSpec, Prediction
from perf_pred.models.variants import CNN_BASELINES, CNN_TRAINED_VARIANTS, CNN_VARIANTS


def probe_context(program, aux, batch, mode: str, *, collect_tokens=False):
    pair_freqs = batch.x.new_tensor(
        [(pair.src_freq_float, pair.dst_freq_float) for pair in batch.pairs]
    )
    probe, weights = None, None
    tokens = []
    if mode != "off" and aux is not None:
        probe, weights, tokens = aux(
            program,
            batch.dst_libraries,
            pair_freqs,
            uniform=mode == "uniform",
            collect_tokens=collect_tokens,
        )
    return pair_freqs, probe, weights, tokens


def _predict(model, aux, batch, mode: str, *, collect_tokens: bool = False):
    program = model.encode_program(batch.x)
    pair_freqs, probe, weights, tokens = probe_context(
        program, aux, batch, mode, collect_tokens=collect_tokens
    )
    delta = model(program, batch.src_static, batch.dst_static, pair_freqs, probe)
    return reconstruct(batch.x, delta), weights, tokens


def _forward(model, aux, batch, mode: str) -> Prediction:
    pred, weights, _ = _predict(model, aux, batch, mode)
    return pred, weights


def _training_forward(model, aux, batch, mode: str):
    collect = mode == "ranker" and aux is not None and aux.use_aux_loss
    pred, _, tokens = _predict(model, aux, batch, mode, collect_tokens=collect)
    return pred, tokens


def _aux_loss(aux, batch, signal, mode: str):
    if mode != "ranker" or aux is None or not aux.use_aux_loss or not signal:
        return None
    penalties = []
    for tokens, freqs in signal:
        # Each token represents one program at its recorded frequency.
        comparable = (freqs[:, None] == freqs[None, :]).triu(diagonal=1)
        if comparable.any():
            unit = F.normalize(tokens, dim=-1)
            similarity = (unit @ unit.T)[comparable]
            penalties.append(F.relu(similarity - aux.cosine_margin).square())
    return torch.cat(penalties).mean() if penalties else None


def _build_aux(cfg, variant, n_probes, channels, *, channel_names=()):
    if variant.probes == "off":
        return None
    return LocalProbeRanker(
        channels,
        channel_names=channel_names,
        input_mode=getattr(cfg, "ranker_input_mode", "raw"),
        use_aux_loss=getattr(cfg, "ranker_aux_loss", False),
        cosine_margin=getattr(cfg, "ranker_cosine_margin", 0.2),
    )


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
    build_aux=_build_aux,
    forward=_forward,
    aux_loss=_aux_loss,
    no_decay=lambda model, aux: [],
    attach_static=_attach_static,
    target_probe_library=True,
    training_forward=_training_forward,
)
