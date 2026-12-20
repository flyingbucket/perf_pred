"""FiLM ResNet with per-channel time distributions and mean-rate heads."""

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from perf_pred.models.baselines import EPS as AFFINE_EPS
from perf_pred.models.baselines import fit_affine
from perf_pred.models.resnet import WIDTH, ProgressResNet
from perf_pred.models.resnet_spec import RESNET_SPEC, probe_context

PROB_EPS = 1e-6
RATE_EPS = 1e-6


def time_distribution(rates):
    total = rates.sum(-1, keepdim=True)
    mass = rates / torch.where(total > 0, total, 1.0)
    # A silent channel has no observed time preference.
    return torch.where(total > 0, mass, 1.0 / rates.size(-1))


class SeparatedResNet(ProgressResNet):
    def __init__(self, channels, skip_prior="identity"):
        super().__init__(channels)
        self.register_buffer(
            "affine_coefs",
            torch.full((channels, 2), torch.nan) if skip_prior == "affine" else None,
        )
        self.amplitude = nn.Sequential(
            nn.Linear(channels + 64 + WIDTH, 64),
            nn.ReLU(),
            nn.Linear(64, channels),
        )
        nn.init.zeros_(self.amplitude[-1].weight)
        nn.init.zeros_(self.amplitude[-1].bias)

    def forward(self, batch, aux, mode, collect_tokens=False):
        rates = batch.x.expm1()
        if self.affine_coefs is not None:
            slope, bias = self.affine_coefs.T.unbind()
            rates = (
                (slope[:, None] * (rates + AFFINE_EPS).log() + bias[:, None]).exp()
                - AFFINE_EPS
            ).clamp_min(0)
        mean = rates.mean(-1)
        prior = time_distribution(rates)
        bins = rates.shape[-1]
        z = self.encode_program(torch.log1p(prior * bins))
        freqs, probe, weights, tokens = probe_context(
            z, aux, batch, mode, collect_tokens=collect_tokens
        )
        static = self.static_proj(
            torch.cat([self.static_norm(batch.src_static, batch.dst_static), freqs], -1)
        )
        for block in self.blocks:
            z = block(z, static, probe)
        delta = self.rate_head(z)
        log_mean = (mean + RATE_EPS).log()
        features = torch.cat([log_mean, static, z.mean(-1)], -1)
        # Positive floor lets a silent source channel acquire target mass.
        gain = self.amplitude(features).clamp(-20, 20)
        if self.affine_coefs is None:
            shape = ((prior + PROB_EPS).log() + delta).softmax(-1) * bins
            amplitude = mean.clamp_min(1e-8) * gain.exp()
        else:
            # Center the smoothed corrections at zero to recover affine exactly
            # at initialization, including zero bins and silent channels.
            mass = (
                prior + (prior + PROB_EPS) * delta.clamp(-20, 20).expm1()
            ).clamp_min(0)
            shape = time_distribution(mass) * bins
            amplitude = (mean + (mean + 1e-8) * gain.expm1()).clamp_min(0)
        return torch.log1p(amplitude.unsqueeze(-1) * shape), weights, tokens


def _initialize_prior(model, pairs):
    coefs = model.affine_coefs
    if coefs is not None and not coefs.isfinite().all():
        fitted = coefs.new_tensor(fit_affine(pairs).coefs)
        if not fitted.isfinite().all():
            raise ValueError(
                "affine prior needs a finite fit for each training channel"
            )
        coefs.copy_(fitted)


def separated_loss(logged, target, lam):
    rates = logged.expm1()
    amplitude = F.huber_loss(
        (rates.mean(-1) + RATE_EPS).log(), (target.mean(-1) + RATE_EPS).log()
    )
    p, q = (time_distribution(x) + PROB_EPS for x in (target, rates))
    p, q = p / p.sum(-1, keepdim=True), q / q.sum(-1, keepdim=True)
    kl = (p * (p.log() - q.log())).sum(-1)
    valid = target.sum(-1) > 0
    shape = (kl * valid).sum() / valid.sum().clamp_min(1)
    error = (logged - target.log1p()).flatten(start_dim=1)
    # The norm has a finite zero subgradient for exactly reconstructed samples.
    reconstruction = torch.linalg.vector_norm(error, dim=1).mean() / math.sqrt(
        error.size(1)
    )
    return amplitude + lam * shape + reconstruction


def _forward(model, aux, batch, mode):
    logged, weights, _ = model(batch, aux, mode)
    return logged, weights


def _training_forward(model, aux, batch, mode):
    collect = mode == "ranker" and aux is not None and aux.use_aux_loss
    logged, _, tokens = model(batch, aux, mode, collect)
    return logged, tokens


RESNET_SEP_SPEC = replace(
    RESNET_SPEC,
    name="resnet_sep",
    build=lambda cfg, variant, channels: SeparatedResNet(
        channels, getattr(cfg, "skip_prior", "identity")
    ),
    initialize_prior=_initialize_prior,
    forward=_forward,
    training_forward=_training_forward,
    prediction_loss=separated_loss,
)
