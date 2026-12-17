"""Conditional Gaussian VAE over standardized multi-counter progress curves."""

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from perf_pred.models.resnet import WIDTH, ProgressResNet
from perf_pred.models.resnet_spec import RESNET_SPEC, probe_context

LATENT = 4


def standardize(rates):
    center = rates.mean(-1, keepdim=True)
    # Constant and silent counters still have a finite unit for affine prediction.
    scale = rates.std(-1, correction=0, keepdim=True).clamp_min(1e-7)
    return (rates - center) / scale, center, scale


@dataclass
class GaussianCurve:
    """Y = center + scale * (base + W z + noise), with one shared z per pair."""

    base: Tensor
    loading: Tensor
    noise: Tensor
    center: Tensor
    scale: Tensor
    prior_mean: Tensor
    prior_logstd: Tensor

    def shape_mean(self, z):
        return self.base + (self.loading * z[:, None, :, None]).sum(2)

    def moments(self):
        mean = self.center + self.scale * self.shape_mean(self.prior_mean)
        latent_var = (
            (self.loading * self.prior_logstd.exp()[:, None, :, None]).square().sum(2)
        )
        return mean, self.scale.square() * (self.noise.square() + latent_var)

    def sample(self):
        z = self.prior_mean + self.prior_logstd.exp() * torch.randn_like(
            self.prior_mean
        )
        shape = self.shape_mean(z) + self.noise * torch.randn_like(self.noise)
        return self.center + self.scale * shape


class GaussianCVAE(ProgressResNet):
    def __init__(self, channels):
        super().__init__(channels)
        self.phase = "joint"
        self.channels = channels
        self.dispersion = nn.Conv1d(WIDTH, channels, 1)
        self.loading = nn.Conv1d(WIDTH, channels * LATENT, 1)
        self.prior = nn.Linear(WIDTH, 2 * LATENT)
        self.posterior = nn.Sequential(
            nn.Conv1d(WIDTH + channels, WIDTH, 5, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(WIDTH, 2 * LATENT),
        )
        self.amplify = nn.Sequential(
            nn.Linear(WIDTH + 64 + 2 * channels, 64),
            nn.SiLU(),
            nn.Linear(64, 2 * channels),
        )
        nn.init.zeros_(self.amplify[-1].weight)
        nn.init.zeros_(self.amplify[-1].bias)

    def distribution(self, batch, aux, mode, collect_tokens=False):
        x, center, scale = standardize(batch.x.expm1())
        h = self.encode_program(x)
        freqs, probe, weights, tokens = probe_context(
            h, aux, batch, mode, collect_tokens=collect_tokens
        )
        static = self.static_proj(
            torch.cat([self.static_norm(batch.src_static, batch.dst_static), freqs], -1)
        )
        for block in self.blocks:
            h = block(h, static, probe)
        pooled = h.mean(-1)
        prior_mean, logstd = self.prior(pooled).chunk(2, -1)
        loc_features = torch.cat(
            [
                pooled,
                static,
                (center.squeeze(-1) + 1e-7).log(),
                scale.squeeze(-1).log(),
            ],
            -1,
        )
        shift, log_gain = self.amplify(loc_features).unsqueeze(-1).chunk(2, 1)
        curve = GaussianCurve(
            x + self.rate_head(h),
            self.loading(h).unflatten(1, (self.channels, LATENT)),
            F.softplus(self.dispersion(h)) + 0.05,
            center + shift * torch.maximum(center, scale),
            scale * log_gain.clamp(-8, 8).exp(),
            prior_mean,
            logstd.clamp(-4, 3),
        )
        return curve, h, weights, tokens


def _forward(model, aux, batch, mode):
    curve, _, weights, _ = model.distribution(batch, aux, mode)
    mean, _ = curve.moments()
    return mean.clamp_min(0).log1p(), weights


def _objective(model, aux, batch, mode, beta):
    collect = (
        model.phase != "amplitude"
        and mode == "ranker"
        and aux is not None
        and aux.use_aux_loss
    )
    curve, h, _, tokens = model.distribution(batch, aux, mode, collect)
    target_shape, center, scale = standardize(batch.gr)
    mean, var = curve.moments()
    location = F.smooth_l1_loss(
        torch.asinh(curve.center / 1e-6), torch.asinh(center / 1e-6)
    )
    spread = F.smooth_l1_loss(curve.scale.log(), scale.log())
    err = (mean.clamp_min(0).log1p() - batch.gr.log1p()).flatten(1)
    reconstruction = torch.linalg.vector_norm(err, dim=1).mean() / math.sqrt(
        err.size(1)
    )
    amplitude_loss = location + spread + reconstruction
    if model.phase == "amplitude":
        return amplitude_loss, tokens
    if model.phase == "shape":
        amplitude_loss = 0.0
    if model.training:
        mu, logstd = model.posterior(torch.cat([h, target_shape], 1)).chunk(2, -1)
        logstd = logstd.clamp(-4, 3)
        z = mu + logstd.exp() * torch.randn_like(mu)
        shape, noise = curve.shape_mean(z), curve.noise
        prior = curve.prior_logstd
        kl = (
            (
                prior
                - logstd
                + 0.5
                * (
                    (2 * (logstd - prior)).exp()
                    + ((mu - curve.prior_mean) * (-prior).exp()).square()
                    - 1
                )
            )
            .sum(-1)
            .mean()
        )
    else:
        # Score the prior predictive marginal deterministically for checkpoint selection.
        shape = curve.shape_mean(curve.prior_mean)
        noise = var.sqrt() / curve.scale
        kl = 0.0
    nll = (noise.log() + 0.5 * ((target_shape - shape) / noise).square()).mean()
    return nll + beta * kl + amplitude_loss, tokens


def _phases(model, aux, epochs, cfg):
    if not cfg.shape_fraction or epochs < 2:
        yield "", epochs
        return
    shape_epochs = max(1, min(epochs - 1, round(epochs * cfg.shape_fraction)))
    model.phase = "shape"
    model.amplify.requires_grad_(False)
    try:
        yield model.phase, shape_epochs
        model.phase = "amplitude"
        model.requires_grad_(False)
        model.amplify.requires_grad_(True)
        if aux is not None:
            aux.requires_grad_(False)
        yield model.phase, epochs - shape_epochs
    finally:
        model.phase = "joint"
        model.requires_grad_(True)
        if aux is not None:
            aux.requires_grad_(True)


GAUSSIAN_CVAE_SPEC = replace(
    RESNET_SPEC,
    name="gaussian_cvae",
    build=lambda cfg, variant, channels: GaussianCVAE(channels),
    forward=_forward,
    training_forward=None,
    batch_objective=_objective,
    fit_phases=_phases,
)
