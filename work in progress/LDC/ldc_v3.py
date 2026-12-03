"""Standalone LDC V3 for an encoder returning pre-classifier features."""

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Settings:
    """Fixed configuration used for the CIFAR-10-C V3 runs."""

    encoder_lr: float = 5e-6
    temperature: float = 10.0  # Inverse temperature multiplying cosine scores.
    diversity_weight: float = 0.5
    bn_momentum: float = 0.2
    projector_ridge: float = 0.1
    max_scale_delta: float = 0.02
    max_shift_rms: float = 0.02
    max_relative_move: float = 0.01

    def __post_init__(self):
        if not (
            self.encoder_lr > 0
            and self.temperature > 0
            and self.diversity_weight > 0
            and 0 < self.bn_momentum <= 1
            and self.projector_ridge > 0
            and 0 < self.max_scale_delta < 1
            and self.max_shift_rms > 0
            and 0 < self.max_relative_move < 1
        ):
            raise ValueError("Invalid V3 settings")


def entropy(prob):
    return -(prob * prob.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def smooth_moments(layer, inputs, weight):
    """Update the layer's moments before it encodes the incoming batch."""
    variance, mean = torch.var_mean(inputs[0].detach(), dim=(0, 2, 3), unbiased=False)
    diff = mean - layer.running_mean
    new_var = (
        (1 - weight) * layer.running_var
        + weight * variance
        + weight * (1 - weight) * diff.square()
    )
    layer.running_mean.add_(weight * diff)
    layer.running_var.copy_(new_var.clamp_min(0.0))


def cosine_logits(features, prototypes, scale):
    return scale * (F.normalize(features, dim=1) @ F.normalize(prototypes, dim=1).T)


class DriftCompensator(nn.Module):
    """Fit a bounded diagonal affine map from paired unlabeled features.

    The fit is recomputed on each batch. No optimizer or persistent coefficients
    are required. The output prototypes become the inputs for the next batch.
    """

    def __init__(self, dim, settings, device=None):
        super().__init__()
        self.dim = dim
        self.s = settings

    @torch.no_grad()
    def transport(self, old, new, prototypes):
        old, new, prototypes = old.detach(), new.detach(), prototypes.detach()
        if old.ndim != 2 or old.shape != new.shape or old.shape[1] != self.dim:
            raise ValueError("Expected paired batch × feature matrices")
        if prototypes.ndim != 2 or prototypes.shape[1] != self.dim:
            raise ValueError("Expected a class × feature prototype matrix")
        if not all(torch.isfinite(t).all() for t in (old, new, prototypes)):
            raise FloatingPointError("Nonfinite transport inputs")

        s = self.s
        center = old.mean(0)
        centered = old - center
        delta = new - old
        energy = old.square().mean(0)
        floor = energy.mean().clamp_min(1e-8) * 0.01
        denom = centered.square().mean(0) + s.projector_ridge * (energy + floor)
        slope = ((centered * delta).mean(0) / denom).clamp(
            -s.max_scale_delta, s.max_scale_delta
        )
        rms = (energy + floor).sqrt()
        shift = (delta.mean(0) / (1.0 + s.projector_ridge)).clamp(
            -s.max_shift_rms * rms, s.max_shift_rms * rms
        )
        fitted = old + centered * slope + shift
        before = F.mse_loss(old, new)
        after = F.mse_loss(fitted, new)
        accepted = bool(after <= before)
        if not accepted:
            slope.zero_()
            shift.zero_()
            after = before

        update = (prototypes - center) * slope + shift
        limit = s.max_relative_move * prototypes.norm(dim=1, keepdim=True).clamp_min(1e-8)
        factor = (limit / update.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        moved = prototypes + update * factor
        relative = (moved - prototypes).norm(dim=1) / prototypes.norm(dim=1).clamp_min(1e-8)
        if not torch.isfinite(moved).all():
            raise FloatingPointError("Nonfinite transported prototypes")
        return moved, {
            "projector_mse_before": before.item(),
            "projector_mse_after": after.item(),
            "projector_fit_accepted": int(accepted),
            "projector_max_scale_delta": slope.abs().max().item(),
            "prototype_mean_relative_move": relative.mean().item(),
            "prototype_max_relative_move": relative.max().item(),
            "prototype_clipped_fraction": (factor < 1).float().mean().item(),
        }


class LDC(nn.Module):
    """Adapt on an ordered stream through step(images), one call per batch.

    Supply a fresh source encoder and raw source class means on the same device.
    LDC owns the encoder. The previous snapshot reproduces the previous
    prediction's parameters and moments, including on the next batch's images.
    """

    def __init__(self, net, prototypes, settings):
        super().__init__()
        self.s = settings
        self.net = net.eval().requires_grad_(False)
        self.previous = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.register_buffer("prototypes", prototypes.detach().clone())
        self._update_moments = False
        layers = [m for m in self.net.modules() if isinstance(m, nn.BatchNorm2d)]
        if not layers or any(m.running_mean is None or m.running_var is None for m in layers):
            raise ValueError("Expected BatchNorm2d layers with source running moments")
        params = []
        for layer in layers:
            if layer.affine:
                layer.weight.requires_grad_(True)
                layer.bias.requires_grad_(True)
                params.extend([layer.weight, layer.bias])
            layer.register_forward_pre_hook(self._smooth)
        if not params:
            raise ValueError("No BN affine parameters available")
        self.opt = torch.optim.Adam(params, lr=settings.encoder_lr)
        self.projector = DriftCompensator(prototypes.shape[1], settings)

    def _smooth(self, layer, inputs):
        if self._update_moments:
            smooth_moments(layer, inputs, self.s.bn_momentum)

    @torch.no_grad()
    def save_space(self):
        self.previous.load_state_dict(self.net.state_dict())

    def step(self, images):
        """Return pre-gradient logits, features and scalar diagnostics."""
        with torch.no_grad():
            old = self.previous(images)
        with torch.enable_grad():
            self._update_moments = True
            try:
                features = self.net(images)
            finally:
                self._update_moments = False
            moved, metrics = self.projector.transport(old, features, self.prototypes)
            self.prototypes.copy_(moved)
            logits = cosine_logits(features, self.prototypes, self.s.temperature)
            prob = logits.softmax(1)
            individual = entropy(prob).mean()
            marginal = entropy(prob.mean(0))
            loss = individual - self.s.diversity_weight * marginal
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite adaptation loss")

            # The next transition must include this batch's optimizer step.
            self.save_space()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        with torch.no_grad():
            p = F.normalize(self.prototypes, dim=1)
            mask = ~torch.eye(len(p), dtype=torch.bool, device=p.device)
            separation = (p @ p.T)[mask].mean().item()
        metrics.update(
            encoder_loss=loss.item(),
            individual_entropy=individual.item(),
            marginal_entropy=marginal.item(),
            prototype_mean_offdiag_cosine=separation,
        )
        return logits.detach(), features.detach(), metrics
