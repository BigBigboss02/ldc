"""Reuse V3 prototype transport with a host encoder's pre-update parameters."""

import copy

import torch
from torch import nn

from ldc_v3 import DriftCompensator, Settings, cosine_logits, smooth_moments


ALPHA = 0.5


def fuse(native_logits, prototype_logits, alpha=ALPHA):
    """Return a convex mixture of the two normalized class distributions."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if native_logits.shape != prototype_logits.shape:
        raise ValueError("Classifier outputs differ in shape")
    if not torch.isfinite(native_logits).all() or not torch.isfinite(prototype_logits).all():
        raise FloatingPointError("Nonfinite classifier outputs")
    if alpha == 0:
        return native_logits.softmax(1)
    if alpha == 1:
        return prototype_logits.softmax(1)
    return (1 - alpha) * native_logits.softmax(1) + alpha * prototype_logits.softmax(1)


class V3Sidecar(nn.Module):
    """Predict from independent BN moments and prototypes, alongside a host.

    Supply a source feature encoder with its final classifier removed. Each
    call to step takes normalized images and the host encoder as it was used
    for prediction, before the host optimizer updates it.
    """

    def __init__(self, source_encoder, prototypes, settings=None):
        super().__init__()
        self.s = settings or Settings()
        self.current = copy.deepcopy(source_encoder).eval().requires_grad_(False)
        self.previous = copy.deepcopy(self.current).eval().requires_grad_(False)
        self.register_buffer("prototypes", prototypes.detach().clone())
        self.projector = DriftCompensator(prototypes.shape[1], self.s)
        layers = [m for m in self.current.modules() if isinstance(m, nn.BatchNorm2d)]
        if not layers or any(m.running_mean is None or m.running_var is None for m in layers):
            raise ValueError("Expected BatchNorm2d layers with source running moments")
        for layer in layers:
            layer.register_forward_pre_hook(self._smooth)

    def _smooth(self, layer, inputs):
        smooth_moments(layer, inputs, self.s.bn_momentum)

    @torch.no_grad()
    def sync_parameters(self, native_encoder):
        """Copy the host's feature parameters while retaining sidecar BN buffers."""
        source = dict(native_encoder.named_parameters())
        target = dict(self.current.named_parameters())
        if set(source) - set(target) - {"fc.weight", "fc.bias"} or set(target) - set(source):
            raise ValueError("Host and LDC feature encoder parameters do not match")
        for name, parameter in target.items():
            if parameter.shape != source[name].shape:
                raise ValueError(f"Parameter shape differs: {name}")
            parameter.copy_(source[name].detach())

    @torch.no_grad()
    def step(self, normalized_images, native_encoder):
        """Return prototype logits, features and transport diagnostics for this batch."""
        old = self.previous(normalized_images)
        self.sync_parameters(native_encoder)
        new = self.current(normalized_images)
        if new.ndim != 2 or new.shape[1] != self.prototypes.shape[1]:
            raise ValueError("Invalid pre-classifier feature shape")
        moved, metrics = self.projector.transport(old, new, self.prototypes)
        self.prototypes.copy_(moved)
        logits = cosine_logits(new, self.prototypes, self.s.temperature)
        self.previous.load_state_dict(self.current.state_dict())
        return logits, new, metrics
