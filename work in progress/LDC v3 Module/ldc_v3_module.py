"""Prediction-only transfer of V3's exact transport into a native TTA method.
The baseline owns its optimizer, classifier, BN policy, resets and teachers.
The sidecar owns its smoothed BN buffers and prototypes, never mutates the baseline.
"""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from ldc_v3 import Settings, DriftCompensator

ALPHA = 0.5  # fixed before the exploratory run; no test-label selection


def fuse(native_logits, prototype_logits, alpha=ALPHA):
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    if native_logits.shape != prototype_logits.shape:
        raise ValueError('Classifier outputs differ in shape')
    if not torch.isfinite(native_logits).all() or not torch.isfinite(prototype_logits).all():
        raise FloatingPointError('Non-finite classifier outputs')
    if alpha == 0:
        return native_logits.softmax(1)
    if alpha == 1:
        return prototype_logits.softmax(1)
    return (1-alpha)*native_logits.softmax(1) + alpha*prototype_logits.softmax(1)


class V3Sidecar(nn.Module):
    """Independent feature-space snapshots. Takes normalized, unlabeled images only.

    Sync the baseline's pre-update feature parameters, not its BN buffers or FC.
    CoTTA syncs the EMA teacher. Use V3's smoothed moments and original projector
    unchanged. No auxiliary encoder optimizer or entropy objective: the host owns it.
    """
    def __init__(self, source_encoder, prototypes, settings=None):
        super().__init__()
        self.s = settings or Settings()
        self.current = source_encoder.eval().requires_grad_(False)
        self.previous = copy.deepcopy(self.current).eval().requires_grad_(False)
        self.register_buffer('prototypes', prototypes.detach().clone())
        self.projector = DriftCompensator(prototypes.shape[1], self.s, prototypes.device)
        self.moment_updates = []
        for m in self.current.modules():
            if isinstance(m, nn.BatchNorm2d):
                if m.running_mean is None or m.running_var is None:
                    raise ValueError('Sidecar requires source BN moments')
                self.moment_updates.append(m.register_forward_pre_hook(self._smooth))
        if not self.moment_updates:
            raise ValueError('Expected a ResNet with BN2d layers')

    @torch.no_grad()
    def _smooth(self, m, inputs):
        var, mean = torch.var_mean(inputs[0], dim=(0,2,3), unbiased=False)
        w = self.s.bn_momentum
        diff = mean - m.running_mean
        new_var = (1-w)*m.running_var + w*var + w*(1-w)*diff.square()
        m.running_mean.add_(w*diff)
        m.running_var.copy_(new_var.clamp_min(0.))

    @torch.no_grad()
    def sync_parameters(self, native_encoder):
        source = dict(native_encoder.named_parameters())
        target = dict(self.current.named_parameters())
        # The source encoder has had its FC removed. Only the native head may be extra.
        if set(source)-set(target)-{'fc.weight','fc.bias'} or set(target)-set(source):
            raise ValueError('Native and LDC feature encoder parameters do not match')
        for name,p in target.items():
            q = source[name]
            if p.shape != q.shape:
                raise ValueError(f'Parameter shape differs: {name}')
            p.copy_(q.detach())

    @torch.no_grad()
    def step(self, normalized_images, native_encoder):
        # Old snapshot is the exact sidecar feature space from the previous prediction.
        old = self.previous(normalized_images)
        self.sync_parameters(native_encoder)
        new = self.current(normalized_images)
        if new.ndim != 2 or new.shape[1] != self.prototypes.shape[1]:
            raise ValueError('Invalid pre-FC feature shape')
        moved, metrics = self.projector.transport(old, new, self.prototypes)
        self.prototypes.copy_(moved)
        logits = self.s.temperature * (F.normalize(new,dim=1) @ F.normalize(self.prototypes,dim=1).T)
        self.previous.load_state_dict(self.current.state_dict())
        return logits, new, metrics


@torch.no_grad()
def oracle_cosine(prototypes, features, labels):
    """Evaluation only, outside sidecar.step. No state mutation."""
    counts = torch.zeros(len(prototypes), device=features.device)
    sums = torch.zeros_like(prototypes)
    labels = labels.to(features.device)
    counts.index_add_(0, labels, torch.ones_like(labels, dtype=counts.dtype))
    sums.index_add_(0, labels, features)
    valid = counts >= 2
    if not valid.any():
        return 0., 0
    means = sums[valid] / counts[valid,None]
    cos = F.cosine_similarity(prototypes[valid], means, dim=1)
    return cos.sum().item(), int(valid.sum())
