"""Load the CIFAR-10 checkpoint and compute nearest-class-mean prototypes."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from data import NUM_CLASSES


FEATURE_DIMENSION = 512


def checkpoint_hash(path):
    """Record the checkpoint identity so validation/test cannot mix weights."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_resnet18():
    """Match huyvnphan/PyTorch_CIFAR10's architecture exactly.

    The 3x3 CIFAR stem has stride 1. Unlike some CIFAR ResNets, this
    checkpoint DOES retain the original max-pooling layer.
    """
    model = resnet18(weights=None, num_classes=NUM_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    return model


def load_source_model(checkpoint_path, device):
    model = build_resnet18()
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    # Strict loading intentionally fails if someone supplies a different model.
    model.load_state_dict(weights, strict=True)
    model.to(device)
    model.eval()
    return model


def separate_encoder_and_head(model):
    """Keep the original FC classifier for comparison; expose 512-D features."""
    classifier = model.fc
    model.fc = nn.Identity()
    classifier.requires_grad_(False)
    classifier.eval()
    return model, classifier


@torch.no_grad()
def compute_class_means(encoder, loader, device):
    """Compute actual means, without retaining all feature vectors in memory."""
    encoder.eval()
    sums = torch.zeros(NUM_CLASSES, FEATURE_DIMENSION, device=device)
    counts = torch.zeros(NUM_CLASSES, device=device)

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        features = encoder(images)
        sums.index_add_(0, labels, features)
        counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))

    # Missing classes remain NaN. The caller decides whether that is acceptable.
    means = sums / counts.unsqueeze(1)
    return means, counts


def load_initial_prototypes(path, expected_hash, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["checkpoint_sha256"] != expected_hash:
        raise ValueError("Prototype cache belongs to a different checkpoint. Re-run prepare_data.py.")
    prototypes = saved["prototypes"]
    if prototypes.shape != (NUM_CLASSES, FEATURE_DIMENSION):
        raise ValueError("Unexpected prototype shape.")
    if not torch.isfinite(prototypes).all():
        raise ValueError("Invalid initial prototype values.")
    return prototypes.to(device)
