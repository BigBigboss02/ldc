"""Checkpoint-compatible CIFAR ResNet-18 and clean source feature means."""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from data import NUM_CLASSES, source_loader


EXPECTED_CHECKPOINT = "72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0"
FEATURE_DIMENSION = 512


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_resnet18():
    """Match huyvnphan/PyTorch_CIFAR10, including the retained max pool."""
    model = resnet18(weights=None, num_classes=NUM_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    return model


def load_source_model(checkpoint_path, device):
    digest = checkpoint_hash(checkpoint_path)
    if digest != EXPECTED_CHECKPOINT:
        raise ValueError(f"Wrong ResNet-18 checkpoint SHA-256: {digest}. "
                         f"Expected {EXPECTED_CHECKPOINT}.")
    model = build_resnet18()
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def load_encoder(checkpoint_path, device):
    """Return the 512-dimensional penultimate representation."""
    net = load_source_model(checkpoint_path, device)
    net.fc = nn.Identity()
    return net.eval()


@torch.no_grad()
def compute_source_prototypes(data_dir, device, workers=0):
    """Compute the ten raw arithmetic class means over the clean training set."""
    data_dir = Path(data_dir)
    loader = source_loader(data_dir, batch_size=256, workers=workers)
    encoder = load_encoder(data_dir / "resnet18.pt", device)
    counts = torch.zeros(NUM_CLASSES, device=device)
    sums = torch.zeros(NUM_CLASSES, FEATURE_DIMENSION, device=device)
    for images, labels in loader:
        features = encoder(images.to(device))
        labels = labels.to(device)
        sums.index_add_(0, labels, features)
        counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
    if not (counts == 5_000).all():
        raise ValueError("Expected 5000 clean CIFAR-10 training images per class.")
    means = sums / counts[:, None]
    if not torch.isfinite(means).all():
        raise ValueError("Nonfinite source prototypes.")
    return means.cpu()
