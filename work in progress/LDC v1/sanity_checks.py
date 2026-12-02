"""Fast offline checks. No real checkpoint or dataset download is required."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from adaptation import AdaptationModel, make_projector, prototype_logits
from config import METHODS, Hyperparameters, Protocol
from data import split_image_ids, CorruptedImages
from model import build_resnet18, separate_encoder_and_head, compute_class_means
from runner import evaluate_stream


class TinyEncoder(nn.Module):
    """Small substitute for ResNet, used only for offline unit checks."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 512, 1)
        self.bn = nn.BatchNorm2d(512)

    def forward(self, images):
        return self.bn(self.conv(images)).mean(dim=(2, 3))


class SanityChecks(unittest.TestCase):
    def test_disjoint_split(self):
        splits = split_image_ids(Protocol())
        self.assertEqual(len(splits["validation"]), 500)
        self.assertEqual(len(splits["test"]), 9500)
        self.assertEqual(len(set(splits["validation"]) & set(splits["test"])), 0)
        with_oracle = split_image_ids(Protocol(oracle_count=500))
        self.assertEqual(len(with_oracle["test"]), 9000)
        self.assertEqual(len(set(with_oracle["oracle"]) & set(with_oracle["test"])), 0)

    def test_ncm_and_identity(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        logits = prototype_logits(features, features, 1.0)
        self.assertTrue(torch.equal(logits.argmax(dim=1), torch.tensor([0, 1])))
        features = torch.randn(4, 512)
        for kind in ("linear", "residual_mlp"):
            projector = make_projector(kind, "cpu")
            torch.testing.assert_close(projector(features), features)

    def test_all_adaptation_methods(self):
        torch.manual_seed(3)
        images = torch.randn(8, 3, 4, 4)
        prototypes = torch.randn(10, 512)
        for method in METHODS:
            with self.subTest(method=method):
                settings = Hyperparameters(method=method, projector_steps=2)
                if method == "anchored_diversity":
                    settings = replace(settings, diversity_weight=0.5)
                if method == "anchored_blend":
                    settings = replace(settings, blend_weight=0.1, confidence_threshold=0.0)
                encoder = TinyEncoder().eval()
                classifier = nn.Linear(512, 10).requires_grad_(False)
                model = AdaptationModel(encoder, classifier, prototypes, settings, "cpu")
                source_before = {name: value.clone() for name, value in encoder.state_dict().items()}
                for _ in range(2):
                    self.assertEqual(model.predict(images).shape, (8,))
                    model.adapt(images)
                    self.assertTrue(torch.isfinite(model.prototypes).all())
                torch.testing.assert_close(model.initial_prototypes, prototypes)
                if method not in ("iterative", "anchored", "anchored_diversity", "anchored_blend"):
                    torch.testing.assert_close(model.prototypes, prototypes)
                if model.source_encoder is not None:
                    for name, value in model.source_encoder.state_dict().items():
                        torch.testing.assert_close(value, source_before[name])
                for name, value in encoder.state_dict().items():
                    if "running_" in name or "num_batches_tracked" in name or "conv" in name:
                        torch.testing.assert_close(value, source_before[name])

    def test_real_architecture(self):
        model = build_resnet18().eval()
        images = torch.randn(2, 3, 32, 32)
        self.assertEqual(model(images).shape, (2, 10))
        encoder, classifier = separate_encoder_and_head(model)
        features = encoder(images)
        self.assertEqual(features.shape, (2, 512))
        self.assertEqual(classifier(features).shape, (2, 10))
        settings = Hyperparameters(method="iterative", projector_steps=1)
        adapter = AdaptationModel(encoder, classifier, torch.randn(10, 512), settings, "cpu")
        adapter.adapt(images)
        self.assertTrue(torch.isfinite(adapter.prototypes).all())

    def test_corruption_indexing(self):
        # Sparse temporary .npy fixture with the official dimensions.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            data = np.lib.format.open_memmap(path / "gaussian_noise.npy", mode="w+",
                                           dtype=np.uint8, shape=(50000, 32, 32, 3))
            data[3] = 0
            data[40003] = 255
            del data
            labels = np.tile(np.arange(10000) % 10, 5)
            np.save(path / "labels.npy", labels)
            first = CorruptedImages(path, "gaussian_noise", 1, [3])
            last = CorruptedImages(path, "gaussian_noise", 5, [3])
            image1, label1 = first[0]
            image5, label5 = last[0]
            self.assertEqual(label1, label5)
            self.assertEqual(label1, 3)
            self.assertTrue((image5 > image1).all())

    def test_shared_stream_runner(self):
        # Randomly initialized checkpoint solely for testing the machinery.
        from model import checkpoint_hash
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            corruption_dir = path / "CIFAR-10-C"
            corruption_dir.mkdir()
            for name in ("gaussian_noise", "shot_noise"):
                array = np.lib.format.open_memmap(corruption_dir / f"{name}.npy", mode="w+",
                                                 dtype=np.uint8, shape=(50000, 32, 32, 3))
                array[40000:40004] = 127
                del array
            np.save(corruption_dir / "labels.npy", np.tile(np.arange(10000) % 10, 5))
            torch.save(build_resnet18().state_dict(), path / "resnet18.pt")
            digest = checkpoint_hash(path / "resnet18.pt")
            torch.save({"prototypes": torch.randn(10, 512), "checkpoint_sha256": digest},
                       path / "initial_prototypes.pt")
            protocol = Protocol(corruptions=("gaussian_noise", "shot_noise"), batch_size=2)
            settings = Hyperparameters(method="anchored", projector_steps=1)
            result = evaluate_stream(path, settings, protocol, np.arange(4), 44, "cpu")
            self.assertEqual(result["images"], 8)
            self.assertEqual(len(result["batches"]), 4)
            self.assertEqual(len(result["segments"]), 2)
            self.assertEqual(result["batches"][-1]["cumulative_accuracy"], result["accuracy"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
