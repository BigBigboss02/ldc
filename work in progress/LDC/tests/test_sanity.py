"""CPU checks that require neither the dataset nor the benchmark checkpoint."""

import contextlib
import io
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config import CORRUPTIONS
from data import stream_segments
from ldc_v3 import DriftCompensator, LDC, Settings
from ldc_v3_module import V3Sidecar, fuse
from run_ldc_v3 import checked_protocol, score_stream, segment_plan


def tiny_encoder():
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=1),
        nn.BatchNorm2d(4),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


class SanityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_thread_count)

    def setUp(self):
        torch.manual_seed(17)

    def test_transport_identity_and_movement_limit(self):
        settings = Settings()
        projector = DriftCompensator(4, settings)
        old = torch.randn(12, 4)
        prototypes = torch.randn(3, 4)
        stationary, _ = projector.transport(old, old, prototypes)
        torch.testing.assert_close(stationary, prototypes, rtol=0, atol=0)
        moved, metrics = projector.transport(old, old + 1, prototypes)
        relative = (moved - prototypes).norm(dim=1) / prototypes.norm(dim=1)
        self.assertTrue(bool((relative <= settings.max_relative_move + 1e-6).all()))
        self.assertGreater(metrics["prototype_clipped_fraction"], 0)
        self.assertLess(metrics["projector_mse_after"], metrics["projector_mse_before"])

    def test_smoothed_bn_and_pre_gradient_snapshot(self):
        encoder = tiny_encoder()
        settings = Settings()
        source_prototypes = torch.randn(3, 4)
        adapter = LDC(encoder, source_prototypes, settings)
        images = torch.randn(8, 3, 5, 5) + 1
        with torch.no_grad():
            batch_var, batch_mean = torch.var_mean(encoder[0](images), (0, 2, 3),
                                                   unbiased=False)
        conv = encoder[0].weight.detach().clone()
        logits, features, metrics = adapter.step(images)
        w = settings.bn_momentum
        torch.testing.assert_close(encoder[1].running_mean, w * batch_mean)
        torch.testing.assert_close(encoder[1].running_var,
                                   (1 - w) + w * batch_var + w * (1 - w) * batch_mean.square())
        with torch.no_grad():
            torch.testing.assert_close(adapter.previous(images), features)
        expected_logits = settings.temperature * (
            F.normalize(features, dim=1) @ F.normalize(adapter.prototypes, dim=1).T
        )
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(encoder[0].weight, conv, rtol=0, atol=0)
        self.assertFalse(torch.equal(encoder[1].bias, adapter.previous[1].bias))
        self.assertTrue(np.isfinite(list(metrics.values())).all())

    def test_sidecar_keeps_independent_host_state(self):
        host = tiny_encoder().eval()
        sidecar = V3Sidecar(host, torch.randn(3, 4))
        before = {name: value.clone() for name, value in host.state_dict().items()}
        prototype_logits, _, _ = sidecar.step(torch.randn(4, 3, 5, 5) + 1, host)
        for name, value in host.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        native_logits = torch.randn_like(prototype_logits)
        fused = fuse(native_logits, prototype_logits)
        torch.testing.assert_close(fused, (native_logits.softmax(1) + prototype_logits.softmax(1)) / 2)

    def test_archived_split_and_stream_order(self):
        protocol, splits = checked_protocol()
        self.assertEqual(protocol.corruptions, CORRUPTIONS)
        self.assertEqual(protocol.test_stream_seeds, (101, 102, 103))
        self.assertEqual((len(splits["validation"]), len(splits["test"])), (500, 9500))
        self.assertEqual(len(set(splits["test"]) & set(splits["validation"])), 0)
        ids = splits["test"]
        rng = np.random.default_rng(101)
        with patch("data.CorruptedImages", side_effect=lambda _, c, s, ids: ids):
            segments = stream_segments(".", protocol, ids, 101)
            for expected_corruption, (corruption, severity, loader) in zip(
                CORRUPTIONS, segments, strict=True
            ):
                self.assertEqual((corruption, severity), (expected_corruption, 5))
                np.testing.assert_array_equal(loader.dataset, rng.permutation(ids))
                self.assertEqual(len(loader), 149)
        _, seed, smoke = next(segment_plan(protocol, "smoke", 44))
        self.assertEqual((seed, smoke.corruptions, smoke.image_cap), (44, CORRUPTIONS[:2], 64))

    def test_continual_scoring_includes_partial_batches(self):
        adapter = LDC(tiny_encoder(), torch.randn(3, 4), Settings())
        protocol, _ = checked_protocol()
        protocol = replace(protocol, batch_size=4)
        batches = [(torch.randn(n, 3, 5, 5), torch.zeros(n, dtype=torch.long))
                   for n in (protocol.batch_size, 1)]
        with contextlib.redirect_stdout(io.StringIO()):
            rows = score_stream(adapter, [(0, name, 5, batches)
                                          for name in protocol.corruptions[:2]], "cpu")
        self.assertEqual([(r["images"], r["batches"]) for r in rows], [(5, 2), (5, 2)])
        self.assertTrue(all(state["step"].item() == 4 for state in adapter.opt.state.values()))


if __name__ == "__main__":
    unittest.main()
