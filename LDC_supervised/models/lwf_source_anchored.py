"""Source-anchored drift compensation under the supervised LwF protocol."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from models.lwf import LwF


class SourceAnchoredLwF(LwF):
    def __init__(self, args):
        if not args.get("LDC") or args.get("SDC") or args.get("ADC"):
            raise ValueError("Source-anchored compensation requires LDC alone")
        super().__init__(args)
        self._source_encoder = None
        self._source_prototypes = []

    def _copy_frozen_encoder(self):
        network = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        return deepcopy(network.convnet).requires_grad_(False).eval()

    @torch.no_grad()
    def _build_protos(self):
        if self._cur_task == 0:
            super()._build_protos()
            self._source_encoder = self._copy_frozen_encoder()
            self._source_prototypes = [prototype.clone() for prototype in self._protos]
            return

        self._network.eval()
        network = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        for class_idx in range(self._known_classes, self._total_classes):
            current_features, source_features = [], []
            # Share the prototype loader so the variant consumes the same RNG as LwF.
            for _, inputs, _ in self._prototype_loader(class_idx):
                inputs = inputs.to(self._device)
                current_features.append(network.extract_vector(inputs).cpu().numpy())
                source_features.append(self._source_encoder(inputs)["features"].cpu().numpy())
            current_mean = np.concatenate(current_features).mean(axis=0)
            source_mean = np.concatenate(source_features).mean(axis=0)
            self._protos.append(torch.as_tensor(current_mean, device=self._device))
            self._source_prototypes.append(torch.as_tensor(source_mean, device=self._device))

    def _fit_ldc(self, train_loader):
        self._fit_ldc_projector(train_loader, self._source_encoder)
        self._project_old_prototypes(self._source_prototypes)

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename, extra_state={
            "source_encoder_state_dict": self._source_encoder.state_dict(),
            "source_prototypes": torch.stack(self._source_prototypes),
        })

    def load_checkpoint(self, filename, restore_rng=False, restore_counters=False):
        payload = super().load_checkpoint(filename, restore_rng=restore_rng, restore_counters=restore_counters)
        source_weights = payload.get("source_encoder_state_dict")
        source_prototypes = payload.get("source_prototypes")
        if (not isinstance(source_weights, dict) or not isinstance(source_prototypes, torch.Tensor)
                or tuple(source_prototypes.shape) != (payload.get("total_classes"), self.feature_dim)
                or not torch.isfinite(source_prototypes).all().item()):
            raise ValueError(f"Invalid source anchor in checkpoint: {filename}")
        self._source_encoder = self._copy_frozen_encoder()
        self._source_encoder.load_state_dict(source_weights, strict=True)
        self._source_prototypes = list(source_prototypes.to(self._device).unbind())
        return payload
