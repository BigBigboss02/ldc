import copy
import logging
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from utils.toolkit import tensor2numpy, accuracy
from scipy.spatial.distance import cdist
import torch.nn.functional as F
import os
import random
from pathlib import Path

EPSILON = 1e-8
batch_size = 64

class BaseLearner(object):
    def __init__(self, args):
        self._cur_task = -1
        self._known_classes = 0
        self._total_classes = 0
        self._network = None
        self._old_network = None
        self._data_memory, self._targets_memory = np.array([]), np.array([])
        self.topk = 5

        self._memory_size = args["memory_size"]
        self._memory_per_class = args.get("memory_per_class", None)
        self._fixed_memory = args.get("fixed_memory", False)
        self._device = args["device"][0]
        self._multiple_gpus = args["device"]

    @property
    def exemplar_size(self):
        assert len(self._data_memory) == len(
            self._targets_memory
        ), "Exemplar size error."
        return len(self._targets_memory)

    @property
    def samples_per_class(self):
        if self._fixed_memory:
            return self._memory_per_class
        else:
            assert self._total_classes != 0, "Total classes is 0"
            return self._memory_size // self._total_classes

    @property
    def feature_dim(self):
        if isinstance(self._network, nn.DataParallel):
            return self._network.module.feature_dim
        else:
            return self._network.feature_dim

    def build_rehearsal_memory(self, data_manager, per_class):
        if self._fixed_memory:
            self._construct_exemplar_unified(data_manager, per_class)
        else:
            self._reduce_exemplar(data_manager, per_class)
            self._construct_exemplar(data_manager, per_class)

    @staticmethod
    def _checkpoint_value(value):
        """Use CPU tensors and primitives supported by torch.load(weights_only=True)."""
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: BaseLearner._checkpoint_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(BaseLearner._checkpoint_value(item) for item in value)
        if isinstance(value, (torch.device, Path)):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        return value

    def save_checkpoint(self, filename, *, extra_state=None):
        """Save a completed task without moving the live network off its device.

        Optimizer states are retained for inspection; continuation starts the next
        task with its new optimizer, rather than resuming an interrupted epoch.
        """
        network = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        numpy_rng = np.random.get_state()
        rng_state = {
            "python": random.getstate(),
            "numpy": (numpy_rng[0], numpy_rng[1].tolist(), numpy_rng[2], numpy_rng[3], numpy_rng[4]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        prototypes = getattr(self, "_protos", [])
        projector = getattr(self, "projector", None)
        save_dict = {
            "format_version": 2,
            "boundary": "after_task",
            "tasks": self._cur_task,
            "known_classes": self._known_classes,
            "total_classes": self._total_classes,
            "model_state_dict": network.state_dict(),
            "config": self.args,
            "prototypes": torch.stack(prototypes) if len(prototypes) else None,
            "projector_state_dict": projector.state_dict() if projector is not None else None,
            "rng_state": rng_state,
        }
        for name in ("optimizer", "scheduler", "projector_optimizer"):
            state = getattr(self, "_" + name, None)
            save_dict[name + "_state_dict"] = state.state_dict() if state is not None else None
        manager = getattr(self, "data_manager", None)
        if manager is not None:
            save_dict["class_order"] = list(map(int, manager._class_order))
        if getattr(self, "_task_result", None) is not None:
            save_dict["task_result"] = self._task_result
        if extra_state is not None:
            save_dict.update(extra_state)
        checkpoint = Path("{}_{}.pkl".format(filename, self._cur_task))
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
        try:
            torch.save(self._checkpoint_value(save_dict), temporary)
            os.replace(temporary, checkpoint)
        finally:
            if temporary.exists():
                temporary.unlink()

    def load_checkpoint(self, filename, restore_rng=False, restore_counters=False):
        """Load a task checkpoint after expanding the classifier to its saved size.

        Legacy weight-only checkpoints are supported. Full v2 checkpoints also
        restore prototypes and the projector, avoiding a second compensation step.
        """
        payload = torch.load(filename, map_location="cpu", weights_only=True)
        saved_config = payload.get("config", {})
        fingerprint = self.args.get("reproduction_fingerprint")
        if fingerprint is not None and saved_config.get("reproduction_fingerprint") != fingerprint:
            raise ValueError(f"Checkpoint reproduction fingerprint differs: {filename}")
        if saved_config.get("ldc_source_anchored", False) != self.args.get("ldc_source_anchored", False):
            raise ValueError(f"Checkpoint configuration differs for ldc_source_anchored: {filename}")
        for key in ("dataset", "convnet_type", "cosine", "seed", "init_cls", "increment", "LDC", "SDC", "ADC", "NCM"):
            if key in saved_config and key in self.args and saved_config[key] != self.args[key]:
                raise ValueError("Checkpoint configuration differs for {}: {} != {}".format(
                    key, saved_config[key], self.args[key]))
        manager = getattr(self, "data_manager", None)
        if manager is not None and "class_order" in payload:
            if list(manager._class_order) != payload["class_order"]:
                raise ValueError("Checkpoint class order differs from the current dataset")
        network = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        network.load_state_dict(payload["model_state_dict"], strict=True)
        self._network.to(self._device)
        if payload.get("prototypes") is not None:
            self._protos = list(payload["prototypes"].to(self._device).unbind())
        if payload.get("projector_state_dict") is not None:
            state = payload["projector_state_dict"]
            weight = state["weight"]
            self.projector = nn.Linear(weight.shape[1], weight.shape[0], bias="bias" in state).to(self._device)
            self.projector.load_state_dict(state, strict=True)
            self.projector.eval()
        if restore_counters:
            self._cur_task = payload["tasks"]
            self._known_classes = payload.get("known_classes", self._total_classes)
            self._total_classes = payload.get("total_classes", self._total_classes)
            self._old_network = network.copy().freeze().to(self._device)
        if restore_rng and "rng_state" in payload:
            rng = payload["rng_state"]
            random.setstate(rng["python"])
            state = rng["numpy"]
            np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), state[2], state[3], state[4]))
            torch.set_rng_state(rng["torch"].cpu())
            if torch.cuda.is_available() and rng["cuda"]:
                if len(rng["cuda"]) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
                else:
                    logging.warning("CUDA device count changed; saved CUDA RNG states were not restored")
        return payload

    def after_task(self):
        pass

    def _evaluate(self, y_pred, y_true):
        ret = {}
        grouped = accuracy(y_pred.T[0], y_true, self._known_classes, self.args["increment"])
        ret["grouped"] = grouped
        ret["top1"] = grouped["total"]
        ret["top{}".format(self.topk)] = np.around(
            (y_pred[:, :self.topk] == y_true[:, None]).any(axis=1).mean() * 100,
            decimals=2,
        )

        return ret

    def eval_task(self):
        if self.args["NCM"]:
            y_pred, y_true = self._eval_ncm(self.test_loader, self._protos)
        else:
            y_pred, y_true = self._eval_cnn(self.test_loader)
        cnn_accy = self._evaluate(y_pred, y_true)

        nme_accy = None

        return cnn_accy, nme_accy
    
    def _eval_ncm(self, loader, class_means):
        class_means_ = []
        self._network.eval()
        vectors, y_true = self._extract_vectors(loader)
        vectors = (vectors.T / (np.linalg.norm(vectors.T, axis=0) + EPSILON)).T

        class_means = F.normalize(torch.stack(class_means), p=2, dim=-1)
        for means in class_means:
            class_means_.append(means.cpu().numpy())

        dists = cdist(class_means_, vectors, "sqeuclidean")  # [nb_classes, N]
        scores = dists.T  # [N, nb_classes], choose the one with the smallest distance

        return np.argsort(scores, axis=1)[:, :min(self.topk, scores.shape[1])], y_true  # [N, topk]

    def incremental_train(self):
        pass

    def _train(self):
        pass

    def _get_memory(self):
        if len(self._data_memory) == 0:
            return None
        else:
            return (self._data_memory, self._targets_memory)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs)["logits"]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs)["logits"]
            predicts = torch.topk(
                outputs, k=min(self.topk, outputs.shape[1]), dim=1, largest=True, sorted=True
            )[
                1
            ]  # [bs, topk]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        return np.concatenate(y_pred), np.concatenate(y_true)  # [N, topk]
        
    
    @torch.no_grad()
    def _extract_vectors_adv(self, loader, old=False):
        self._network.eval()
        if old:
            network = self._old_network
        else:
            network = self._network
        vectors, targets = [], []
        for _inputs, _targets in loader:
            _targets = _targets.cpu().numpy()
            if isinstance(self._network, nn.DataParallel):
                _vectors = tensor2numpy(
                    network.module.extract_vector(_inputs.to(self._device))
                )
            else:
                _vectors = tensor2numpy(
                    network.extract_vector(_inputs.to(self._device))
                )

            vectors.append(_vectors)
            targets.append(_targets)

        return np.concatenate(vectors), np.concatenate(targets)


    @torch.no_grad()
    def _extract_vectors(self, loader_, old=False):
        self._network.eval()
        if old:
            network = self._old_network
        else:
            network = self._network
        vectors2, targets2 = [], []
        for _, _inputs, _targets in loader_:
            _targets = _targets.numpy()
            if isinstance(self._network, nn.DataParallel):
                _vectors = tensor2numpy(
                    network.module.extract_vector(_inputs.to(self._device))
                )
            else:
                _vectors = tensor2numpy(
                    network.extract_vector(_inputs.to(self._device))
                )

            vectors2.append(_vectors)
            targets2.append(_targets)

        return np.concatenate(vectors2), np.concatenate(targets2)
