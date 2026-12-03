import logging
import math
import numpy as np
import torch
from pathlib import Path
from scipy.spatial.distance import cdist
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from utils.inc_net import IncrementalNet, CosineIncrementalNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from torchvision import transforms
from utils.autoaugment import CIFAR10Policy
from utils.attack import Attack

init_epoch = 200
init_lr = 0.1
init_milestones = [60, 120, 160]
init_weight_decay = 0.0005

# cifar100
epochs = 100
lrate = 0.05
milestones = [45, 90]
lrate_decay = 0.1
batch_size = 128
weight_decay = 2e-4
num_workers = 4
T = 2
lamda = 10

# Refer to supplementary materials for other dataset training settings.

EPSILON = 1e-8

class LwF(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.init_epochs = int(args.get("init_epochs", init_epoch))
        self.epochs = int(args.get("epochs", epochs))
        self.ldc_epochs = int(args.get("ldc_epochs", 20))
        self.batch_size = int(args.get("batch_size", batch_size))
        self.momentum = args.get("momentum", 0.9)
        self.init_weight_decay = args.get("init_weight_decay", init_weight_decay)
        self.weight_decay = args.get("weight_decay", weight_decay)
        self.lr_decay = args.get("lr_decay", lrate_decay)
        self.distill_temperature = args.get("distill_temperature", T)
        self.distill_weight = args.get("distill_weight", lamda)
        self.num_workers = int(args.get("num_workers", num_workers))
        self.prototype_num_workers = int(args.get("prototype_num_workers", 0))
        self.persistent_workers = bool(args.get("persistent_workers", False))
        if min(self.init_epochs, self.epochs, self.ldc_epochs, self.batch_size) < 1:
            raise ValueError("Epoch counts and batch_size must be positive")
        if min(self.num_workers, self.prototype_num_workers) < 0:
            raise ValueError("Worker counts must be nonnegative")
        self._optimizer = self._scheduler = self._projector_optimizer = None
        self._loaded_checkpoint = False
        self._task_result = None
        if self.args["cosine"]:
            if self.args["dataset"] == "cub200" or self.args["dataset"] == "cars":
                self._network = CosineIncrementalNet(args, True)
            else:
                self._network = CosineIncrementalNet(args, False)
        else:
            if self.args["dataset"] == "cub200" or self.args["dataset"] == "cars":
                self._network = IncrementalNet(args, True)
            else:
                self._network = IncrementalNet(args, False)
        self._protos = []

    def after_task(self):
        self._old_network = self._network.copy().freeze()
        self._known_classes = self._total_classes
        if not self._loaded_checkpoint:
            self.save_checkpoint(str(self._checkpoint_prefix()))

    def _checkpoint_prefix(self):
        name = "{}_{}_{}_{}".format(self.args["dataset"], self.args["model_name"],
                                    self.args["init_cls"], self.args["increment"])
        return Path(self.args["model_dir"]) / name

    def _loader(self, dataset, shuffle=False, prototype=False):
        workers = self.prototype_num_workers if prototype else self.num_workers
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=workers,
                          persistent_workers=self.persistent_workers and workers > 0)

    def incremental_train(self, data_manager):
        self.data_manager = data_manager
        self._cur_task += 1
        if self.args['dataset'] == "cifar100":
            self.data_manager._train_trsf = [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=63/255),
                CIFAR10Policy(),
                transforms.ToTensor(),
            ]
        elif self.args['dataset'] == "tinyimagenet200":
            self.data_manager._train_trsf = [
                transforms.RandomCrop(64, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.ToPILImage()
            ]
        elif self.args['dataset'] == "imagenet100" or self.args['dataset'] == "cub200" or self.args['dataset'] == "cars":
            self.data_manager._train_trsf = [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.ToPILImage()
            ]
        self._total_classes = self._known_classes + data_manager.get_task_size(
            self._cur_task
        )
        if self.args["cosine"]:
            self._network.update_fc(self._total_classes, self._cur_task)
        else:
            self._network.update_fc(self._total_classes)
        logging.info(
            "Learning on {}-{}".format(self._known_classes, self._total_classes)
        )

        self.shot = None
        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train",
            mode="train",
            shot=self.shot
        )
        # self.train_dataset = train_dataset
        self.train_loader = self._loader(train_dataset, shuffle=True)
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = self._loader(test_dataset)

        if len(self._multiple_gpus) > 1:
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _train(self, train_loader, test_loader):
        checkpoint = Path("{}_{}.pkl".format(self._checkpoint_prefix(), self._cur_task))
        resume = bool(self.args.get("resume", False)) and checkpoint.is_file()
        self._loaded_checkpoint = False
        self._task_result = None
        if resume:
            payload = self.load_checkpoint(checkpoint, restore_rng=True)
            if payload.get("tasks") != self._cur_task:
                raise ValueError("Checkpoint task index does not match its filename")
            if self.args.get("reproduction_metrics"):
                if (payload.get("boundary") != "after_task" or
                        payload.get("format_version") != 2 or
                        payload.get("class_order") != self.data_manager._class_order or
                        payload.get("known_classes") != self._total_classes or
                        payload.get("total_classes") != self._total_classes):
                    raise ValueError(f"Invalid reproduction task boundary: {checkpoint}")
                self._task_result = payload.get("task_result")
                self._validate_task_result(self._task_result)
            if payload.get("format_version", 1) >= 2:
                prototypes = payload.get("prototypes")
                expected = (self._total_classes, self.feature_dim)
                if prototypes is None or tuple(prototypes.shape) != expected:
                    raise ValueError("Completed task checkpoint must contain prototypes of shape {}".format(expected))
                if self.args.get("reproduction_metrics") and not torch.isfinite(prototypes).all().item():
                    raise ValueError(f"Non-finite reproduction prototypes: {checkpoint}")
                # A complete boundary checkpoint already contains compensated prototypes.
                self._loaded_checkpoint = True
                logging.info("Restored completed task %s from %s", self._cur_task, checkpoint)
                return
            logging.warning("Legacy checkpoint: rebuilding prototypes and compensation")
        if self._cur_task == 0:
            self._network.to(self._device)
            if hasattr(self._network, "module"):
                self._network_module_ptr = self._network.module
            if not resume:
                optimizer = optim.SGD(self._network.parameters(), momentum=self.momentum,
                                      lr=self.args.get("init_lr", init_lr), weight_decay=self.init_weight_decay)
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                    milestones=self.args.get("init_milestones", init_milestones), gamma=self.lr_decay)
                self._optimizer, self._scheduler = optimizer, scheduler
                self._init_train(train_loader, test_loader, optimizer, scheduler)
            self._build_protos()
        else:
            self._network.to(self._device)
            if hasattr(self._network, "module"):
                self._network_module_ptr = self._network.module
            if self._old_network is not None:
                self._old_network.to(self._device)
            if not resume:
                optimizer = optim.SGD(self._network.parameters(), lr=self.args.get("lrate", lrate),
                                      momentum=self.momentum, weight_decay=self.weight_decay)
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                    milestones=self.args.get("milestones", milestones), gamma=self.lr_decay)
                self._optimizer, self._scheduler = optimizer, scheduler
                self._update_representation(train_loader, test_loader, optimizer, scheduler)
            self._build_protos()

            # Semantic Drift Compensation (https://arxiv.org/abs/2004.00440) [CVPR 2020]
            if self.args["SDC"]:
                self._fit_sdc(train_loader)

            # Learnable Drift Compensation (https://arxiv.org/abs/2407.08536) [ECCV 2024]
            if self.args["LDC"]:
                self._fit_ldc(train_loader)

            # Adversarial Drift Compensation (https://arxiv.org/abs/2405.19074) [CVPR 2024]
            if self.args["ADC"]:
                print("Using ADC")
                epoch = self.args["adv_epoch"]
                print('alpha: ',self.args["alpha"])

                for k, (_, data, label) in enumerate(train_loader):
                    if k == 0:
                        x_min = data.min()
                        x_max = data.max()
                    else:
                        if data.min() < x_min:
                            x_min = data.min()
                        if data.max() > x_max:
                            x_max = data.max()

                xx, yy, feats = [], [], []
                for _, data, label in train_loader:
                    xx.append(data)
                    yy.append(label)
                    feats.append(self._old_network(data.to(self._device))["features"])

                xx = torch.cat(xx, dim=0)
                yy = torch.cat(yy, dim=0)
                feats = torch.cat(feats, dim=0)

                for class_idx in range(0, self._known_classes):
                    d = torch.cdist(feats, self._protos[class_idx].unsqueeze(0)).squeeze()
                    closest = torch.argsort(d)[:self.args["sample_limit"]].cpu()
                    x_top = xx[[closest]]
                    y_top = yy[[closest]]
                    
                    idx_dataset = TensorDataset(x_top, y_top)
                    loader = DataLoader(idx_dataset, batch_size=int(self.args["sample_limit"]), shuffle=False)

                    attack = Attack(self._old_network, self._network, self.args["alpha"], loader, 
                                    self._protos[:self._known_classes], self._device, epoch, x_min, x_max, class_idx)
                    
                    x_, y_ = attack.run()
                    if len(x_) > 0:
                        idx_dataset = TensorDataset(x_, y_)
                    idx_loader = self._loader(idx_dataset)

                    if idx_loader is not None:
                        vectors_old = self._extract_vectors_adv(idx_loader, old=True)[0]
                        vectors = self._extract_vectors_adv(idx_loader)[0]

                    MU = np.asarray(self._protos[class_idx].unsqueeze(0).cpu())
                    gap = np.mean(vectors - vectors_old, axis=0)
                    MU += gap
                    self._protos[class_idx] = torch.tensor(MU).squeeze(0).to(self._device)


    def _validate_task_result(self, row):
        if (not isinstance(row, dict) or row.get("task") != self._cur_task + 1 or
                row.get("seen_classes") != self._total_classes or
                not 0 <= row.get("ncm_top1", math.nan) <= row.get("ncm_top5", math.nan) <= 100 or
                not math.isfinite(row.get("duration_seconds", math.nan)) or
                not row["duration_seconds"] >= 0):
            raise ValueError(f"Invalid NCM metrics for completed task {self._cur_task + 1}")

    def _fit_ldc(self, train_loader):
        self._fit_ldc_projector(train_loader, self._old_network)
        self._project_old_prototypes(self._protos)

    def _fit_ldc_projector(self, train_loader, reference_network):
        logging.info("Using LDC for %s epochs", self.ldc_epochs)
        self._network.eval()
        reference_network.eval()
        # Clear training gradients so only projector gradients exist during fitting.
        self._network.zero_grad(set_to_none=True)
        reference_network.zero_grad(set_to_none=True)
        self.projector = nn.Linear(self.feature_dim, self.feature_dim, bias=False).to(self._device)
        optimizer = optim.Adam(self.projector.parameters(), lr=self.args.get("ldc_lr", 0.001))
        self._projector_optimizer = optimizer
        for epoch in range(self.ldc_epochs):
            for _, inputs, _ in train_loader:
                inputs = inputs.to(self._device)
                with torch.no_grad():
                    reference_features = reference_network(inputs)["features"]
                    current_features = self._network(inputs)["features"]
                loss = F.mse_loss(self.projector(reference_features), current_features)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if self.args.get("reproduction_metrics"):
                logging.info("LDC task %s, epoch %s/%s", self._cur_task, epoch + 1, self.ldc_epochs)

    @torch.no_grad()
    def _project_old_prototypes(self, reference_prototypes):
        for cls_index in range(self._known_classes):
            self._protos[cls_index] = self.projector(reference_prototypes[cls_index])

    @torch.no_grad()
    def _fit_sdc(self, train_loader):
        logging.info("Using SDC on task %s", self._cur_task)
        self._network.eval()
        self._old_network.eval()
        network = self._network.module if isinstance(self._network, nn.DataParallel) else self._network
        previous, current = [], []
        # Keep each image and random augmentation aligned across feature spaces.
        for _, inputs, _ in train_loader:
            inputs = inputs.to(self._device)
            previous.append(tensor2numpy(self._old_network.extract_vector(inputs)))
            current.append(tensor2numpy(network.extract_vector(inputs)))
        prototypes = torch.stack(self._protos[:self._known_classes])
        gap = self.displacement(np.concatenate(previous), np.concatenate(current),
                                prototypes.cpu().numpy(), self.args["sigma"])
        self._protos[:self._known_classes] = list((prototypes + prototypes.new_tensor(gap)).unbind())

    def displacement(self, Y1, Y2, embedding_old, sigma):
        distances = cdist(embedding_old, Y1, "sqeuclidean")
        weights = np.exp(-distances / (2 * sigma ** 2)) + 1e-5
        weights /= weights.sum(axis=1, keepdims=True)
        return weights @ (Y2 - Y1)

    def _prototype_loader(self, class_idx):
        dataset = self.data_manager.get_dataset(
            np.arange(class_idx, class_idx + 1), source="train", mode="test", shot=self.shot
        )
        return self._loader(dataset, prototype=True)

    def _build_protos(self):
        for class_idx in range(self._known_classes, self._total_classes):
            vectors, _ = self._extract_vectors(self._prototype_loader(class_idx))
            class_mean = np.mean(vectors, axis=0) # vectors.mean(0)
            self._protos.append(torch.tensor(class_mean).to(self._device))

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        prog_bar = tqdm(range(self.init_epochs))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]

                loss = F.cross_entropy(logits, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if epoch % 25 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.init_epochs,
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.init_epochs,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)

        logging.info(info)

    def _update_representation(self, train_loader, test_loader, optimizer, scheduler):

        prog_bar = tqdm(range(self.epochs))
        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)
                logits = self._network(inputs)["logits"]

                fake_targets = targets - self._known_classes
                loss_clf = F.cross_entropy(
                    logits[:, self._known_classes :], fake_targets
                )
                loss_kd = _KD_loss(
                    logits[:, : self._known_classes],
                    self._old_network(inputs)["logits"],
                    self.distill_temperature,
                )

                loss = self.distill_weight * loss_kd + loss_clf

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                with torch.no_grad():
                    _, preds = torch.max(logits, dim=1)
                    correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                    total += len(targets)

            scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            if epoch % 25 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.epochs,
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.epochs,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)
        logging.info(info)

def _KD_loss(pred, soft, T):
    pred = torch.log_softmax(pred / T, dim=1)
    soft = torch.softmax(soft / T, dim=1)
    return -1 * torch.mul(soft, pred).sum() / pred.shape[0]

