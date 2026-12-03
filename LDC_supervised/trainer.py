import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import json
import random
import time
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def train(args):
    # Keep the caller's configuration intact across seeds and repeated calls.
    base_args = copy.deepcopy(args)
    seeds = base_args["seed"]
    seeds = seeds if isinstance(seeds, list) else [seeds]
    run_id = base_args.get("run_id")
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]
    if Path(run_id).name != run_id or run_id in (".", "..") or "/" in run_id or "\\" in run_id:
        raise ValueError("run_id must be a single directory name")
    for seed in seeds:
        run_args = copy.deepcopy(base_args)
        run_args["seed"] = seed
        run_args["run_id"] = run_id
        # Legacy resume=True expects model_dir to point directly at checkpoints.
        isolate = run_args.get("isolate_runs", True) and not run_args.get("resume", False)
        if isolate:
            run_args["model_dir"] = str(Path(base_args["model_dir"]) / run_id / ("seed_" + str(seed))) + os.sep
        _train(run_args)


def _train(args):
    init_cls = 0 if args["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = (Path(args.get("log_dir", "logs")) / args["model_name"] / args["dataset"] /
                 str(init_cls) / str(args["increment"]) / args["run_id"] /
                 ("seed_" + str(args["seed"])))
    logs_name.mkdir(parents=True, exist_ok=True)
    logfilename = logs_name / ("{}_{}_{}.log".format(
        args["prefix"], args["seed"], args["convnet_type"]))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[logging.FileHandler(filename=logfilename), logging.StreamHandler(sys.stdout)],
        force=True,
    )

    _set_random(args["seed"])
    #_set_random()
    _set_device(args)
    args["model_dir"] = str(Path(args["model_dir"]).resolve()) + os.sep
    if args.get("data_root") is not None:
        args["data_root"] = str(Path(args["data_root"]).resolve())
    checkpoint_dir = Path(args["model_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if not args.get("resume", False) and any(checkpoint_dir.glob("*.pkl")):
        raise FileExistsError("Checkpoint directory is not empty; choose a new run_id or use resume=True")
    resolved_config = copy.deepcopy(args)
    resolved_config["isolate_runs"] = False
    config_name = ("resume_config_" + args["run_id"] + ".json") if args.get("resume", False) else "config.json"
    (checkpoint_dir / config_name).write_text(
        json.dumps(resolved_config, indent=2, default=str) + "\n", encoding="utf-8")
    print_args(args)
    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        data_root=args.get("data_root"),
    )
    model = factory.get_model(args["model_name"], args)
    metrics_path = args.get("reproduction_metrics")
    if args.get("reproduction_full_dataset"):
        _check_full_cifar100(data_manager)
    if metrics_path:
        if not args.get("reproduction_fingerprint"):
            raise ValueError("Reproduction metrics require a checkpoint fingerprint")
        if not args["NCM"]:
            raise ValueError("Reproduction metrics require NCM evaluation")
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        _check_reproduction_checkpoints(model, data_manager)
        metrics = {"class_order": data_manager._class_order, "tasks": []}

    cnn_curve, nme_curve, maha_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}, {"top1": [], "top5": []}
    for task in range(data_manager.nb_tasks):
        started = time.perf_counter()
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager)
        if metrics_path and model._loaded_checkpoint:
            # The saved RNG already includes evaluation. Recover the original metrics
            # and leave the RNG in the same state as an uninterrupted run.
            row = model._task_result
            logging.info("Replayed NCM task %s/%s: %.2f%%",
                         row["task"], data_manager.nb_tasks, row["ncm_top1"])
            cnn_accy = {"grouped": {"total": row["ncm_top1"]}, "top1": row["ncm_top1"]}
            nme_accy = None
        else:
            if metrics_path and not torch.isfinite(torch.stack(model._protos)).all().item():
                raise ValueError(f"Non-finite reproduction prototypes for task {task + 1}")
            cnn_accy, nme_accy = model.eval_task()
            if metrics_path:
                row = {
                    "task": task + 1,
                    "seen_classes": model._total_classes,
                    "ncm_top1": float(cnn_accy["top1"]),
                    "ncm_top5": float(cnn_accy["top5"]),
                    "duration_seconds": time.perf_counter() - started,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
                model._validate_task_result(row)
                model._task_result = row
        model.after_task()
        if metrics_path:
            metrics["tasks"].append(row)
            temporary = metrics_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(metrics_path)
            logging.info("NCM task %s/%s complete: %.2f%%", task + 1,
                         data_manager.nb_tasks, row["ncm_top1"])

        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_curve["top1"].append(cnn_accy["top1"])

            nme_curve["top1"].append(nme_accy["top1"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
        else:
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))

            cnn_curve["top1"].append(cnn_accy["top1"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))


def _check_full_cifar100(manager):
    if manager.dataset_name != "cifar100" or sorted(manager._class_order) != list(range(100)):
        raise ValueError("Reproduction requires all 100 CIFAR-100 classes")
    if manager.nb_tasks != 10 or any(manager.get_task_size(task) != 10 for task in range(10)):
        raise ValueError("Reproduction requires ten tasks of ten classes")
    for split, samples_per_class in (("train", 500), ("test", 100)):
        data = getattr(manager, f"_{split}_data")
        targets = getattr(manager, f"_{split}_targets")
        counts = np.bincount(targets, minlength=100)
        if len(data) != 100 * samples_per_class or not np.array_equal(counts, np.full(100, samples_per_class)):
            raise ValueError(f"Reproduction requires the full CIFAR-100 {split} split")


def _check_reproduction_checkpoints(model, manager):
    directory = Path(model.args["model_dir"])
    expected = [Path(f"{model._checkpoint_prefix()}_{task}.pkl") for task in range(manager.nb_tasks)]
    found = set(directory.glob("*.pkl"))
    if found != set(expected[:len(found)]):
        raise ValueError(f"Checkpoint sequence is incompatible or has gaps: {directory}")


def _set_device(args):
    requested = args["device"]
    requested = requested if isinstance(requested, (list, tuple)) else [requested]
    if not requested:
        raise ValueError("At least one device must be configured")
    devices = []
    for value in requested:
        if isinstance(value, torch.device):
            device = value
        elif str(value).lower() in ("cpu", "-1"):
            device = torch.device("cpu")
        else:
            name = str(value)
            device = torch.device(name if name.startswith("cuda") else "cuda:" + name)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Only CPU and CUDA devices are supported")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; configure device: [-1] for CPU")
        devices.append(device)
    if len(devices) > 1 and any(device.type != "cuda" for device in devices):
        raise ValueError("Multiple devices must all be CUDA GPUs")
    args["device"] = devices


def _set_random(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
