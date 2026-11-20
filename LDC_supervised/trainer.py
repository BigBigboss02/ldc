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
    logs_name = (Path("logs") / args["model_name"] / args["dataset"] /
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
    )
    model = factory.get_model(args["model_name"], args)

    cnn_curve, nme_curve, maha_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}, {"top1": [], "top5": []}
    for task in range(data_manager.nb_tasks):
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager)
        cnn_accy, nme_accy = model.eval_task()
        model.after_task()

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
