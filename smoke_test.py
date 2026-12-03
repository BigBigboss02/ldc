"""Check the two-task ResNet18 + LwF workflow with NCM, SDC, or LDC.

Only the dataset fixture and test instrumentation are patched. Epochs, loaders,
device selection, metrics, checkpointing and resume use production code.
Synthetic data is offline; --data cifar100 uses/downloads a real-data subset.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, value):
        self.terminal.write(value)
        self.logfile.write(value)
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

    def isatty(self):
        return False


def exercise(options, output_dir, results):
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "LDC_supervised"))
    import main as repo_main
    import trainer
    import models.lwf as lwf
    from models.base import BaseLearner
    from utils import factory
    from utils.data import iCIFAR100

    torch.set_num_threads(options.threads)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if options.device == "cuda" or options.device == "auto" and cuda else "cpu")
    if device.type == "cuda" and not cuda:
        raise RuntimeError("CUDA requested but not available")
    results["environment"].update(
        packages={name: importlib.metadata.version(name) for name in
                  ("torch", "torchvision", "timm", "numpy", "scipy", "Pillow", "tqdm")},
        device=str(device), cuda_available=cuda, torch_cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if cuda else None,
        torch_threads=torch.get_num_threads(),
    )

    def check(name, condition, detail=None):
        entry = results["checks"].setdefault(name, {"passed": True, "count": 0})
        entry["count"] += 1
        if detail is not None:
            entry["detail"] = detail
        if not bool(condition):
            entry["passed"] = False
            raise AssertionError(f"{name}: {detail}")

    for value in (-1, "cpu"):
        args = {"device": [value]}
        trainer._set_device(args)
        check("cpu_device_selector", args["device"][0].type == "cpu")
    probe = BaseLearner({"memory_size": 0, "device": [torch.device("cpu")]})
    probe.args = {"increment": 5}
    truth = np.arange(5)
    metrics = probe._evaluate(truth[:, None], truth)
    check("single_candidate_top5_regression", metrics["top1"] == metrics["top5"] == 100)
    metrics = probe._evaluate(np.array([[1, 0, 2], [0, 1, 2], [0, 1, 2]]), np.arange(3))
    check("topk_membership_counts_once", metrics["top5"] == 100 and metrics["top1"] == 0)

    class ToyNetwork(torch.nn.Module):
        feature_dim = 8

        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(8, 8)

        def forward(self, inputs):
            return {"features": self.layer(inputs)}

    toy = lwf.LwF.__new__(lwf.LwF)
    toy._network, toy._old_network = ToyNetwork(), ToyNetwork()
    toy._device, toy._known_classes = torch.device("cpu"), 2
    toy._protos = [torch.randn(8), torch.randn(8)]
    toy.args, toy.ldc_epochs = {}, 2
    snapshot = {key: value.clone() for key, value in toy._network.state_dict().items()}
    toy._fit_ldc([(None, torch.randn(4, 8), torch.zeros(4, dtype=torch.long))])
    check("ldc_non512_feature_width", toy.projector.weight.shape == (8, 8))
    check("ldc_non512_prototypes_finite", torch.isfinite(torch.stack(toy._protos)).all().item())
    check("ldc_non512_backbone_unchanged", all(torch.equal(value, toy._network.state_dict()[key]) for key, value in snapshot.items()))
    check("ldc_non512_no_backbone_gradients", all(p.grad is None for net in (toy._network, toy._old_network) for p in net.parameters()))

    config = json.loads((ROOT / "LDC_supervised/exps/lwf.json").read_text())
    config.update(prefix="smoke", run_id="smoke", isolate_runs=True,
                  dataset="cifar100", init_cls=5, increment=5, init_epochs=1, epochs=1,
                  ldc_epochs=20, batch_size=20, num_workers=options.num_workers,
                  prototype_num_workers=options.prototype_num_workers, persistent_workers=options.num_workers > 0,
                  seed=[options.seed], device=["0"] if device.type == "cuda" else [-1],
                  memory_size=0, fixed_memory=False, resume=False, model_dir="weights",
                  convnet_type="resnet18", cosine=True, LDC=options.method == "ldc",
                  SDC=options.method == "sdc", ADC=False, NCM=True,
                  reproduction_metrics=str(output_dir / "task_metrics.json"),
                  reproduction_fingerprint=f"smoke-{options.method}-{options.seed}")
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    results["configuration"] = config
    results["scope"] = {"classes": 10, "task_sizes": [5, 5], "train_images": 40, "test_images": 20,
                        "fixture": options.data, "production_workarounds": [],
                        "instrumentation": "Dataset substitution and observing production calls; runtime controls use JSON."}
    state = {"model": None, "task": None, "replay": False, "phase": "train"}

    def download_fixture(data):
        if options.data == "cifar100":
            from torchvision.datasets import CIFAR100
            train = CIFAR100(str(options.data_root), train=True, download=True)
            test = CIFAR100(str(options.data_root), train=False, download=True)

            def subset(dataset, count):
                labels = np.asarray(dataset.targets)
                indices = np.concatenate([np.flatnonzero(labels == cls)[:count] for cls in range(10)])
                return dataset.data[indices].copy(), labels[indices].copy()

            data.train_data, data.train_targets = subset(train, 4)
            data.test_data, data.test_targets = subset(test, 2)
        else:
            rng = np.random.default_rng(options.seed)

            def synthetic(count):
                labels = np.repeat(np.arange(10, dtype=np.int64), count)
                images = rng.integers(0, 160, (len(labels), 32, 32, 3), dtype=np.uint8)
                for index, cls in enumerate(labels):
                    images[index, :, :, int(cls % 3)] = 170 + int(cls) * 8
                    images[index, int(cls) * 2:int(cls) * 2 + 4, :, :] = 255
                return images, labels

            data.train_data, data.train_targets = synthetic(4)
            data.test_data, data.test_targets = synthetic(2)
        data.class_order = list(range(10))
        state["original_targets"] = (data.train_targets.copy(), data.test_targets.copy())
        check("fixture_sample_counts", len(data.train_targets) == 40 and len(data.test_targets) == 20)

    original_factory = factory.get_model
    original_incremental = lwf.LwF.incremental_train
    original_fit = lwf.LwF._fit_ldc
    original_fit_sdc = lwf.LwF._fit_sdc
    original_displacement = lwf.LwF.displacement
    original_after = lwf.LwF.after_task
    original_eval = lwf.LwF.eval_task
    original_sgd = torch.optim.SGD.step
    original_adam = torch.optim.Adam.step
    original_mse = torch.nn.functional.mse_loss

    def capture_model(*args, **kwargs):
        model = original_factory(*args, **kwargs)
        state["model"] = model
        check("feature_width", model.feature_dim == 512)
        return model

    def optimizer_step(original, name, optimizer, *args, **kwargs):
        check("resume_does_not_train", not state["replay"])
        parameters = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        check(name + "_has_gradients", bool(parameters))
        check(name + "_finite_gradients", all(torch.isfinite(p.grad).all().item() for p in parameters))
        if name == "projector":
            model = state["model"]
            check("ldc_backbones_have_no_gradients", all(p.grad is None for net in (model._network, model._old_network) for p in net.parameters()))
        before = [p.detach().clone() for p in parameters]
        result = original(optimizer, *args, **kwargs)
        check(name + "_updates_parameters", any(not torch.equal(a, b) for a, b in zip(before, parameters)))
        task = state["task"]
        task[name + "_steps"] = task.get(name + "_steps", 0) + 1
        return result

    def mse_loss(*args, **kwargs):
        value = original_mse(*args, **kwargs)
        check("finite_ldc_loss", torch.isfinite(value).item())
        state["task"].setdefault("ldc_training_losses", []).append(float(value.detach().cpu()))
        if "ldc_fixed_loss_before" not in state["task"]:
            old, new = state["probe_features"]
            with torch.no_grad():
                loss = original_mse(state["model"].projector(old), new)
            state["task"]["ldc_fixed_loss_before"] = float(loss.cpu())
        return value

    def fit_ldc(model, loader):
        check("resume_skips_ldc", not state["replay"])
        states = [{key: value.detach().clone() for key, value in net.state_dict().items()}
                  for net in (model._network, model._old_network)]
        old_prototypes = torch.stack(model._protos[:model._known_classes]).detach().clone()
        dataset = model.data_manager.get_dataset(np.arange(model._known_classes, model._total_classes), source="train", mode="test")
        inputs = torch.stack([dataset[i][1] for i in range(len(dataset))]).to(device)
        model._network.eval()
        model._old_network.eval()
        with torch.no_grad():
            state["probe_features"] = (model._old_network(inputs)["features"], model._network(inputs)["features"])

        def observe(module, args, output):
            check("ldc_features_detached", not output["features"].requires_grad)
            check("ldc_backbones_eval", not module.training)

        handles = [net.register_forward_hook(observe) for net in (model._network, model._old_network)]
        try:
            result = original_fit(model, loader)
        finally:
            for handle in handles:
                handle.remove()
        check("ldc_backbone_state_unchanged", all(torch.equal(value, net.state_dict()[key])
              for net, snapshot in zip((model._network, model._old_network), states) for key, value in snapshot.items()))
        old, new = state["probe_features"]
        with torch.no_grad():
            after = float(original_mse(model.projector(old), new).cpu())
            expected = model.projector(old_prototypes)
        state["task"]["ldc_fixed_loss_after"] = after
        check("ldc_fixed_loss_reduced", after < state["task"]["ldc_fixed_loss_before"])
        actual = torch.stack(model._protos[:model._known_classes])
        check("old_prototypes_compensated", torch.allclose(actual, expected, rtol=1e-4, atol=1e-5),
              {"max_absolute_error": float((actual - expected).abs().max().cpu()), "rtol": 1e-4, "atol": 1e-5})
        check("projector_dynamic_width", model.projector.in_features == model.feature_dim == model.projector.out_features)
        return result

    def fit_sdc(model, loader):
        check("resume_skips_sdc", not state["replay"])
        pending_inputs = []

        def record_old(module, arguments):
            check("sdc_backbone_eval", not module.training)
            pending_inputs.append(arguments[0])

        def check_new(module, arguments):
            check("sdc_backbone_eval", not module.training)
            check("sdc_uses_aligned_batches", bool(pending_inputs) and
                  pending_inputs.pop(0) is arguments[0])

        handles = (model._old_network.convnet.register_forward_pre_hook(record_old),
                   model._network.convnet.register_forward_pre_hook(check_new))
        try:
            original_fit_sdc(model, loader)
        finally:
            for handle in handles:
                handle.remove()
        check("sdc_all_old_batches_paired", not pending_inputs)

    def displacement(model, old, new, prototypes, sigma):
        check("sdc_feature_shapes", old.shape == new.shape == (20, model.feature_dim))
        distances = np.sum((old.astype(np.float64)[None, :, :] - prototypes[:, None, :]) ** 2, axis=2)
        weights = np.exp(-distances / (2 * sigma ** 2)) + 1e-5
        expected = (weights[:, :, None] * (new - old)[None, :, :]).sum(axis=1) / weights.sum(axis=1, keepdims=True)
        actual = original_displacement(model, old, new, prototypes, sigma)
        check("sdc_weighted_displacement_matches_reference", np.allclose(actual, expected, atol=1e-8))
        check("sdc_displacement_is_finite_and_nonzero", np.isfinite(actual).all() and np.any(actual != 0))
        state["expected_sdc"] = prototypes + actual
        return actual

    def incremental(model, manager):
        task = {"task_index": model._cur_task + 1}
        state["replay"] = state["phase"] == "replay" or state["phase"] == "partial" and task["task_index"] == 0
        state["task"] = task
        result_key = {"train": "tasks", "replay": "resume_tasks", "partial": "partial_resume_tasks"}[state["phase"]]
        results[result_key].append(task)
        previous = torch.stack(model._protos) if model._protos else None
        order = np.random.RandomState(options.seed).permutation(10).tolist()
        check("class_order_matches_seed", manager._class_order == order)
        for mapped, original in zip((manager._train_targets, manager._test_targets), state["original_targets"]):
            check("raw_and_mapped_class_ids_agree", np.array_equal(np.asarray(order)[mapped], original))
        started = time.perf_counter()
        result = original_incremental(model, manager)
        if device.type == "cuda":
            torch.cuda.synchronize()
        task.update(elapsed_seconds=time.perf_counter() - started, total_classes=model._total_classes,
                    prototype_shape=list(torch.stack(model._protos).shape))
        check("json_batch_size_honored", model.train_loader.batch_size == 20)
        check("json_workers_honored", model.train_loader.num_workers == options.num_workers)
        check("json_persistent_workers_honored", model.train_loader.persistent_workers == (options.num_workers > 0))
        check("finite_prototypes", torch.isfinite(torch.stack(model._protos)).all().item())
        check("no_exemplars", model.exemplar_size == 0)
        check("test_set_covers_all_seen_classes",
              np.array_equal(np.unique(model.test_loader.dataset.labels), np.arange(model._total_classes)))
        if previous is not None and not state["replay"]:
            old_prototypes = torch.stack(model._protos[:len(previous)])
            if options.method == "baseline":
                check("baseline_keeps_old_prototypes", torch.equal(previous, old_prototypes))
            elif options.method == "sdc":
                check("sdc_updates_old_prototypes", not torch.equal(previous, old_prototypes))
                check("sdc_applies_displacement", np.allclose(old_prototypes.cpu().numpy(), state["expected_sdc"], atol=1e-6))
        start_class = model._known_classes
        for cls in range(start_class, model._total_classes):
            dataset = manager.get_dataset(np.arange(cls, cls + 1), source="train", mode="test")
            inputs = torch.stack([dataset[i][1] for i in range(len(dataset))]).to(device)
            model._network.eval()
            with torch.no_grad():
                expected = model._network.extract_vector(inputs).cpu().numpy().mean(axis=0)
            check("new_prototype_matches_mapped_class", np.allclose(
                model._protos[cls].cpu().numpy(), expected, atol=1e-5, rtol=1e-4))
        if state["replay"]:
            check("resume_has_no_updates", task.get("backbone_steps", 0) == task.get("projector_steps", 0) == 0)
        else:
            check("json_backbone_epochs_honored", task.get("backbone_steps", 0) == 1)
            projector_steps = 20 if model._cur_task and options.method == "ldc" else 0
            check("json_ldc_epochs_honored", task.get("projector_steps", 0) == projector_steps)
        return result

    def evaluate(model):
        metrics, secondary = original_eval(model)
        prediction, truth = model._eval_ncm(model.test_loader, model._protos)
        check("ncm_top5_shape", prediction.shape == (len(truth), min(5, model._total_classes)))
        expected_top5 = np.around((prediction == truth[:, None]).any(axis=1).mean() * 100, decimals=2)
        check("ncm_top5_correct", metrics["top5"] == expected_top5)
        check("metrics_valid", 0 <= metrics["top1"] <= metrics["top5"] <= 100)
        check("grouped_metrics_finite", all(math.isfinite(value) for value in metrics["grouped"].values()))
        state["task"]["evaluation"] = {key: float(metrics[key]) for key in ("top1", "top5")}
        return metrics, secondary

    def after_task(model):
        result = original_after(model)
        # Probes instantiate a new model and iterate loaders. Preserve the live
        # Torch RNG so the probes do not change the next task.
        with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
            probe_checkpoint(model)
        return result

    def probe_checkpoint(model):
        check("snapshot_frozen", all(not p.requires_grad for p in model._old_network.parameters()))
        path = Path(model.args["model_dir"]) / f"cifar100_lwf_5_5_{model._cur_task}.pkl"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        check("checkpoint_complete", all(key in payload for key in (
            "config", "prototypes", "projector_state_dict", "optimizer_state_dict", "scheduler_state_dict", "rng_state", "task_result")))
        check("checkpoint_has_training_state", payload["optimizer_state_dict"] is not None and payload["scheduler_state_dict"] is not None)
        restored = original_factory(model.args["model_name"], copy.deepcopy(model.args))
        for task_index in range(model._cur_task + 1):
            classes = model.args["init_cls"] + task_index * model.args["increment"]
            restored._network.update_fc(classes, task_index)
        restored._network.to(device).eval()
        restored.data_manager = model.data_manager
        restored.test_loader = model.test_loader
        restored.load_checkpoint(path, restore_counters=True)
        check("checkpoint_prototypes_restored", torch.equal(torch.stack(model._protos), torch.stack(restored._protos)))
        check("checkpoint_counters_restored", restored._known_classes == model._known_classes and restored._cur_task == model._cur_task)
        _, inputs, _ = next(iter(model.test_loader))
        inputs = inputs.to(device)
        with torch.no_grad():
            check("checkpoint_logits_identical", torch.equal(model._network(inputs)["logits"], restored._network(inputs)["logits"]))
        expected, truth = model._eval_ncm(model.test_loader, model._protos)
        actual, _ = restored._eval_ncm(model.test_loader, restored._protos)
        check("checkpoint_ncm_identical", np.array_equal(expected, actual))
        small_prediction, small_truth = model._eval_ncm(model.test_loader, model._protos[:3])
        check("ncm_fewer_than_five_classes", small_prediction.shape == (len(small_truth), 3))
        with patch.dict(restored.args, reproduction_fingerprint="incompatible"):
            try:
                restored.load_checkpoint(path)
            except ValueError as error:
                check("checkpoint_fingerprint_mismatch_rejected", "fingerprint" in str(error))
            else:
                check("checkpoint_fingerprint_mismatch_rejected", False)
        restored.args["seed"] += 1
        try:
            restored.load_checkpoint(path)
        except ValueError as error:
            check("checkpoint_config_mismatch_rejected", "seed" in str(error))
        else:
            check("checkpoint_config_mismatch_rejected", False)
        if model._cur_task and options.method == "ldc":
            check("checkpoint_projector_restored", all(torch.equal(value, restored.projector.state_dict()[key]) for key, value in model.projector.state_dict().items()))
        else:
            check("checkpoint_has_no_projector", payload["projector_state_dict"] is None)
        check("checkpoint_exact_task_metrics", payload["task_result"] == model._task_result)
        state["task"]["evaluation"] = {"top1": model._task_result["ncm_top1"], "top5": model._task_result["ncm_top5"]}
        state["task"].update(checkpoint=str(path), checkpoint_bytes=path.stat().st_size)

    def invoke(path):
        with patch.object(sys, "argv", ["main.py", "--config", str(path)]):
            repo_main.main()

    previous_cwd = Path.cwd()
    started = time.perf_counter()
    try:
        os.chdir(output_dir)
        with ExitStack() as stack:
            for target, name, value in (
                (iCIFAR100, "download_data", download_fixture), (factory, "get_model", capture_model),
                (lwf.LwF, "incremental_train", incremental), (lwf.LwF, "_fit_ldc", fit_ldc),
                (lwf.LwF, "_fit_sdc", fit_sdc), (lwf.LwF, "displacement", displacement),
                (lwf.LwF, "eval_task", evaluate), (lwf.LwF, "after_task", after_task),
                (torch.nn.functional, "mse_loss", mse_loss),
                (torch.optim.SGD, "step", lambda self, *a, **kw: optimizer_step(original_sgd, "backbone", self, *a, **kw)),
                (torch.optim.Adam, "step", lambda self, *a, **kw: optimizer_step(original_adam, "projector", self, *a, **kw)),
            ):
                stack.enter_context(patch.object(target, name, value))
            invoke(config_path)
            check("two_tasks_completed", len(results["tasks"]) == 2)
            trained = state["model"]
            expected = torch.stack(trained._protos).detach().clone()
            original_metrics = json.loads(Path(config["reproduction_metrics"]).read_text())
            replay_metrics = output_dir / "replay_task_metrics.json"
            resume_config = dict(config, resume=True, isolate_runs=False, model_dir=trained.args["model_dir"],
                                 reproduction_metrics=str(replay_metrics))
            resume_path = output_dir / "resume_config.json"
            resume_path.write_text(json.dumps(resume_config, indent=2) + "\n", encoding="utf-8")
            state["phase"] = "replay"
            invoke(resume_path)
            check("resume_two_tasks_completed", len(results["resume_tasks"]) == 2)
            check("resume_final_prototypes_identical", torch.equal(expected, torch.stack(state["model"]._protos)))
            check("resume_recovers_exact_metrics_and_timings", json.loads(replay_metrics.read_text()) == original_metrics)
            # Resume from a completed first task with the second checkpoint absent.
            # Copy only our fixture checkpoint; preserve the original training run.
            partial_dir = output_dir / "partial_weights"
            partial_dir.mkdir(parents=True, exist_ok=True)
            first_path = Path(trained.args["model_dir"]) / "cifar100_lwf_5_5_0.pkl"
            shutil.copy2(first_path, partial_dir / first_path.name)
            partial_metrics = output_dir / "partial_task_metrics.json"
            partial_config = dict(config, resume=True, isolate_runs=False, model_dir=str(partial_dir),
                                  reproduction_metrics=str(partial_metrics))
            partial_path = output_dir / "partial_resume_config.json"
            partial_path.write_text(json.dumps(partial_config, indent=2) + "\n", encoding="utf-8")
            state["phase"] = "partial"
            invoke(partial_path)
            partial = results["partial_resume_tasks"]
            check("partial_resume_skips_completed_task", partial[0].get("backbone_steps", 0) == partial[0].get("projector_steps", 0) == 0)
            check("partial_resume_trains_missing_task", partial[1].get("backbone_steps") == 1
                  and partial[1].get("projector_steps", 0) == (20 if options.method == "ldc" else 0))
            check("partial_resume_saves_missing_checkpoint", (partial_dir / "cifar100_lwf_5_5_1.pkl").is_file())
            check("partial_resume_final_prototypes_identical", torch.equal(expected, torch.stack(state["model"]._protos)))
            check("partial_resume_final_accuracy_identical",
                  partial[1]["evaluation"] == results["tasks"][1]["evaluation"])
            check("partial_resume_recovers_exact_previous_task_record",
                  json.loads(partial_metrics.read_text())["tasks"][0] == original_metrics["tasks"][0])
        results["pipeline_elapsed_seconds"] = time.perf_counter() - started
    finally:
        os.chdir(previous_cwd)
        logging.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--method", choices=("baseline", "sdc", "ldc"), default="ldc")
    parser.add_argument("--data", choices=("synthetic", "cifar100"), default="synthetic")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "smoke_artifacts" / "postfix")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".cache" / "cifar100")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prototype-num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1993)
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    if options.threads < 1 or options.num_workers < 0 or options.prototype_num_workers < 0:
        parser.error("threads must be positive and num-workers nonnegative")
    output_dir = options.output_dir.resolve()
    options.data_root = options.data_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform()},
               "tasks": [], "resume_tasks": [], "partial_resume_tasks": [], "checks": {},
               "limitations": ["Tiny execution test; no benchmark accuracy claim.",
                               "Task-boundary replay tested; exact mid-epoch continuation not implemented."]}
    started = time.perf_counter()
    with (output_dir / "smoke.log").open("w", encoding="utf-8") as logfile:
        with redirect_stdout(Tee(sys.stdout, logfile)), redirect_stderr(Tee(sys.stderr, logfile)):
            try:
                exercise(options, output_dir, results)
                results["status"] = "passed"
            except Exception as error:
                results["status"] = "failed"
                results["failure"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
                traceback.print_exc()
            finally:
                results.update(elapsed_seconds=time.perf_counter() - started,
                               completed_at_utc=datetime.now(timezone.utc).isoformat(),
                               check_groups=len(results["checks"]),
                               assertion_count=sum(item["count"] for item in results["checks"].values()))
                (output_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print(f"Smoke test {results['status']}: {results['assertion_count']} assertions; results: {output_dir / 'results.json'}")
    return 0 if results["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
