"""Run and monitor the fixed supervised CIFAR-100 reproduction on Linux."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "LDC_supervised"
OUTPUT = ROOT / "outputs" / "reproduction"
METHODS = ("baseline", "sdc", "ldc")
SOURCE_ANCHORED = "ldc_source_anchored"
SOURCE_ANCHORED_BATCH = "source_anchored"
SEEDS = (1993, 1994, 1995, 1996, 1997)
RUNS = [(method, seed) for method in METHODS for seed in SEEDS]
TASKS = 10
SCHEMA = 1
EPOCH_PATTERN = re.compile(r"Task (\d+), Epoch (\d+)/(\d+)")
LDC_EPOCH_PATTERN = re.compile(r"LDC task (\d+), epoch (\d+)/(\d+)")
LEARNING_PATTERN = re.compile(r"Learning on (\d+)-(\d+)")
RESTORE_PATTERN = re.compile(r"Restored completed task (\d+)")
PROJECTION_PATTERN = re.compile(r"Using (LDC|SDC)")
TASK_COMPLETE_PATTERN = re.compile(r"NCM task (\d+)/\d+ complete")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_dir(method, seed):
    return OUTPUT / "runs" / method / str(seed)


def config_for(method, seed):
    destination = run_dir(method, seed)
    config = {
        "prefix": "table1",
        "run_id": f"{method}_{seed}",
        "dataset": "cifar100",
        "data_root": str(TRAINER / "data"),
        "reproduction_full_dataset": True,
        "reproduction_metrics": str(destination / "metrics.json"),
        "model_name": "lwf",
        "convnet_type": "resnet18",
        "memory_size": 0,
        "fixed_memory": False,
        "shuffle": True,
        "cosine": True,
        "seed": [seed],
        "device": ["0"],
        "init_cls": 10,
        "increment": 10,
        "batch_size": 128,
        "init_epochs": 200,
        "epochs": 100,
        "init_lr": 0.1,
        "lrate": 0.05,
        "momentum": 0.9,
        "init_weight_decay": 0.0005,
        "weight_decay": 0.0002,
        "init_milestones": [60, 120, 160],
        "milestones": [45, 90],
        "lr_decay": 0.1,
        "distill_weight": 10,
        "distill_temperature": 2,
        "ldc_lr": 0.001,
        "ldc_epochs": 20,
        "sigma": 0.3,
        "adv_epoch": 3,
        "alpha": 25,
        "sample_limit": 100,
        "num_workers": 4,
        "prototype_num_workers": 0,
        "persistent_workers": True,
        "NCM": True,
        "ADC": False,
        "SDC": method == "sdc",
        "LDC": method in ("ldc", SOURCE_ANCHORED),
        "model_dir": str(destination / "checkpoints"),
        "isolate_runs": False,
    }
    if method == SOURCE_ANCHORED:
        config["ldc_source_anchored"] = True
    return config


def batch_paths(source_anchored):
    directory = OUTPUT / SOURCE_ANCHORED_BATCH if source_anchored else OUTPUT
    return directory / "status.json", directory / "batch.log"


def selected_runs(source_anchored):
    return [(SOURCE_ANCHORED, seed) for seed in SEEDS] if source_anchored else RUNS


def command(config_path):
    return [sys.executable, "-u", str(TRAINER / "main.py"), "--config", str(config_path)]


def provenance():
    import numpy as np
    import torch
    import torchvision

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU must be visible. Run from the server shell with GPU access.")
    (torch.ones(1, device="cuda") + 1).item()
    gpu = torch.cuda.get_device_properties(0)
    source_paths = [*TRAINER.rglob("*.py"), TRAINER / "exps" / "lwf.json"]
    source = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(source_paths)}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    cifar = torchvision.datasets.CIFAR100
    cache = TRAINER / "data"
    dataset = cache / cifar.base_folder
    expected = dict(cifar.train_list + cifar.test_list)
    expected[cifar.meta["filename"]] = cifar.meta["md5"]
    if any(not (dataset / name).is_file() for name in expected):
        cifar(cache, train=True, download=True)
    data_hashes = {}
    for name, md5 in expected.items():
        path = dataset / name
        if not torchvision.datasets.utils.check_integrity(str(path), md5):
            raise RuntimeError(f"CIFAR-100 integrity check failed: {path}")
        data_hashes[name] = sha256(path)
    packages = dict(sorted(
        (distribution.metadata["Name"], distribution.version)
        for distribution in importlib.metadata.distributions()
    ))
    return {
        "execution": {
            "python": platform.python_version(),
            "packages": packages,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": gpu.name,
            "gpu_uuid": str(getattr(gpu, "uuid", "")),
            "gpu_memory_bytes": gpu.total_memory,
        },
        "cifar100_sha256": data_hashes,
        "source_sha256": source,
        "git_revision": revision,
    }, {seed: np.random.RandomState(seed).permutation(100).tolist() for seed in SEEDS}


def checkpoints(destination):
    return [destination / "checkpoints" / f"cifar100_lwf_10_10_{index}.pkl"
            for index in range(TASKS)]


def valid_metrics(value, expected_order):
    if value.get("class_order") != expected_order:
        raise ValueError("Recorded class order does not match the seed's class order")
    rows = value.get("tasks")
    if not isinstance(rows, list) or len(rows) != TASKS:
        raise ValueError(f"Expected {TASKS} complete task results")
    for task, row in enumerate(rows, 1):
        accuracy = row["ncm_top1"]
        elapsed = row["duration_seconds"]
        if (row["task"] != task or row["seen_classes"] != task * 10
                or not math.isfinite(accuracy) or not 0 <= accuracy <= 100
                or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError(f"Invalid result for task {task}")
    return rows


def verify_completed(destination, method, seed, metadata):
    marker = read_json(destination / "complete.json")
    metrics_path = destination / "metrics.json"
    if (marker.get("schema_version") != SCHEMA or marker.get("method") != method
            or marker.get("seed") != seed or marker.get("fingerprint") != metadata["fingerprint"]
            or marker.get("metrics_sha256") != sha256(metrics_path)):
        raise ValueError("Completion marker or metrics have changed")
    rows = valid_metrics(read_json(metrics_path), metadata["expected_class_order"])
    if (valid_metrics(marker, metadata["expected_class_order"]) != rows
            or marker.get("duration_seconds") != sum(row["duration_seconds"] for row in rows)):
        raise ValueError("Completion marker disagrees with recorded task metrics")
    paths = checkpoints(destination)
    if marker.get("checkpoints_sha256") != {path.name: sha256(path) for path in paths}:
        raise ValueError("Completed checkpoint hashes do not match")
    return marker


def proc_identity(pid):
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] in {"Z", "X"}:
            return None
        return {"pid": pid, "boot_id": boot, "start_ticks": int(stat[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def is_alive(identity):
    return bool(identity) and proc_identity(identity["pid"]) == identity


@contextmanager
def launch_lock():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A reproduction runner or its training process already holds the lock.") from error
        yield lock.fileno()


class Batch:
    def __init__(self, lock_fd, resume, source_anchored=False):
        self.lock_fd = lock_fd
        self.resume = resume
        self.source_anchored = source_anchored
        self.runs = selected_runs(source_anchored)
        self.status_path, self.log_path = batch_paths(source_anchored)
        self.child = None
        self.stop_signal = None
        self.state = {
            "phase": "preflight",
            "status": "running",
            "runner": proc_identity(os.getpid()),
            "runner_command": [sys.executable, *sys.argv],
            "started_at": now(),
            "batch_log": str(self.log_path),
        }

    def save(self, **updates):
        self.state.update(updates, last_progress_at=now())
        write_json(self.status_path, self.state)

    def log(self, message, attempt=None):
        print(message, flush=True)
        print(message, file=self.batch_log, flush=True)
        if attempt is not None:
            print(message, file=attempt, flush=True)

    def signal(self, signum, _frame):
        self.stop_signal = signum
        if self.child is not None and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, signum)
            except ProcessLookupError:
                pass

    def check_interrupt(self):
        if self.stop_signal is not None:
            raise InterruptedError(f"Runner received {signal.Signals(self.stop_signal).name}")

    def progress(self, line):
        if match := EPOCH_PATTERN.search(line):
            task, epoch, epochs = map(int, match.groups())
            update = {"task": task + 1, "epoch": epoch, "epoch_total": epochs, "epoch_stage": "LwF",
                      "stage": "LwF training"}
        elif match := LDC_EPOCH_PATTERN.search(line):
            task, epoch, epochs = map(int, match.groups())
            update = {"task": task + 1, "epoch": epoch, "epoch_total": epochs, "epoch_stage": "LDC",
                      "stage": "LDC compensation"}
        elif match := LEARNING_PATTERN.search(line):
            first_class = int(match[1])
            update = {"task": first_class // 10 + 1, "epoch": None, "epoch_total": None, "stage": "starting task"}
        elif match := RESTORE_PATTERN.search(line):
            update = {"task": int(match[1]) + 1, "epoch": None, "epoch_total": None, "stage": "restored task boundary"}
        elif match := PROJECTION_PATTERN.search(line):
            update = {"stage": f"{match[1]} compensation"}
        elif match := TASK_COMPLETE_PATTERN.search(line):
            update = {"task": int(match[1]), "stage": "task checkpoint saved"}
        else:
            return
        if any(self.state.get(key) != value for key, value in update.items()):
            self.save(**update)

    def invoke(self, argv, attempt_log=None, training=False):
        self.check_interrupt()
        self.child = subprocess.Popen(
            argv, cwd=TRAINER if training else ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1, start_new_session=True,
            pass_fds=(self.lock_fd,),
        )
        try:
            if self.stop_signal is not None:
                self.signal(self.stop_signal, None)
            self.save(child=proc_identity(self.child.pid))
            with self.child.stdout as stream:
                for line in stream:
                    line = line.rstrip("\r\n")
                    self.log(line, attempt_log)
                    if training:
                        self.progress(line)
            return self.child.wait()
        finally:
            if self.child.poll() is None:
                try:
                    os.killpg(self.child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                self.child.wait()
            self.state["child_exit_code"] = self.child.returncode
            self.child = None
            self.save(child=None)

    def prepare(self, method, seed, source, order):
        destination = run_dir(method, seed)
        config = config_for(method, seed)
        identity = {
            "schema_version": SCHEMA, "method": method, "seed": seed,
            "config": config, "expected_class_order": order, **source,
        }
        signature = fingerprint({key: value for key, value in identity.items() if key != "git_revision"})
        metadata = {**identity, "fingerprint": signature}
        metadata_path = destination / "metadata.json"
        config_path = destination / "config.json"
        if metadata_path.exists():
            prior = read_json(metadata_path)
            if prior.get("fingerprint") != signature or fingerprint({
                key: value for key, value in prior.items() if key not in {"fingerprint", "git_revision"}
            }) != signature:
                raise ValueError(f"Incompatible configuration, source, or environment for {method}/{seed}")
            metadata = prior
        else:
            if destination.exists() and any(
                entry.name != "metadata.json.tmp" for entry in destination.iterdir()
            ):
                raise ValueError(f"Existing run has no provenance metadata: {destination}")
            destination.mkdir(parents=True, exist_ok=True)
            write_json(metadata_path, metadata)
        resolved = {**config, "reproduction_fingerprint": signature, "resume": False}
        if config_path.exists() and read_json(config_path) != resolved:
            raise ValueError(f"Resolved run configuration has changed: {config_path}")
        if not config_path.exists():
            write_json(config_path, resolved)
        return destination, resolved, metadata

    def train_one(self, method, seed, destination, config, metadata):
        attempts = destination / "attempts"
        attempts.mkdir(exist_ok=True)
        attempt = attempts / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        attempt.mkdir()
        config_path = attempt / "config.json"
        log_path = attempt / "train.log"
        resume = self.resume and any(path.is_file() for path in checkpoints(destination))
        existing = set((destination / "checkpoints").glob("*.pkl"))
        if existing - set(checkpoints(destination)):
            raise ValueError(f"Unexpected checkpoints in {destination / 'checkpoints'}")
        write_json(config_path, {**config, "resume": resume, "log_dir": str(attempt / "trainer_logs")})
        argv = command(config_path)
        info = {"started_at": now(), "command": argv, "resume": resume, "log": str(log_path)}
        write_json(attempt / "status.json", info)
        self.save(phase="training", run_started_at=info["started_at"], run_log=str(log_path), child_exit_code=None)
        self.log(f"[{now()}] {'Resuming' if resume else 'Starting'} {method}/{seed}. Log: {log_path}")
        try:
            with log_path.open("a", encoding="utf-8") as log:
                code = self.invoke(argv, log, training=True)
            self.check_interrupt()
            if code != 0:
                raise RuntimeError(f"Training failed for {method}/{seed} (exit {code}). See {log_path}")
            metrics_path = destination / "metrics.json"
            metrics = read_json(metrics_path)
            rows = valid_metrics(metrics, metadata["expected_class_order"])
            marker = {
                "schema_version": SCHEMA, "method": method, "seed": seed,
                "fingerprint": metadata["fingerprint"],
                "class_order": metrics["class_order"], "tasks": rows,
                "duration_seconds": sum(row["duration_seconds"] for row in rows),
                "completed_at": now(),
                "metrics_sha256": sha256(metrics_path),
                "checkpoints_sha256": {path.name: sha256(path) for path in checkpoints(destination)},
            }
            write_json(destination / "complete.json", marker)
            info["status"] = "completed"
        except BaseException:
            info["status"] = "interrupted" if self.stop_signal else "failed"
            raise
        finally:
            info.update(finished_at=now(), exit_code=self.state.get("child_exit_code"))
            write_json(attempt / "status.json", info)

    def verify_iterative_baselines(self, source, orders):
        from analyze_source_anchored import check_matching_conditions, load_run

        for method, seed in self.runs:
            self.check_interrupt()
            try:
                _, baseline = load_run(OUTPUT, "ldc", seed)
                check_matching_conditions(baseline, {
                    "config": config_for(method, seed),
                    "expected_class_order": orders[seed],
                    "cifar100_sha256": source["cifar100_sha256"],
                })
            except (OSError, ValueError, KeyError) as error:
                raise ValueError(f"Cannot match the saved iterative LDC run for seed {seed}: {error}") from error
        self.log(f"[{now()}] Verified historical iterative LDC results for all {len(self.runs)} paired seeds")

    def execute(self):
        signals = [signal.SIGINT, signal.SIGTERM]
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            signals.append(signal.SIGHUP)
        previous = {signum: signal.signal(signum, self.signal) for signum in signals}
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as self.batch_log:
                self.save()
                self.log(f"[{now()}] Reproduction runner PID {os.getpid()} (resume={self.resume})")
                try:
                    source, orders = provenance()
                    if self.source_anchored:
                        self.verify_iterative_baselines(source, orders)
                    prepared = {}
                    completed = {}
                    for method, seed in self.runs:
                        self.check_interrupt()
                        self.save(method=method, seed=seed, phase="verifying run state")
                        destination, config, metadata = self.prepare(method, seed, source, orders[seed])
                        prepared[method, seed] = destination, config, metadata
                        if (destination / "complete.json").exists():
                            completed[method, seed] = verify_completed(destination, method, seed, metadata)
                    for method, seed in self.runs:
                        self.check_interrupt()
                        if (method, seed) in completed:
                            self.log(f"[{now()}] Verified complete, skipping {method}/{seed}")
                            continue
                        self.save(method=method, seed=seed, task=None, epoch=None, epoch_total=None,
                                  epoch_stage=None, stage=None, run_log=None, run_started_at=None,
                                  phase="preparing run")
                        self.train_one(method, seed, *prepared[method, seed])
                        self.log(f"[{now()}] Completed {method}/{seed}")
                    self.save(phase="analysis", method=None, seed=None, task=None, epoch=None,
                              epoch_total=None, stage=None, run_log=None, run_started_at=None)
                    analyzer = "analyze_source_anchored.py" if self.source_anchored else "analyze_reproduction.py"
                    code = self.invoke([sys.executable, "-u", str(ROOT / "scripts" / analyzer),
                                        "--output-dir", str(OUTPUT), "--require-complete"])
                    self.check_interrupt()
                    if code != 0:
                        raise RuntimeError(f"Analysis failed (exit {code}). See {self.log_path}")
                except Exception as error:
                    status = "interrupted" if self.stop_signal else "failed"
                    code = 128 + self.stop_signal if self.stop_signal else 1
                    self.log(f"[{now()}] {status}: {error}")
                    self.save(status=status, finished_at=now(), exit_code=code, error=str(error))
                    return code
                self.log(f"[{now()}] Reproduction completed.")
                self.save(status="completed", finished_at=now(), exit_code=0)
                return 0
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)


def elapsed(start, end):
    seconds = int((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())
    hours, remainder = divmod(max(0, seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes:02}m {seconds:02}s"


def status(source_anchored=False):
    state_path, log_path = batch_paths(source_anchored)
    runs = selected_runs(source_anchored)
    state = read_json(state_path) if state_path.exists() else {}
    marked = sum((run_dir(method, seed) / "complete.json").is_file() for method, seed in runs)
    runner = state.get("runner")
    alive = is_alive(runner)
    child = state.get("child")
    label = state.get("status", "not started")
    if label == "running" and not alive:
        label = "interrupted"
    print(f"Status: {label}")
    print(f"Runs complete: {marked}/{len(runs)} (completion records)")
    if runner:
        print(f"Runner: PID {runner['pid']}, {'alive (identity verified)' if alive else 'no matching live process'}")
        print(f"Runner identity: boot {runner['boot_id']}, start tick {runner['start_ticks']}")
        print(f"Runner command: {state.get('runner_command', [])}")
    if child:
        print(f"Child: PID {child['pid']}, {'alive (identity verified)' if is_alive(child) else 'no matching live process'}")
    if state:
        print(f"Phase: {state.get('phase')}")
        if state.get("method"):
            print(f"{'Current' if label == 'running' else 'Last'} run: {state['method']}/{state['seed']}")
        if state.get("task") is not None:
            print(f"Latest task: {state['task']}/{TASKS} ({state.get('stage')})")
        if state.get("epoch") is not None:
            print(f"Latest {state['epoch_stage']} epoch: {state['epoch']}/{state['epoch_total']}")
        end = state.get("finished_at") or (now() if alive else state["last_progress_at"])
        print(f"Batch elapsed: {elapsed(state['started_at'], end)}")
        if state.get("run_started_at"):
            print(f"Run attempt elapsed: {elapsed(state['run_started_at'], end)}")
        print(f"Last progress: {state['last_progress_at']}")
        if "exit_code" in state:
            print(f"Exit status: {state['exit_code']}")
        if state.get("child_exit_code") not in (None, 0):
            print(f"Child return code: {state['child_exit_code']}")
        if state.get("error"):
            print(f"Error: {state['error']}")
    print(f"Batch log: {log_path}")
    if state.get("run_log"):
        print(f"Run log: {state['run_log']}")
    print(f"Analysis: {log_path.parent / 'analysis'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--dry-run", action="store_true", help="print the plan without writing files or training")
    run.add_argument("--resume", action="store_true", help="verify and skip complete runs, restore compatible boundaries")
    status_parser = subparsers.add_parser("status")
    for operation in (run, status_parser):
        operation.add_argument("--source-anchored", action="store_true",
                               help="select the five source-anchored LDC runs")
    args = parser.parse_args()
    if args.operation == "status":
        return status(args.source_anchored)
    runs = selected_runs(args.source_anchored)
    if args.dry_run:
        print(f"Working directory: {TRAINER}\nInterpreter: {sys.executable}\nOutput: {OUTPUT}")
        print(f"Mode: {'resume' if args.resume else 'fresh'}; {len(runs)} sequential runs on one GPU")
        for method, seed in runs:
            config = config_for(method, seed)
            print(f"{method}/{seed} -> {run_dir(method, seed)} "
                  f"(NCM={config['NCM']}, LDC={config['LDC']}, SDC={config['SDC']}, ADC={config['ADC']})")
        return 0
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    os.environ["CUDA_VISIBLE_DEVICES"] = visibility.split(",", 1)[0]
    try:
        with launch_lock() as lock_fd:
            state_path, _ = batch_paths(args.source_anchored)
            if not args.resume and (
                state_path.exists() or any(run_dir(*run).exists() for run in runs)
            ):
                raise RuntimeError(f"Existing reproduction state for this batch in {OUTPUT}. Run with --resume to continue.")
            return Batch(lock_fd, args.resume, args.source_anchored).execute()
    except (RuntimeError, OSError) as error:
        print(f"Reproduction: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
