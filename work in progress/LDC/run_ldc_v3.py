"""Evaluate fixed-configuration LDC V3 on a continual CIFAR-10-C stream."""

import argparse
import json
import os
import random
import statistics
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torchvision

from config import Protocol
from data import MEAN, STD, split_image_ids, stream_segments
from ldc_v3 import LDC, Settings
from model import EXPECTED_CHECKPOINT, checkpoint_hash, compute_source_prototypes, load_encoder


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "ldc_v3_protocol_reference.json"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def checked_protocol():
    protocol = Protocol()
    splits = split_image_ids(protocol)
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if (json.loads(json.dumps(asdict(protocol))) != ref["protocol"]
            or splits["validation"].tolist() != ref["validation_ids"]
            or EXPECTED_CHECKPOINT != ref["checkpoint_sha256"]):
        raise ValueError("The protocol, validation IDs or checkpoint differs from the archived reference.")
    return protocol, splits


@contextmanager
def atomic_output(path):
    """Make completed files visible only after the write succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def get_prototypes(data_dir, output_dir, device, workers, digest):
    cache = output_dir / "source_prototypes.pt"
    identity = {
        "checkpoint_sha256": digest,
        "source": "CIFAR-10 train, 50000 raw pre-fc feature vectors",
        "mean": list(MEAN),
        "std": list(STD),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "device_type": torch.device(device).type,
        "cuda": torch.version.cuda,
        "code": {name: checkpoint_hash(HERE / name) for name in ("data.py", "model.py")},
    }
    if cache.exists():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Incompatible source prototype cache. Choose a fresh --output-dir: {cache}")
        prototypes = saved["prototypes"]
    else:
        seed_all(44)
        prototypes = compute_source_prototypes(data_dir, device, workers)
        with atomic_output(cache) as temporary:
            torch.save({"identity": identity, "prototypes": prototypes.cpu()}, temporary)
    if prototypes.shape != (10, 512) or not torch.isfinite(prototypes).all():
        raise ValueError(f"Invalid source prototypes in {cache}")
    return prototypes.to(device)


def segment_plan(protocol, stage, seed):
    if stage == "test":
        yield 0, seed, protocol
    elif stage == "smoke":
        yield 0, seed, replace(protocol, corruptions=protocol.corruptions[:2], image_cap=64)
    elif stage == "validation":
        for cycle in range(4):
            for severity in range(1, 6):
                stream_seed = seed + 1009 * cycle + 37 * severity
                yield cycle, stream_seed, replace(protocol, severities=(severity,))
    else:
        raise ValueError(f"Unknown stage {stage!r}")


def score_stream(adapter, segments, device):
    """Keep the same adapter across segments and score every image, including partial batches."""
    rows = []
    for cycle, corruption, severity, loader in segments:
        images = correct = batches = 0
        for inputs, labels in loader:
            logits, _, _ = adapter.step(inputs.to(device, non_blocking=True))
            predictions = logits.argmax(dim=1).cpu()
            correct += int((predictions == labels.cpu()).sum())
            images += len(labels)
            batches += 1
        if not images:
            raise ValueError(f"Empty segment: {corruption} severity {severity}")
        rows.append(dict(cycle=cycle, corruption=corruption, severity=severity, batches=batches,
                         images=images, correct=correct, accuracy=correct / images))
        print(f"  cycle {cycle + 1}, severity {severity}, {corruption}: {correct / images:.2%}", flush=True)
    return rows


def run_seed(args, settings, protocol, splits, prototypes, stage, seed):
    seed_all(seed)
    encoder = load_encoder(args.data_dir / "resnet18.pt", args.device)
    adapter = LDC(encoder, prototypes, settings)
    ids = splits["test" if stage == "test" else "validation"]

    def segments():
        for cycle, stream_seed, block in segment_plan(protocol, stage, seed):
            loaders = stream_segments(args.data_dir / "CIFAR-10-C", block, ids, stream_seed, args.workers)
            for corruption, severity, loader in loaders:
                yield cycle, corruption, severity, loader

    print(f"{stage} seed {seed}", flush=True)
    rows = score_stream(adapter, segments(), args.device)
    segment_count = {"test": 15, "smoke": 2, "validation": 300}[stage]
    per_segment = 64 if stage == "smoke" else len(ids)
    if len(rows) != segment_count or any(row["images"] != per_segment for row in rows):
        raise RuntimeError("The stream did not cover the expected segments and image IDs.")
    images = sum(row["images"] for row in rows)
    correct = sum(row["correct"] for row in rows)
    batches = sum(row["batches"] for row in rows)
    expected_batches = segment_count * ((per_segment + protocol.batch_size - 1) // protocol.batch_size)
    if batches != expected_batches:
        raise RuntimeError(f"Expected {expected_batches} stream batches, got {batches}.")
    severe = [row for row in rows if row["severity"] == 5]
    return dict(seed=seed, images=images, correct=correct, accuracy=correct / images,
                batches=batches, last_segment_accuracy=rows[-1]["accuracy"],
                severity5_accuracy=sum(r["correct"] for r in severe) / sum(r["images"] for r in severe),
                segments=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=2)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="Use 64 validation IDs in each of two segments.")
    modes.add_argument("--prepare-only", action="store_true", help="Prepare the clean source prototypes and exit.")
    modes.add_argument("--validate", action="store_true", help="Run the optional fixed validation before testing.")
    modes.add_argument("--validation-only", action="store_true", help="Run only the optional fixed validation.")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")

    protocol, splits = checked_protocol()
    checkpoint = args.data_dir / "resnet18.pt"
    if not checkpoint.is_file():
        parser.error(f"Missing checkpoint {checkpoint}. See README.md for data preparation.")
    digest = checkpoint_hash(checkpoint)
    if digest != EXPECTED_CHECKPOINT:
        parser.error(f"Unexpected resnet18.pt SHA-256 {digest}. Expected {EXPECTED_CHECKPOINT}.")
    prototypes = get_prototypes(args.data_dir, args.output_dir, args.device, args.workers, digest)
    if args.prepare_only:
        print(f"Prepared {args.output_dir / 'source_prototypes.pt'}")
        return

    settings = Settings()
    stages = []
    if args.smoke:
        stages.append(("smoke", (44,)))
    else:
        if args.validate or args.validation_only:
            stages.append(("validation", (44, 45)))
        if not args.validation_only:
            stages.append(("test", protocol.test_stream_seeds))

    for stage, seeds in stages:
        runs = [run_seed(args, settings, protocol, splits, prototypes, stage, seed) for seed in seeds]
        accuracies = [run["accuracy"] for run in runs]
        summary = dict(stage=stage, settings=asdict(settings), protocol=asdict(protocol),
                       checkpoint_sha256=digest, prototype_sha256=checkpoint_hash(args.output_dir / "source_prototypes.pt"),
                       torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                       numpy=np.__version__, cuda=torch.version.cuda, device=args.device,
                       code_sha256={name: checkpoint_hash(HERE / name) for name in (
                           "config.py", "data.py", "model.py", "ldc_v3.py", "run_ldc_v3.py",
                           REFERENCE.name,
                       )},
                       runs=runs,
                       mean_accuracy=statistics.mean(accuracies),
                       sample_std_accuracy=statistics.stdev(accuracies) if len(runs) > 1 else None,
                       mean_severity5_accuracy=statistics.mean(r["severity5_accuracy"] for r in runs),
                       mean_last_segment_accuracy=statistics.mean(r["last_segment_accuracy"] for r in runs))
        result_path = args.output_dir / f"{stage}.json"
        with atomic_output(result_path) as temporary:
            temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{stage} mean accuracy {summary['mean_accuracy']:.4%} ({result_path})")


if __name__ == "__main__":
    main()
