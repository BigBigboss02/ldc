"""Shared evaluation loop for validation and final testing."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from adaptation import AdaptationModel, LINEAR_HEAD_METHODS
from data import CorruptedImages, stream_segments, NUM_CLASSES
from model import (checkpoint_hash, load_source_model, separate_encoder_and_head,
                   load_initial_prototypes, compute_class_means)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_adaptation_model(data_directory, settings, device, digest):
    """Every run starts from the SAME checkpoint and prototype cache."""
    source = load_source_model(data_directory / "resnet18.pt", device)
    encoder, classifier = separate_encoder_and_head(source)
    prototypes = load_initial_prototypes(data_directory / "initial_prototypes.pt", digest, device)
    return AdaptationModel(encoder, classifier, prototypes, settings, device)


def oracle_diagnostic(model, directory, corruption, severity, oracle_ids, protocol, workers):
    """End-of-segment diagnostic only, from separate labelled target IDs.

    No oracle mean is ever fed back into adaptation or candidate selection.
    This measures alignment to target class means, not pure encoder drift.
    """
    if len(oracle_ids) == 0 or model.method in LINEAR_HEAD_METHODS:
        return None, None

    dataset = CorruptedImages(directory, corruption, severity, oracle_ids)
    loader = DataLoader(dataset, batch_size=protocol.batch_size, num_workers=workers)
    means, counts = compute_class_means(model.encoder, loader, model.device)
    present = counts > 0
    distances = (model.prototypes[present] - means[present]).norm(dim=1)
    return distances.mean().item(), int(present.sum().item())


def evaluate_stream(data_directory, settings, protocol, image_ids, stream_seed,
                    device, workers=0, oracle_ids=()):
    """Prequential evaluation: predict -> score -> adapt, with no resets."""
    seed_everything(stream_seed)
    digest = checkpoint_hash(data_directory / "resnet18.pt")
    model = new_adaptation_model(data_directory, settings, device, digest)
    corruption_directory = data_directory / "CIFAR-10-C"

    total_correct = 0
    total_images = 0
    batch_number = 0
    batch_rows = []
    segment_rows = []

    segments = stream_segments(corruption_directory, protocol, image_ids,
                               stream_seed, workers)

    for corruption, severity, loader in segments:
        segment_correct = 0
        segment_images = 0
        predicted_counts = torch.zeros(NUM_CLASSES, dtype=torch.long)

        for images, labels in loader:
            images = images.to(device)

            # First evaluate the previous state, not the newly adapted state.
            predictions = model.predict(images).cpu()
            correct = int((predictions == labels).sum().item())
            count = len(labels)
            predicted_counts += torch.bincount(predictions, minlength=NUM_CLASSES)

            total_correct += correct
            total_images += count
            segment_correct += correct
            segment_images += count
            batch_number += 1

            # Labels are deliberately NOT passed to this function.
            entropy, projector_error = model.adapt(images)

            batch_rows.append({
                "batch": batch_number, "corruption": corruption, "severity": severity,
                "images": count, "correct": correct,
                "accuracy": correct / count,
                "cumulative_accuracy": total_correct / total_images,
                "predicted_classes": int(predictions.unique().numel()),
                "encoder_loss": entropy, "projector_squared_error": projector_error,
            })

        distance, oracle_classes = oracle_diagnostic(
            model, corruption_directory, corruption, severity, oracle_ids,
            protocol, workers,
        )
        segment_accuracy = segment_correct / segment_images
        segment_rows.append({
            "corruption": corruption, "severity": severity,
            "images": segment_images, "correct": segment_correct,
            "accuracy": segment_accuracy,
            "cumulative_accuracy": total_correct / total_images,
            "predicted_classes": int((predicted_counts > 0).sum().item()),
            "largest_prediction_fraction": predicted_counts.max().item() / segment_images,
            "oracle_mean_l2_distance": distance, "oracle_classes": oracle_classes,
        })
        print(f"  {corruption:20s} severity {severity}: {segment_accuracy:.2%}", flush=True)

    return {
        "accuracy": total_correct / total_images,
        "images": total_images, "correct": total_correct,
        "last_segment_accuracy": segment_rows[-1]["accuracy"],
        "batches": batch_rows, "segments": segment_rows,
    }
