"""STAGE 1: choose hyperparameters using only the validation image IDs."""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from config import METHODS, candidate_configurations, get_protocol
from data import split_image_ids
from model import checkpoint_hash
from runner import evaluate_stream, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/validation"))
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    protocol = get_protocol(args.profile)
    splits = split_image_ids(protocol)
    validation_ids = splits["validation"]
    digest = checkpoint_hash(args.data_dir / "resnet18.pt")

    # This file is created only after the entire requested search succeeds.
    # Do not silently reuse a stale selected configuration if a run fails.
    selected_path = args.output / "selected_hyperparameters.json"
    if selected_path.exists():
        raise FileExistsError(f"Use a new --output directory: {selected_path} exists.")

    selected = {}
    search_rows = []

    for method in dict.fromkeys(args.methods):
        candidates = candidate_configurations(method, args.profile)
        best_accuracy = -1.0
        best_settings = None

        for number, settings in enumerate(candidates, start=1):
            print(f"\n{method}: candidate {number}/{len(candidates)}", flush=True)
            print(asdict(settings), flush=True)

            result = evaluate_stream(
                args.data_dir, settings, protocol, validation_ids,
                protocol.validation_stream_seed, args.device, args.workers,
            )
            accuracy = result["accuracy"]
            print(f"Validation accuracy: {accuracy:.2%}", flush=True)

            row = asdict(settings)
            row.update(candidate=number, validation_accuracy=accuracy, images=result["images"])
            search_rows.append(row)
            write_csv(args.output / "search_results.csv", search_rows)
            write_csv(args.output / method / f"candidate_{number}_segments.csv", result["segments"])

            # Tie-breaking is deterministic: retain the earlier candidate.
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_settings = settings

        selected[method] = {"settings": asdict(best_settings), "validation_accuracy": best_accuracy}

    write_json(selected_path, {
        "protocol": asdict(protocol), "checkpoint_sha256": digest,
        "validation_ids": validation_ids.tolist(),
        "selected_methods": selected,
    })
    print(f"\nSelected hyperparameters saved to {selected_path}")


if __name__ == "__main__":
    main()
