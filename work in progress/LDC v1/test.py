"""STAGE 2: final testing. Hyperparameters are read, never searched here."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from config import Protocol, Hyperparameters
from data import split_image_ids
from model import checkpoint_hash
from runner import evaluate_stream, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--selected", type=Path, default=Path("results/validation/selected_hyperparameters.json"))
    parser.add_argument("--output", type=Path, default=Path("results/test"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    selected = json.loads(args.selected.read_text(encoding="utf-8"))
    protocol = Protocol(**selected["protocol"])
    if protocol.profile == "smoke":
        print("WARNING: smoke-profile results are not research results.")

    digest = checkpoint_hash(args.data_dir / "resnet18.pt")
    if digest != selected["checkpoint_sha256"]:
        raise ValueError("The checkpoint differs from the one used in validation.")

    splits = split_image_ids(protocol)
    if not np.array_equal(splits["validation"], selected["validation_ids"]):
        raise ValueError("The validation split no longer matches the saved split.")

    test_ids = splits["test"]
    oracle_ids = splits["oracle"]
    if (args.output / "run_manifest.json").exists():
        raise FileExistsError("Use a new --output directory for final testing.")

    write_json(args.output / "run_manifest.json", {
        "selection": selected, "test_ids": test_ids.tolist(),
        "oracle_ids": oracle_ids.tolist(),
    })

    run_rows = []
    summary_rows = []
    for method, selection in selected["selected_methods"].items():
        settings = Hyperparameters(**selection["settings"])
        if settings.method != method:
            raise ValueError("Method name mismatch in selected settings.")

        accuracies = []
        last_accuracies = []
        for seed in protocol.test_stream_seeds:
            print(f"\nFinal test: {method}, stream seed {seed}", flush=True)
            result = evaluate_stream(args.data_dir, settings, protocol, test_ids,
                                     seed, args.device, args.workers, oracle_ids)
            directory = args.output / method / f"seed_{seed}"
            write_csv(directory / "batches.csv", result["batches"])
            write_csv(directory / "segments.csv", result["segments"])
            accuracies.append(result["accuracy"])
            last_accuracies.append(result["last_segment_accuracy"])
            run_rows.append({"method": method, "seed": seed, "images": result["images"],
                             "accuracy": result["accuracy"],
                             "last_segment_accuracy": result["last_segment_accuracy"]})
            write_csv(args.output / "runs.csv", run_rows)
            print(f"Overall test accuracy: {result['accuracy']:.2%}", flush=True)

        summary_rows.append({
            "method": method, "validation_accuracy": selection["validation_accuracy"],
            "mean_test_accuracy": statistics.mean(accuracies),
            "sample_std_test_accuracy": statistics.stdev(accuracies) if len(accuracies) > 1 else None,
            "mean_last_segment_accuracy": statistics.mean(last_accuracies),
            "number_of_runs": len(accuracies),
        })
        write_csv(args.output / "summary.csv", summary_rows)

    print(f"\nFinal results: {args.output / 'summary.csv'}")


if __name__ == "__main__":
    main()
