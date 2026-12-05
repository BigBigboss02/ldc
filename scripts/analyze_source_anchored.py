"""Compare source-anchored LDC with the saved iterative LDC runs."""

import argparse
from pathlib import Path
from statistics import mean

from analyze_reproduction import (
    atomic_write,
    check_completion_marker,
    describe,
    format_stats,
    load_metrics,
    write_csv,
)
from reproduction import OUTPUT, SCHEMA, SEEDS, SOURCE_ANCHORED, SOURCE_ANCHORED_BATCH, fingerprint, read_json


def load_run(output, method, seed):
    directory = output / "runs" / method / str(seed)
    marker = load_metrics(directory / "complete.json", method, seed, complete=True)
    check_completion_marker(marker, directory / "metrics.json")
    metadata = read_json(directory / "metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("Run metadata is not an object")
    signature = fingerprint({key: value for key, value in metadata.items()
                             if key not in {"fingerprint", "git_revision"}})
    if (metadata.get("fingerprint") != signature or marker.get("fingerprint") != signature
            or (metadata.get("schema_version"), metadata.get("method"), metadata.get("seed"))
            != (SCHEMA, method, seed)
            or metadata.get("expected_class_order") != marker["class_order"]):
        raise ValueError("Run metadata disagrees with the completion record")
    config = metadata.get("config")
    if (not isinstance(config, dict) or config.get("LDC") is not True
            or config.get("ldc_source_anchored", False) is not (method == SOURCE_ANCHORED)):
        raise ValueError("Run metadata specifies a different LDC variant")
    if read_json(directory / "config.json") != {
        **config, "reproduction_fingerprint": signature, "resume": False,
    }:
        raise ValueError("Resolved configuration disagrees with the saved run metadata")
    return marker, metadata


def check_matching_conditions(baseline_meta, anchored_meta):
    if baseline_meta["expected_class_order"] != anchored_meta["expected_class_order"]:
        raise ValueError("Class order differs between methods")
    if not baseline_meta.get("cifar100_sha256") or baseline_meta["cifar100_sha256"] != anchored_meta.get("cifar100_sha256"):
        raise ValueError("CIFAR-100 data fingerprints differ between methods")
    run_fields = {"run_id", "model_dir", "reproduction_metrics", "ldc_source_anchored"}
    baseline_config = {key: value for key, value in baseline_meta["config"].items() if key not in run_fields}
    anchored_config = {key: value for key, value in anchored_meta["config"].items() if key not in run_fields}
    if baseline_config != anchored_config:
        fields = sorted(key for key in baseline_config.keys() | anchored_config.keys()
                        if key not in baseline_config or key not in anchored_config
                        or baseline_config[key] != anchored_config[key])
        raise ValueError(f"Training settings differ between methods ({', '.join(fields)})")


def paired_results(output, seed):
    baseline, baseline_meta = load_run(output, "ldc", seed)
    anchored, anchored_meta = load_run(output, SOURCE_ANCHORED, seed)
    check_matching_conditions(baseline_meta, anchored_meta)
    baseline_final = baseline["tasks"][-1]["ncm_top1"]
    anchored_final = anchored["tasks"][-1]["ncm_top1"]
    baseline_incremental = mean(task["ncm_top1"] for task in baseline["tasks"])
    anchored_incremental = mean(task["ncm_top1"] for task in anchored["tasks"])
    return {
        "seed": seed,
        "iterative_final": baseline_final,
        "source_anchored_final": anchored_final,
        "final_delta_pp": anchored_final - baseline_final,
        "iterative_incremental": baseline_incremental,
        "source_anchored_incremental": anchored_incremental,
        "incremental_delta_pp": anchored_incremental - baseline_incremental,
        "iterative_runtime_hours": baseline["duration_seconds"] / 3600,
        "source_anchored_runtime_hours": anchored["duration_seconds"] / 3600,
        "matching_execution": baseline_meta.get("execution") == anchored_meta.get("execution"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--require-complete", action="store_true", help="return an error unless all seed pairs validate")
    args = parser.parse_args()
    results, pending = [], []
    for seed in SEEDS:
        try:
            results.append(paired_results(args.output_dir, seed))
        except (OSError, ValueError, KeyError) as error:
            pending.append(f"- Seed {seed} — {str(error).replace(chr(10), ' ')}")

    destination = args.output_dir / SOURCE_ANCHORED_BATCH / "analysis"
    destination.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Source-anchored vs. iterative LDC on CIFAR-100",
        "",
        f"Verified seed pairs **{len(results)}/{len(SEEDS)}**.",
        "",
        "Both methods use supervised LwF training and nearest-class-mean evaluation. Final accuracy "
        "covers all 100 classes after task 10. Average incremental accuracy is the mean across all "
        "ten tasks. Positive deltas favor source-anchored LDC.",
    ]
    if results:
        metrics = (
            ("Iterative final (%)", "iterative_final"),
            ("Source-anchored final (%)", "source_anchored_final"),
            ("Final delta (pp)", "final_delta_pp"),
            ("Iterative incremental (%)", "iterative_incremental"),
            ("Source-anchored incremental (%)", "source_anchored_incremental"),
            ("Incremental delta (pp)", "incremental_delta_pp"),
            ("Iterative runtime (h)", "iterative_runtime_hours"),
            ("Source-anchored runtime (h)", "source_anchored_runtime_hours"),
        )
        lines.extend([
            "",
            "| Seed | " + " | ".join(label for label, _ in metrics) + " |",
            "| ---: | " + " | ".join(["---:"] * len(metrics)) + " |",
            *(f"| {row['seed']} | " + " | ".join(f"{row[field]:.2f}" for _, field in metrics) + " |"
              for row in results),
        ])
        if len(results) == len(SEEDS):
            lines.append("| Mean ± sample SD | " + " | ".join(
                format_stats(describe([row[field] for row in results])) for _, field in metrics
            ) + " |")
        execution_differences = [str(row["seed"]) for row in results if not row["matching_execution"]]
        if execution_differences:
            lines.extend(["", "Recorded execution environments differ for seeds " + ", ".join(execution_differences) + "."])
    if pending:
        lines.extend(["", "## Pairs awaiting verification", "", *pending])
    write_csv(destination / "paired_results.csv", (
        "seed", "iterative_final", "source_anchored_final", "final_delta_pp",
        "iterative_incremental", "source_anchored_incremental", "incremental_delta_pp",
        "iterative_runtime_hours", "source_anchored_runtime_hours", "matching_execution",
    ), results)
    report = destination / "report.md"
    atomic_write(report, lambda handle: handle.write("\n".join(lines) + "\n"))
    print(f"Verified {len(results)}/{len(SEEDS)} seed pairs. Report: {report}")
    return int(args.require_complete and bool(pending))


if __name__ == "__main__":
    raise SystemExit(main())
