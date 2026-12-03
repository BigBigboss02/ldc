#!/usr/bin/env python3
"""Summarize the supervised CIFAR-100 reproduction from saved run records."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "baseline": ("LwF+NCM", "#245a85", 40.5, 2.7, 56.2, 3.6),
    "sdc": ("LwF+SDC", "#ac5117", 40.6, 1.8, 56.2, 3.0),
    "ldc": ("LwF+LDC", "#16806b", 45.4, 2.8, 59.5, 3.9),
}
SEEDS = (1993, 1994, 1995, 1996, 1997)
TASK_COUNT = 10
RUN_COUNT = len(METHODS) * len(SEEDS)
RUN_FIELDS = (
    "method", "seed", "status", "status_detail", "tasks_recorded", "final_accuracy",
    "incremental_accuracy", "duration_seconds", "class_order", "run_path",
)
TASK_FIELDS = (
    "method", "seed", "status", "task", "seen_classes", "ncm_top1", "ncm_top5", "duration_seconds", "completed_at",
)
PAIR_FIELDS = ("seed", "comparator", "final_improvement_pp", "incremental_improvement_pp")


def atomic_write(path, writer):
    """Leave readers a complete copy of each artifact during a rebuild."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as temporary:
        temp_path = Path(temporary.name)
        try:
            writer(temporary)
            temporary.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda handle: handle.write(json.dumps(data, indent=2, allow_nan=False) + "\n"))


def write_csv(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                field: json.dumps(row[field]) if isinstance(row[field], list) else row[field]
                for field in fields
            })

    atomic_write(path, write)


def finite_number(value, minimum=0, maximum=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def load_metrics(path, method, seed, complete):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("record is not an object")
    identity = data.get("schema_version"), data.get("method"), data.get("seed")
    if complete and identity != (1, method, seed):
        raise ValueError("unexpected schema, method, or seed")

    order = data.get("class_order")
    if (not isinstance(order, list) or not all(type(value) is int for value in order)
            or sorted(order) != list(range(100))):
        raise ValueError("invalid CIFAR-100 class order")

    tasks = data.get("tasks")
    if not isinstance(tasks, list) or len(tasks) > TASK_COUNT or (complete and len(tasks) != TASK_COUNT):
        raise ValueError("unexpected number of tasks")
    for index, task in enumerate(tasks, 1):
        if (not isinstance(task, dict) or task.get("task") != index or task.get("seen_classes") != 10 * index
                or not finite_number(task.get("ncm_top1"), maximum=100)
                or not finite_number(task.get("duration_seconds"))):
            raise ValueError(f"invalid metrics at task {index}")
        if "ncm_top5" in task and not finite_number(task["ncm_top5"], minimum=task["ncm_top1"], maximum=100):
            raise ValueError(f"invalid NCM top-5 accuracy at task {index}")
        if "completed_at" in task and not isinstance(task["completed_at"], str):
            raise ValueError(f"invalid completion timestamp at task {index}")
    if complete and not finite_number(data.get("duration_seconds")):
        raise ValueError("invalid run duration")
    return data


def check_completion_marker(marker, metrics_path):
    payload = metrics_path.read_bytes()
    if marker.get("metrics_sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError("recorded metrics hash mismatch")
    metrics = json.loads(payload)
    if (not isinstance(metrics, dict) or marker["class_order"] != metrics.get("class_order")
            or marker["tasks"] != metrics.get("tasks")):
        raise ValueError("completion record disagrees with recorded metrics")
    if marker["duration_seconds"] != sum(task["duration_seconds"] for task in marker["tasks"]):
        raise ValueError("run duration disagrees with task durations")


def collect(output_dir):
    cases = []
    for method in METHODS:
        for seed in SEEDS:
            relative_path = Path("runs") / method / str(seed)
            path = output_dir / relative_path
            case = {
                "method": method, "seed": seed, "status": "missing", "status_detail": "Run directory absent",
                "tasks_recorded": 0, "final_accuracy": None, "incremental_accuracy": None, "duration_seconds": None,
                "class_order": None, "run_path": relative_path.as_posix(), "tasks": [],
            }
            cases.append(case)
            if not path.is_dir():
                continue
            complete = (path / "complete.json").is_file()
            metrics_path = path / ("complete.json" if complete else "metrics.json")
            if not metrics_path.is_file():
                if (path / "attempts").is_dir():
                    case.update(status="incomplete", status_detail="Awaiting first task record")
                else:
                    case["status_detail"] = "No training attempt recorded"
                continue
            case.update(status="incomplete", status_detail="Awaiting completion record")
            try:
                metrics = load_metrics(metrics_path, method, seed, complete)
                if complete:
                    check_completion_marker(metrics, path / "metrics.json")
            except (OSError, ValueError, OverflowError) as exc:
                case.update(status="invalid", status_detail=f"{metrics_path.name} ({exc})")
                continue
            tasks = metrics["tasks"]
            case.update(tasks=tasks, tasks_recorded=len(tasks), class_order=metrics["class_order"])
            if complete:
                case.update(
                    status="completed", status_detail="",
                    final_accuracy=tasks[-1]["ncm_top1"],
                    incremental_accuracy=statistics.mean(task["ncm_top1"] for task in tasks),
                    duration_seconds=metrics["duration_seconds"],
                )

    for seed in SEEDS:
        matches = [case for case in cases if case["seed"] == seed and case["status"] == "completed"]
        if len({tuple(case["class_order"]) for case in matches}) > 1:
            for case in matches:
                case.update(
                    status="invalid", status_detail="Class order differs across methods for this seed",
                    final_accuracy=None, incremental_accuracy=None, duration_seconds=None,
                )

    run_rows = [{field: case[field] for field in RUN_FIELDS} for case in cases]
    task_rows = [
        {**{field: case[field] for field in ("method", "seed", "status")},
         **{field: task.get(field) for field in TASK_FIELDS[3:]}}
        for case in cases
        for task in case["tasks"]
    ]
    return run_rows, task_rows


def describe(values):
    return {"n": len(values), "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def summarize(run_rows, task_rows):
    across_seeds = {}
    for method in METHODS:
        rows = [row for row in run_rows if row["method"] == method]
        across_seeds[method] = {
            field: describe([row[field] for row in rows])
            for field in ("final_accuracy", "incremental_accuracy", "duration_seconds")
        }
        across_seeds[method]["accuracy_curve"] = [
            describe([row["ncm_top1"] for row in task_rows if row["method"] == method and row["task"] == task])
            for task in range(1, TASK_COUNT + 1)
        ]

    by_run = {(row["method"], row["seed"]): row for row in run_rows}
    pairs = []
    paired_stats = {}
    for comparator in ("baseline", "sdc"):
        comparison = [
            {"seed": seed, "comparator": comparator, **{
                improvement: by_run["ldc", seed][metric] - by_run[comparator, seed][metric]
                for improvement, metric in (
                    ("final_improvement_pp", "final_accuracy"),
                    ("incremental_improvement_pp", "incremental_accuracy"),
                )
            }}
            for seed in SEEDS
        ]
        pairs.extend(comparison)
        paired_stats[comparator] = {
            key: describe([row[key] for row in comparison]) for key in PAIR_FIELDS[2:]
        }
    return across_seeds, pairs, paired_stats


def start_svg(title):
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 460" width="760" height="460" '
        'role="img" aria-labelledby="title">',
        f'<title id="title">{escape(title)}</title>',
        '<rect width="760" height="460" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#252b36">',
        svg_text(74, 36, title, size=21),
    ]


def svg_text(x, y, label, anchor="start", size=13):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{escape(label)}</text>'


def svg_line(x1, y1, x2, y2, color, width=1):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"/>'


def plot_axes(parts, x_positions, labels, y_max, tick_labels, x_caption, y_caption):
    def y_coordinate(value):
        return 380 - 306 * value / y_max

    for value, label in tick_labels:
        y = y_coordinate(value)
        parts.extend([svg_line(74, y, 713, y, "#dfe5ea"), svg_text(64, y + 4, label, "end")])
    for x, label in zip(x_positions, labels):
        parts.append(svg_text(x, 403, label, "middle"))
    parts.extend([
        svg_line(74, 74, 74, 380, "#606b76"), svg_line(74, 380, 713, 380, "#606b76"),
        svg_text(394, 430, x_caption, "middle"),
        f'<text transform="translate(22 227) rotate(-90)" text-anchor="middle">{escape(y_caption)}</text>',
    ])
    return y_coordinate


def accuracy_plot(across_seeds):
    parts = start_svg("CIFAR-100 accuracy over ten tasks")
    x_positions = [74 + 71 * index for index in range(TASK_COUNT)]
    y = plot_axes(
        parts, x_positions, list(map(str, range(1, TASK_COUNT + 1))), 100,
        [(value, str(value)) for value in range(0, 101, 20)], "Completed task", "NCM top-1 accuracy (%)",
    )
    for index, (method, (name, color, *_)) in enumerate(METHODS.items()):
        curve = across_seeds[method]["accuracy_curve"]
        upper = [min(100, point["mean"] + point["sample_sd"]) for point in curve]
        lower = [max(0, point["mean"] - point["sample_sd"]) for point in curve]
        band = list(zip(x_positions, upper)) + list(reversed(list(zip(x_positions, lower))))
        coords = " ".join(f"{x},{y(value):.1f}" for x, value in band)
        parts.append(f'<polygon points="{coords}" fill="{color}" fill-opacity=".14"/>')
        mean_coords = " ".join(f'{x},{y(point["mean"]):.1f}' for x, point in zip(x_positions, curve))
        parts.append(f'<polyline points="{mean_coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        legend_x = 74 + 119 * index
        parts.extend([svg_line(legend_x, 57, legend_x + 16, 57, color, 2.5), svg_text(legend_x + 22, 61, name)])
    parts.append(svg_text(710, 61, "Mean ± 1 sample SD, 5 seeds", "end"))
    return "\n".join([*parts, "</g></svg>", ""])


def runtime_plot(across_seeds, run_rows):
    parts = start_svg("CIFAR-100 runtime by method")
    longest_run = max(row["duration_seconds"] for row in run_rows)
    units, denominator = ("hours", 3600) if longest_run >= 3600 else ("seconds", 1)
    method_values = {
        method: [row["duration_seconds"] / denominator for row in run_rows if row["method"] == method]
        for method in METHODS
    }
    runtime_stats = {method: stats["duration_seconds"] for method, stats in across_seeds.items()}
    longest_whisker = max(stats["mean"] + stats["sample_sd"] for stats in runtime_stats.values())
    top = max(longest_run, longest_whisker) / denominator
    step = top / 5 if top else 1
    x_positions = [181, 394, 607]
    y = plot_axes(
        parts, x_positions, [details[0] for details in METHODS.values()], step * 6,
        [(step * index, f"{step * index:.3g}") for index in range(7)], "Method", f"Task runtime ({units})",
    )
    parts.append(svg_text(710, 61, "Mean bar, ±1 sample SD whiskers, one dot per seed", "end"))
    for x, (method, (_, color, *_)) in zip(x_positions, METHODS.items()):
        values = method_values[method]
        mean = runtime_stats[method]["mean"] / denominator
        error = runtime_stats[method]["sample_sd"] / denominator
        parts.append(
            f'<rect x="{x - 39}" y="{y(mean):.1f}" width="78" height="{380 - y(mean):.1f}" '
            f'fill="{color}" opacity=".35"/>'
        )
        lower, upper = y(max(0, mean - error)), y(mean + error)
        parts.extend([
            svg_line(x, lower, x, upper, color, 2),
            svg_line(x - 9, lower, x + 9, lower, color, 2),
            svg_line(x - 9, upper, x + 9, upper, color, 2),
        ])
        for offset, value in zip((-24, -12, 0, 12, 24), values):
            parts.append(f'<circle cx="{x + offset}" cy="{y(value):.1f}" r="4" fill="{color}" stroke="white"/>')
    return "\n".join([*parts, "</g></svg>", ""])


def pending_plot(title, count):
    parts = start_svg(title)
    parts.append(svg_text(74, 95, f"Awaiting {RUN_COUNT - count} of {RUN_COUNT} verified runs."))
    return "\n".join([*parts, "</g></svg>", ""])


def format_stats(stats, divisor=1):
    return f'{stats["mean"] / divisor:.2f} ± {stats["sample_sd"] / divisor:.2f}'


def markdown_report(run_rows, across_seeds, paired_stats, count):
    lines = [
        "# Supervised CIFAR-100 reproduction",
        "",
        f"Verified runs **{count}/{RUN_COUNT}**.",
        "",
        "Accuracies are NCM top-1 percentages. Final accuracy covers all 100 classes after task 10. "
        "Average incremental accuracy is the arithmetic mean of the ten post-task accuracies. "
        "Across-seed variability uses the sample standard deviation (denominator n−1). "
        "The paper gives mean and standard deviation without specifying the denominator.",
        "",
        "The reference columns show the published supervised CIFAR-100 results. "
        "[ECCV 2024 Table 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01192.pdf)",
        "",
        "| Method | Table 1 final (%) | Table 1 incremental (%) | Suite final (%) | Suite incremental (%) | Suite runtime (h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, (name, _, final, final_sd, inc, inc_sd) in METHODS.items():
        stats = across_seeds.get(method)
        result = [
            format_stats(stats[field], divisor)
            for field, divisor in (("final_accuracy", 1), ("incremental_accuracy", 1), ("duration_seconds", 3600))
        ] if stats else ["Pending"] * 3
        lines.append(f"| {name} | {final:.1f} ± {final_sd:.1f} | {inc:.1f} ± {inc_sd:.1f} | " + " | ".join(result) + " |")
    if count == RUN_COUNT:
        lines.extend([
            "",
            "## Paired LDC improvements",
            "",
            "Differences are LDC minus the comparator for each seed and are reported in percentage points. "
            "Individual pairs are in [paired_improvements.csv](paired_improvements.csv).",
            "",
            "| Comparator | Final improvement (pp) | Incremental improvement (pp) |",
            "| --- | ---: | ---: |",
        ])
        for method, stats in paired_stats.items():
            lines.append(
                f'| {METHODS[method][0]} | {format_stats(stats["final_improvement_pp"])} '
                f'| {format_stats(stats["incremental_improvement_pp"])} |'
            )
        lines.extend(["", "[Accuracy curves](accuracy_curves.svg) · [Runtime comparison](runtime_comparison.svg)"])
    else:
        lines.extend(["", "## Runs awaiting verification", ""])
        for row in run_rows:
            if row["status"] != "completed":
                detail = row["status_detail"].replace("\n", " ")
                lines.append(f'- {METHODS[row["method"]][0]} seed {row["seed"]} — {row["status"]}, '
                             f'{row["tasks_recorded"]}/{TASK_COUNT} task records. {detail}.')
    lines.extend([
        "",
        "Runtime sums the recorded task durations for the completed run. The CSV and JSON exports use seconds.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "reproduction")
    parser.add_argument("--require-complete", action="store_true", help="return an error unless all runs validate")
    args = parser.parse_args()
    run_rows, task_rows = collect(args.output_dir)
    count = sum(row["status"] == "completed" for row in run_rows)
    if count == RUN_COUNT:
        across_seeds, pairs, paired_stats = summarize(run_rows, task_rows)
        accuracy_svg = accuracy_plot(across_seeds)
        runtime_svg = runtime_plot(across_seeds, run_rows)
    else:
        across_seeds, pairs, paired_stats = {}, [], {}
        accuracy_svg = pending_plot("CIFAR-100 accuracy over ten tasks", count)
        runtime_svg = pending_plot("CIFAR-100 runtime by method", count)

    destination = args.output_dir / "analysis"
    destination.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (
        ("per_run", RUN_FIELDS, run_rows), ("per_task", TASK_FIELDS, task_rows),
        ("paired_improvements", PAIR_FIELDS, pairs),
    ):
        write_csv(destination / f"{name}.csv", fields, rows)
        write_json(destination / f"{name}.json", rows)
    write_json(destination / "summary.json", {
        "completed_runs": count,
        "total_runs": RUN_COUNT,
        "standard_deviation": "sample (n-1)",
        "across_seeds": across_seeds,
        "paired_ldc_improvements": paired_stats,
        "missing_or_incomplete": [
            {field: row[field] for field in ("method", "seed", "status", "status_detail", "tasks_recorded")}
            for row in run_rows if row["status"] != "completed"
        ],
    })
    for name, content in (
        ("accuracy_curves.svg", accuracy_svg), ("runtime_comparison.svg", runtime_svg),
        ("report.md", markdown_report(run_rows, across_seeds, paired_stats, count)),
    ):
        atomic_write(destination / name, lambda handle: handle.write(content))
    print(f"Verified {count}/{RUN_COUNT} runs. Report: {destination / 'report.md'}")
    return int(args.require_complete and count != RUN_COUNT)


if __name__ == "__main__":
    raise SystemExit(main())
