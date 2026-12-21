"""Collect TensorBoard scalar summaries from a benchmark-matrix run into CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize a run_benchmark_matrix.py output directory"
    )
    parser.add_argument("matrix_dir", type=Path)
    parser.add_argument(
        "--select",
        choices=("final", "best"),
        default="final",
        help=(
            "Epoch whose metrics are reported for every column: the final "
            "validation epoch (default), or the epoch with the best --select_metric"
        ),
    )
    parser.add_argument("--select_metric", default="val/msls-val/R1")
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV destination (default: <matrix_dir>/summary.csv)",
    )
    return parser.parse_args()


def completed_experiments(manifest_path: Path) -> dict[str, dict]:
    completed: dict[str, dict] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("status") == "completed":
            completed[record["experiment"]] = record
    return completed


def event_scalars(
    log_dir: Path,
    select: str = "final",
    select_metric: str = "val/msls-val/R1",
) -> dict[str, float]:
    """Return every scalar taken at ONE validation epoch of the run.

    Taking each tag's maximum independently would mix epochs within a row and
    select on the reported split; instead all val/* metrics come from the same
    step, and every other scalar is its last value up to that step.
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise ImportError("Summarization requires the tensorboard package") from exc

    series: dict[str, dict[int, float]] = {}
    for event_file in sorted(log_dir.rglob("events.out.tfevents.*")):
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            for event in accumulator.Scalars(tag):
                series.setdefault(tag, {})[event.step] = event.value
    if select_metric not in series:
        raise KeyError(f"{select_metric} not logged under {log_dir}")
    selected = series[select_metric]
    if select == "final":
        step = max(selected)
    else:
        step = max(selected, key=lambda s: (selected[s], s))

    values: dict[str, float] = {"selected_step": float(step)}
    for tag, by_step in series.items():
        if tag.startswith("val/"):
            if step in by_step:
                values[tag] = by_step[step]
            continue
        earlier = [s for s in by_step if s <= step]
        if earlier:
            values[tag] = by_step[max(earlier)]
    return values


def main() -> None:
    args = parse_args()
    matrix_dir = args.matrix_dir.expanduser().resolve()
    manifest_path = matrix_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Matrix manifest not found: {manifest_path}")
    output = (args.output or matrix_dir / "summary.csv").expanduser()
    experiments = completed_experiments(manifest_path)

    rows: list[dict[str, str | float | int]] = []
    metric_names: set[str] = set()
    for name, record in sorted(experiments.items()):
        metrics = event_scalars(matrix_dir / name, args.select, args.select_metric)
        metric_names.update(metrics)
        rows.append(
            {
                "experiment": name,
                "backbone": record["backbone"],
                "probe": record["probe"],
                "num_unfrozen_blocks": record["num_unfrozen_blocks"],
                "adapter_rank": record.get("adapter_rank"),
                "lora_rank": record.get("lora_rank"),
                "seed": record["seed"],
                **metrics,
            }
        )

    fieldnames = [
        "experiment",
        "backbone",
        "probe",
        "num_unfrozen_blocks",
        "adapter_rank",
        "lora_rank",
        "seed",
        *sorted(metric_names),
    ]
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} completed experiments to {output}")


if __name__ == "__main__":
    main()
