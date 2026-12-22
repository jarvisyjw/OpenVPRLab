"""Evaluate each completed benchmark run's best checkpoint on test sets.

The checkpoint is the one ModelCheckpoint kept for the best val/msls-val/R1, so
every run is selected by the same rule and scored on sets it never selected on.
Each run is re-instantiated from the exact run.py command recorded in its
manifest (same config, probe, fine-tuning depth, adapter/LoRA settings) and
evaluated with ``run.py --mode test`` on one GPU. Metrics are read back from
the TensorBoard ``test/<set>/R<k>`` scalars and written to one CSV.

Example:
    python scripts/eval_benchmark_matrix.py \
        logs/benchmark_matrix/rerun_lrauto_20261221_* \
        logs/benchmark_matrix/seeds_frozen_20261221_* \
        --test_sets pitts30k-test msls-challenge --gpu 0 \
        --output logs/benchmark_matrix/test_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR_NAME = "test_eval"
SELECT_METRIC = "val/msls-val/R1"
# run.py arguments that belong to the training run and are replaced here.
DROPPED_ARGS = {"--devices", "--log_dir", "--resume", "--weights", "--mode", "--val_sets"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("matrix_dirs", nargs="+", type=Path)
    parser.add_argument("--test_sets", nargs="+", required=True)
    parser.add_argument(
        "--experiments",
        nargs="+",
        help="Only evaluate these experiment names (default: every completed run)",
    )
    parser.add_argument("--gpu", default="0", help="CUDA device index used for evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Evaluate again even if a run already has results for every test set",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def completed_records(manifest: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        latest[record["experiment"]] = record
    return {name: r for name, r in latest.items() if r["status"] == "completed"}


def option(command: list[str], flag: str) -> str | None:
    return command[command.index(flag) + 1] if flag in command else None


def read_scalars(log_dir: Path, prefix: str) -> dict[str, dict[int, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    series: dict[str, dict[int, float]] = {}
    for event_file in sorted(log_dir.rglob("events.out.tfevents.*")):
        if EVAL_DIR_NAME in event_file.parts and prefix != "test/":
            continue
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            if tag.startswith(prefix):
                for event in accumulator.Scalars(tag):
                    series.setdefault(tag, {})[event.step] = event.value
    return series


def best_checkpoint(run_dir: Path) -> tuple[Path, int, float | None]:
    """Return the kept checkpoint with the highest val/msls-val/R1."""
    candidates = []
    for path in run_dir.rglob("*.ckpt"):
        if EVAL_DIR_NAME in path.parts or path.name.startswith("last"):
            continue
        match = re.search(r"step=(\d+)", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No step checkpoint under {run_dir}")
    val = read_scalars(run_dir, "val/").get(SELECT_METRIC, {})

    def val_at(step: int) -> float | None:
        # Validation scalars are logged one step before the checkpoint's name.
        for candidate in (step - 1, step):
            if candidate in val:
                return val[candidate]
        return None

    step, path = max(
        candidates,
        key=lambda item: (val_at(item[0]) if val_at(item[0]) is not None else float("-inf"), item[0]),
    )
    return path, step, val_at(step)


def eval_command(record: dict, checkpoint: Path, test_sets: list[str], eval_dir: Path) -> list[str]:
    original = record["command"]
    command: list[str] = []
    skip_next = False
    for index, token in enumerate(original):
        if skip_next:
            skip_next = False
            continue
        if token in DROPPED_ARGS:
            skip_next = index + 1 < len(original) and not original[index + 1].startswith("--")
            continue
        command.append(token)
    return command + [
        "--mode", "test",
        "--weights", str(checkpoint),
        "--val_sets", *test_sets,
        "--devices", "1",
        "--log_dir", str(eval_dir),
        "--silent",
    ]


def main() -> None:
    args = parse_args()
    rows = []
    for matrix_dir in args.matrix_dirs:
        matrix_dir = matrix_dir.expanduser().resolve()
        manifest = matrix_dir / "manifest.jsonl"
        if not manifest.is_file():
            print(f"Skipping {matrix_dir}: no manifest")
            continue
        for name, record in sorted(completed_records(manifest).items()):
            if args.experiments and name not in args.experiments:
                continue
            run_dir = Path(option(record["command"], "--log_dir") or matrix_dir / name)
            checkpoint, step, val_r1 = best_checkpoint(run_dir)
            eval_dir = run_dir / EVAL_DIR_NAME
            have = read_scalars(eval_dir, "test/") if eval_dir.is_dir() else {}
            missing = [s for s in args.test_sets if f"test/{s}/R1" not in have]
            if missing or args.rerun:
                command = eval_command(record, checkpoint, missing if not args.rerun else args.test_sets, eval_dir)
                print(f"[{name}] {checkpoint.name} (val R1 {val_r1})", flush=True)
                if args.dry_run:
                    print("  " + " ".join(command))
                else:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu),
                               OPENVPR_RUN_TIMESTAMP=f"step{step}")
                    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
                    have = read_scalars(eval_dir, "test/")
            row = {
                "matrix": matrix_dir.name,
                "experiment": name,
                "backbone": record["backbone"],
                "probe": record["probe"],
                "num_unfrozen_blocks": record["num_unfrozen_blocks"],
                "adapter_rank": record.get("adapter_rank"),
                "lora_rank": record.get("lora_rank"),
                "seed": record["seed"],
                "checkpoint": checkpoint.name,
                "checkpoint_step": step,
                SELECT_METRIC: val_r1,
            }
            for tag, by_step in sorted(have.items()):
                row[tag] = by_step[max(by_step)]
            rows.append(row)
    if args.dry_run:
        return
    fields: list[str] = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {args.output}")


if __name__ == "__main__":
    main()
