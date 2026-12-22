"""Run the controlled backbone fine-tuning benchmark matrix sequentially."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any
import os
os.environ.setdefault("NCCL_P2P_DISABLE", "1")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "config" / "benchmark"
# Only leaf configs describe runnable backbones; base.yaml files are parents.
BACKBONES = (
    "dinov2_vitb",
    "dinov2_vitl",
    "dinov3_vitb",
    "dinov3",
    "pi3",
    "vggt",
    "vggt_omega",
    "da3",
    "mast3r",
    "depth_anything_v2_vitb14",
    "moge2_vitb14",
    "depth_anything_v2_vitl14",
    "moge2_vitl14",
    "mast3r_adapter",
    "mast3r_dual_lora",
)
PROBES = ("salad", "boq", "gem")
FINE_TUNING_BLOCKS = (0, 2, 3, 4)
ADAPTER_RANKS = (16, 32, 64)
LORA_RANKS = (4, 8, 16)
POST_ENCODER_ADAPTER_BACKBONES = {"mast3r_adapter"}
DUAL_LORA_BACKBONES = {"mast3r_dual_lora"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run backbone × probe × fine-tuning-depth × seed experiments sequentially"
    )
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=BACKBONES)
    parser.add_argument("--probes", nargs="+", choices=PROBES, default=PROBES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--unfrozen-blocks",
        nargs="+",
        type=int,
        default=FINE_TUNING_BLOCKS,
        help="Final transformer blocks to fine-tune; 0 means frozen (default: 0 2 3 4)",
    )
    parser.add_argument(
        "--adapter-ranks",
        nargs="+",
        type=int,
        choices=ADAPTER_RANKS,
        default=ADAPTER_RANKS,
        help="Post-encoder adapter ranks for adapter backbones (default: 16 32 64)",
    )
    parser.add_argument(
        "--lora-ranks",
        nargs="+",
        type=int,
        choices=LORA_RANKS,
        default=LORA_RANKS,
        help="Dual-path LoRA ranks for LoRA backbones (default: 4 8 16)",
    )
    parser.add_argument(
        "--devices",
        default="auto",
        help="Lightning device selection, for example auto, 2, or 0,1",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=PROJECT_ROOT / "logs" / "benchmark_matrix",
        help="Root directory for this matrix's TensorBoard logs and checkpoints",
    )
    parser.add_argument(
        "--run-id",
        default=datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Name used to group this matrix's outputs and manifest",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an existing --run-id, skipping experiments recorded as completed",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Additional run.py argument; repeat for multiple arguments",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def experiment_id(
    backbone: str,
    probe: str,
    blocks: int,
    seed: int,
    adapter_rank: int | None = None,
    lora_rank: int | None = None,
) -> str:
    if adapter_rank is not None and lora_rank is not None:
        raise ValueError("An experiment cannot use both adapter and LoRA ranks")
    if lora_rank is not None:
        tuning = f"dual_lora_r{lora_rank}"
    elif adapter_rank is not None:
        tuning = f"adapter_r{adapter_rank}"
    else:
        tuning = "frozen" if blocks == 0 else f"last_{blocks}_blocks"
    return f"{backbone}__{probe}__{tuning}__seed_{seed}"


def write_manifest_line(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")


def completed_experiments(manifest_path: Path) -> set[str]:
    """Return only runs with a successful completion record.

    A later failed or interrupted retry removes an experiment from this set, so
    it will be attempted again on the next resume.
    """
    statuses: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        statuses[record["experiment"]] = record["status"]
    return {name for name, status in statuses.items() if status == "completed"}


def main() -> None:
    args = parse_args()
    if any(blocks < 0 for blocks in args.unfrozen_blocks):
        raise ValueError("--unfrozen-blocks values must be non-negative")

    matrix_dir = args.log_dir.expanduser().resolve() / args.run_id
    manifest_path = matrix_dir / "manifest.jsonl"
    completed: set[str] = set()
    if args.resume:
        if not matrix_dir.is_dir() or not manifest_path.is_file():
            raise FileNotFoundError(
                "--resume requires an existing matrix directory and manifest: "
                f"{matrix_dir}"
            )
        completed = completed_experiments(manifest_path)
    elif not args.dry_run:
        matrix_dir.mkdir(parents=True, exist_ok=False)

    for backbone in args.backbones:
        for probe in args.probes:
            if backbone in POST_ENCODER_ADAPTER_BACKBONES:
                tuning_options = [(0, rank, None) for rank in args.adapter_ranks]
            elif backbone in DUAL_LORA_BACKBONES:
                tuning_options = [(0, None, rank) for rank in args.lora_ranks]
            else:
                tuning_options = [
                    (blocks, None, None) for blocks in args.unfrozen_blocks
                ]
            for blocks, adapter_rank, lora_rank in tuning_options:
                for seed in args.seeds:
                    name = experiment_id(
                        backbone,
                        probe,
                        blocks,
                        seed,
                        adapter_rank,
                        lora_rank,
                    )
                    run_log_dir = matrix_dir / name
                    if name in completed:
                        print(f"Skipping completed experiment: {name}", flush=True)
                        continue
                    command = [
                        sys.executable,
                        str(PROJECT_ROOT / "run.py"),
                        "--config",
                        str(CONFIG_ROOT / f"{backbone}.yaml"),
                        "--probe",
                        probe,
                        "--seed",
                        str(seed),
                        "--num_unfrozen_blocks",
                        str(blocks),
                        "--devices",
                        args.devices,
                        "--log_dir",
                        str(run_log_dir),
                    ]
                    if adapter_rank is not None:
                        command.extend(["--adapter_rank", str(adapter_rank)])
                    if lora_rank is not None:
                        command.extend(
                            [
                                "--lora_rank",
                                str(lora_rank),
                                "--lora_alpha",
                                str(2 * lora_rank),
                            ]
                        )
                    command.extend(args.extra)
                    print(shlex.join(command), flush=True)
                    if args.dry_run:
                        continue

                    record = {
                        "experiment": name,
                        "backbone": backbone,
                        "probe": probe,
                        "num_unfrozen_blocks": blocks,
                        "adapter_rank": adapter_rank,
                        "lora_rank": lora_rank,
                        "seed": seed,
                        "command": command,
                        "status": "running",
                    }
                    write_manifest_line(manifest_path, record)
                    environment = os.environ.copy()
                    environment["OPENVPR_RUN_TIMESTAMP"] = name
                    try:
                        subprocess.run(command, cwd=PROJECT_ROOT, check=True, env=environment)
                    except subprocess.CalledProcessError as exc:
                        record.update(status="failed", returncode=exc.returncode)
                        write_manifest_line(manifest_path, record)
                        raise
                    record["status"] = "completed"
                    write_manifest_line(manifest_path, record)


if __name__ == "__main__":
    main()
