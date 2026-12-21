from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "config" / "benchmark"
PREFERRED_ORDER = (
    "dinov2_vitb",
    "depth_anything_v2_vitb14",
    "moge2_vitb14",
    "dinov3",
    "pi3",
    "vggt",
    "vggt_omega",
    "da3",
    "mast3r",
)
PROBES = ("salad", "boq", "gem")


def available_backbones() -> tuple[str, ...]:
    discovered = {
        path.stem
        for path in CONFIG_ROOT.glob("*.yaml")
        if path.name != "base.yaml"
    }
    ordered = [name for name in PREFERRED_ORDER if name in discovered]
    ordered.extend(sorted(discovered.difference(ordered)))
    return tuple(ordered)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    backbones = available_backbones()
    parser = argparse.ArgumentParser(
        description=(
            "Sequentially load each benchmark backbone and run one minimal "
            "training/validation batch"
        )
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=backbones,
        default=backbones,
        help="Backbone configs to check (default: every benchmark config)",
    )
    parser.add_argument("--probe", choices=PROBES, default="salad")
    parser.add_argument(
        "--devices",
        default="0",
        help="Lightning device selection, for example 0, 0,1, or auto",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Places per GPU for the smoke step (default: 2)",
    )
    parser.add_argument(
        "--images-per-place",
        type=int,
        default=2,
        help="Images sampled for each place during the smoke step (default: 2)",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="ARG",
        help="Extra run.py argument; repeat as needed (for example --extra=--compile)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first failed backbone instead of testing the rest",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.images_per_place < 2:
        parser.error("--images-per-place must be at least 2 for metric learning")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    return args


def build_command(backbone: str, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "run.py"),
        "--config",
        str(CONFIG_ROOT / f"{backbone}.yaml"),
        "--probe",
        args.probe,
        "--seed",
        str(args.seed),
        "--devices",
        args.devices,
        "--batch_size",
        str(args.batch_size),
        "--img_per_place",
        str(args.images_per_place),
        "--num_workers",
        str(args.num_workers),
        "--dev",
        *args.extra,
    ]


@dataclass(frozen=True)
class SmokeResult:
    backbone: str
    returncode: int
    elapsed_seconds: float

    @property
    def passed(self) -> bool:
        return self.returncode == 0


def display_summary(results: list[SmokeResult]) -> None:
    print("\nBackbone smoke-test summary", flush=True)
    print("-" * 60, flush=True)
    for result in results:
        status = "PASS" if result.passed else f"FAIL ({result.returncode})"
        print(
            f"{result.backbone:<20} {status:<12} {result.elapsed_seconds:>8.1f}s",
            flush=True,
        )
    print("-" * 60, flush=True)
    passed = sum(result.passed for result in results)
    print(f"Passed {passed}/{len(results)} backbone checks", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results: list[SmokeResult] = []
    total = len(args.backbones)

    for index, backbone in enumerate(args.backbones, start=1):
        command = build_command(backbone, args)
        print(f"\n[{index}/{total}] {backbone}", flush=True)
        print(shlex.join(command), flush=True)
        if args.dry_run:
            continue

        started = time.monotonic()
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        result = SmokeResult(
            backbone=backbone,
            returncode=completed.returncode,
            elapsed_seconds=time.monotonic() - started,
        )
        results.append(result)
        print("PASS" if result.passed else "FAIL", flush=True)
        if not result.passed and args.fail_fast:
            break

    if args.dry_run:
        return 0
    display_summary(results)
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
