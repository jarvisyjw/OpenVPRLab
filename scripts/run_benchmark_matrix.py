from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "config" / "benchmark"
BACKBONES = (
    "dinov2_vitb",
    "dinov3",
    "pi3",
    "vggt",
    "vggt_omega",
    "da3",
    "mast3r",
)
PROBES = ("salad", "boq", "gem")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a reproducible backbone × probe × seed benchmark matrix"
    )
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=BACKBONES)
    parser.add_argument("--probes", nargs="+", choices=PROBES, default=PROBES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--devices",
        default="auto",
        help="Lightning device selection, for example auto, 2, or 0,1",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="Additional run.py argument; repeat for multiple arguments",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    for backbone in args.backbones:
        for probe in args.probes:
            for seed in args.seeds:
                command = [
                    sys.executable,
                    str(PROJECT_ROOT / "run.py"),
                    "--config",
                    str(CONFIG_ROOT / f"{backbone}.yaml"),
                    "--probe",
                    probe,
                    "--seed",
                    str(seed),
                    "--devices",
                    args.devices,
                    *args.extra,
                ]
                print(shlex.join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
