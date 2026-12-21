#!/usr/bin/env python3
"""Clone external backbone repositories and configure their local paths."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ExternalRepository:
    name: str
    url: str
    directory: str
    config_entries: tuple[tuple[str, str], ...]


REPOSITORIES = (
    ExternalRepository(
        "Depth Anything V2",
        "https://github.com/DepthAnything/Depth-Anything-V2.git",
        "Depth-Anything-V2",
        (("depth_anything_v2_vitb14.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "MoGe",
        "https://github.com/microsoft/MoGe.git",
        "MoGe",
        (("moge2_vitb14.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "Pi3",
        "https://github.com/yyfz/Pi3.git",
        "Pi3",
        (("pi3.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "VGGT",
        "https://github.com/facebookresearch/vggt.git",
        "vggt",
        (("vggt.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "VGGT-Omega",
        "https://github.com/facebookresearch/vggt-omega.git",
        "vggt-omega",
        (("vggt_omega.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "Depth Anything 3",
        "https://github.com/ByteDance-Seed/Depth-Anything-3.git",
        "da3",
        (("da3.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "MASt3R",
        "https://github.com/naver/mast3r.git",
        "mast3r",
        (("mast3r.yaml", "repo_path"),),
    ),
    ExternalRepository(
        "DINOv2",
        "https://github.com/facebookresearch/dinov2.git",
        "dinov2",
        (("dinov2_vitb.yaml", "repository"),),
    ),
    ExternalRepository(
        "DINOv3",
        "https://github.com/facebookresearch/dinov3.git",
        "dinov3",
        (("dinov3.yaml", "repository"), ("dinov3_vitb.yaml", "repository")),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=PROJECT_ROOT / "external",
        help="clone destination (default: <project>/external)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=PROJECT_ROOT / "config" / "benchmark",
        help="benchmark config directory (default: <project>/config/benchmark)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned clones and config changes without making them",
    )
    return parser.parse_args()


def clone_repository(repository: ExternalRepository, destination: Path) -> None:
    if destination.exists():
        if not (destination / ".git").exists():
            raise RuntimeError(
                f"Refusing to use existing non-Git path for {repository.name}: "
                f"{destination}"
            )
        print(f"Using existing {repository.name} checkout: {destination}")
    else:
        print(f"Cloning {repository.name} into {destination}")
        subprocess.run(
            ["git", "clone", "--recursive", repository.url, str(destination)],
            check=True,
        )

    # This is harmless for repositories without submodules and completes an
    # interrupted or non-recursive clone without changing the checked-out ref.
    subprocess.run(
        ["git", "-C", str(destination), "submodule", "update", "--init", "--recursive"],
        check=True,
    )


def replace_yaml_path(contents: str, key: str, path: Path, config_path: Path) -> str:
    pattern = re.compile(rf"^(?P<prefix>\s*{re.escape(key)}\s*:)\s*.*$", re.MULTILINE)
    matches = list(pattern.finditer(contents))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one '{key}' entry in {config_path}, found {len(matches)}"
        )
    # JSON string syntax is also valid YAML and safely handles spaces and symbols.
    value = json.dumps(path.resolve().as_posix())
    return pattern.sub(rf"\g<prefix> {value}", contents, count=1)


def configured_files(config_dir: Path, external_dir: Path) -> dict[Path, str]:
    updates: dict[Path, str] = {}
    for repository in REPOSITORIES:
        checkout = external_dir / repository.directory
        for filename, key in repository.config_entries:
            config_path = config_dir / filename
            if not config_path.is_file():
                raise FileNotFoundError(f"Benchmark config not found: {config_path}")
            original = config_path.read_text(encoding="utf-8")
            updates[config_path] = replace_yaml_path(original, key, checkout, config_path)
    return updates


def main() -> int:
    args = parse_args()
    external_dir = args.external_dir.expanduser().resolve()
    config_dir = args.config_dir.expanduser().resolve()

    # Validate every config before starting potentially lengthy clones.
    updates = configured_files(config_dir, external_dir)

    if args.dry_run:
        for repository in REPOSITORIES:
            destination = external_dir / repository.directory
            action = "use existing" if destination.exists() else f"clone {repository.url}"
            print(f"Would {action}: {destination}")
        for config_path in updates:
            print(f"Would update paths in {config_path}")
        return 0

    external_dir.mkdir(parents=True, exist_ok=True)
    for repository in REPOSITORIES:
        clone_repository(repository, external_dir / repository.directory)

    for config_path, contents in updates.items():
        config_path.write_text(contents, encoding="utf-8")
        print(f"Updated {config_path}")

    print("External repository setup complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
