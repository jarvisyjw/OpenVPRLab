from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "train",
    "seed": 42,
    "silent": False,
    "compile": False,
    "dev": False,
    "display_theme": "default",
    "datamodule": {
        "train_set_name": "gsv-cities-light",
        "cities": "all",
        "val_set_names": ["msls-val"],
        "train_image_size": [320, 320],
        "val_image_size": None,
        "batch_size": 60,
        "img_per_place": 4,
        "num_workers": 8,
    },
    "backbone": {
        "module": "src.models.backbones",
        "class": "ResNet",
        "params": {},
    },
    "aggregator": {
        "module": "src.models.aggregators",
        "class": "MixVPR",
        "params": {},
    },
    "loss_function": {
        "module": "src.losses",
        "class": "VPRLossFunction",
        "params": {},
    },
    "trainer": {
        "optimizer": "adamw",
        "lr": 6e-5,
        "backbone_lr": None,
        "aggregator_lr": None,
        "wd": 9.5e-9,
        "momentum": 0.9,
        "warmup": 0,
        "lr_sched": "linear",
        "lr_sched_args": {
            "start_factor": 1.0,
            "end_factor": 0.2,
            "total_iters": "auto",
        },
        "milestones": [10, 20, 30],
        "lr_mult": 0.1,
        "max_epochs": 40,
        "cross_device_batch": True,
        "global_token_source": "backbone",
    },
    "runtime": {
        "accelerator": "auto",
        "devices": "auto",
        "strategy": "auto",
        "precision": "16-mixed",
        "accumulate_grad_batches": 1,
        "num_nodes": 1,
        "deterministic": False,
    },
    "checkpoint": {
        "resume": None,
        "weights": None,
        "strict": True,
        "monitor": "val/msls-val/R1",
        "save_top_k": 3,
        "save_last": True,
    },
    "evaluation": {
        "k_values": [1, 5, 10, 15],
        "descriptor_output": None,
    },
    "inference": {
        "input": None,
        "output": "descriptors.npz",
        "recursive": True,
    },
}

PROBE_PRESETS: dict[str, dict[str, Any]] = {
    "salad": {
        "module": "src.models.aggregators",
        "class": "SALAD",
        "params": {
            "num_channels": None,
            "num_clusters": 64,
            "cluster_dim": 128,
            "token_dim": 256,
            "dropout": 0.0,
        },
    },
    "boq": {
        "module": "src.models.aggregators",
        "class": "BoQ",
        "params": {
            "in_channels": None,
            "proj_channels": 512,
            "num_queries": 32,
            "num_layers": 2,
            "row_dim": 32,
        },
    },
    "gem": {
        "module": "src.models.aggregators",
        "class": "GeMPool",
        "params": {
            "in_channels": None,
            "out_dim": 4096,
            "p": 3.0,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _parse_devices(value: str) -> str | int | list[int]:
    if value == "auto":
        return value
    if "," in value:
        return [int(device.strip()) for device in value.split(",")]
    return int(value)


def _load_yaml_config(path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path in stack:
        cycle = " -> ".join(str(item) for item in (*stack, path))
        raise ValueError(f"Config inheritance cycle: {cycle}")
    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"The YAML config root must be a mapping: {path}")

    parents = loaded.pop("inherits", [])
    if isinstance(parents, (str, Path)):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        _deep_merge(merged, _load_yaml_config(parent_path, (*stack, path)))
    return _deep_merge(merged, loaded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, test, and export descriptors with OpenVPRLab"
    )
    parser.add_argument("--config", type=Path, help="YAML experiment configuration")
    parser.add_argument(
        "--mode",
        choices=("train", "test", "export", "infer"),
        help="Execution mode (overrides the YAML mode)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Legacy alias for --mode train",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--display_theme", type=str)

    parser.add_argument("--train_set", type=str)
    parser.add_argument("--val_sets", nargs="+")
    parser.add_argument("--train_image_size", type=int, nargs=2)
    parser.add_argument("--val_image_size", type=int, nargs=2)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--img_per_place", type=int)
    parser.add_argument("--num_workers", type=int)

    parser.add_argument("--backbone", type=str)
    parser.add_argument(
        "--num_unfrozen_blocks",
        type=int,
        help="Number of final backbone transformer blocks to fine-tune",
    )
    parser.add_argument(
        "--adapter_rank",
        "--adapter-rank",
        dest="adapter_rank",
        type=int,
        choices=(16, 32, 64),
        help="Enable the MASt3R post-encoder retrieval adapter at this rank",
    )
    parser.add_argument(
        "--adapter_dropout",
        "--adapter-dropout",
        dest="adapter_dropout",
        type=float,
        help="Dropout probability in the MASt3R post-encoder adapter",
    )
    parser.add_argument(
        "--lora_rank",
        "--lora-rank",
        dest="lora_rank",
        type=int,
        choices=(4, 8, 16),
        help="Dual-path MASt3R LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        "--lora-alpha",
        dest="lora_alpha",
        type=float,
        help="Dual-path MASt3R LoRA alpha (default: twice the rank)",
    )
    parser.add_argument(
        "--lora_dropout",
        "--lora-dropout",
        dest="lora_dropout",
        type=float,
        help="Dropout probability in each dual-path LoRA branch",
    )
    parser.add_argument("--aggregator", type=str)
    parser.add_argument(
        "--probe",
        choices=tuple(PROBE_PRESETS),
        help="Use a controlled SALAD, BoQ, or GeM probe preset",
    )
    parser.add_argument("--loss_function", type=str)

    parser.add_argument("--optimizer", type=str)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--backbone_lr", type=float)
    parser.add_argument("--aggregator_lr", type=float)
    parser.add_argument("--wd", type=float)
    parser.add_argument("--momentum", type=float)
    parser.add_argument("--warmup", type=int)
    parser.add_argument(
        "--lr_sched",
        choices=("linear", "multistep", "none"),
        help="Learning-rate scheduler (overrides trainer.lr_sched)",
    )
    parser.add_argument("--milestones", nargs="+", type=int)
    parser.add_argument("--lr_mult", type=float)
    parser.add_argument("--max_epochs", type=int)

    parser.add_argument("--resume", type=Path, help="Resume full training state")
    parser.add_argument(
        "--weights",
        "--checkpoint",
        dest="weights",
        type=Path,
        help="Load model weights without optimizer/trainer state",
    )
    parser.add_argument("--input", type=Path, help="Image, directory, or manifest")
    parser.add_argument("--output", type=Path, help="Descriptor .npz file or directory")
    parser.add_argument("--devices", type=_parse_devices)
    parser.add_argument("--strategy", type=str)
    parser.add_argument("--precision", type=str)
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        help="Number of microbatches to accumulate before each optimizer step",
    )
    parser.add_argument(
        "--log_dir",
        type=Path,
        help="TensorBoard and checkpoint output root",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    config = deepcopy(DEFAULT_CONFIG)
    if args.config is not None:
        _deep_merge(config, _load_yaml_config(args.config))

    mode = "train" if args.train else args.mode
    if mode is not None:
        config["mode"] = mode

    simple_overrides = ("seed", "display_theme")
    for key in simple_overrides:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in ("silent", "compile", "dev"):
        if getattr(args, key):
            config[key] = True

    datamodule_keys = {
        "train_set": "train_set_name",
        "val_sets": "val_set_names",
        "train_image_size": "train_image_size",
        "val_image_size": "val_image_size",
        "batch_size": "batch_size",
        "img_per_place": "img_per_place",
        "num_workers": "num_workers",
    }
    for argument, config_key in datamodule_keys.items():
        value = getattr(args, argument)
        if value is not None:
            config["datamodule"][config_key] = value

    component_keys = {
        "backbone": "backbone",
        "aggregator": "aggregator",
        "loss_function": "loss_function",
    }
    for argument, section in component_keys.items():
        value = getattr(args, argument)
        if value is not None:
            config[section]["class"] = value
    if args.num_unfrozen_blocks is not None:
        if args.num_unfrozen_blocks < 0:
            raise ValueError("--num_unfrozen_blocks must be non-negative")
        config["backbone"]["params"]["num_unfrozen_blocks"] = args.num_unfrozen_blocks
    if args.adapter_rank is not None:
        config["backbone"]["params"]["adapter_rank"] = args.adapter_rank
    if args.adapter_dropout is not None:
        if not 0.0 <= args.adapter_dropout < 1.0:
            raise ValueError("--adapter_dropout must be in [0, 1)")
        config["backbone"]["params"]["adapter_dropout"] = args.adapter_dropout
    if args.lora_rank is not None:
        config["backbone"]["params"]["lora_rank"] = args.lora_rank
        if args.lora_alpha is None:
            config["backbone"]["params"]["lora_alpha"] = 2 * args.lora_rank
    if args.lora_alpha is not None:
        if args.lora_alpha <= 0:
            raise ValueError("--lora_alpha must be positive")
        config["backbone"]["params"]["lora_alpha"] = args.lora_alpha
    if args.lora_dropout is not None:
        if not 0.0 <= args.lora_dropout < 1.0:
            raise ValueError("--lora_dropout must be in [0, 1)")
        config["backbone"]["params"]["lora_dropout"] = args.lora_dropout
    if args.probe is not None:
        config["aggregator"] = deepcopy(PROBE_PRESETS[args.probe])

    trainer_keys = (
        "optimizer",
        "lr",
        "backbone_lr",
        "aggregator_lr",
        "wd",
        "momentum",
        "warmup",
        "lr_sched",
        "milestones",
        "lr_mult",
        "max_epochs",
    )
    for key in trainer_keys:
        value = getattr(args, key)
        if value is not None:
            config["trainer"][key] = value

    for key in ("resume", "weights"):
        value = getattr(args, key)
        if value is not None:
            config["checkpoint"][key] = str(value.expanduser())
    for key in ("devices", "strategy", "precision", "accumulate_grad_batches"):
        value = getattr(args, key)
        if value is not None:
            if key == "accumulate_grad_batches" and value < 1:
                raise ValueError("--accumulate_grad_batches must be at least 1")
            config["runtime"][key] = value
    if args.log_dir is not None:
        config["log_dir"] = str(args.log_dir.expanduser())
    if args.input is not None:
        config["inference"]["input"] = str(args.input.expanduser())
    if args.output is not None:
        target = str(args.output.expanduser())
        if config["mode"] == "infer":
            config["inference"]["output"] = target
        else:
            config["evaluation"]["descriptor_output"] = target
    return config


if __name__ == "__main__":
    print(yaml.safe_dump(parse_args(), sort_keys=False))
