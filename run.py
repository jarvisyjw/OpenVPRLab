from __future__ import annotations

import importlib
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from rich.traceback import install

from argparser import parse_args
from src.core.vpr_datamodule import VPRDataModule
from src.core.vpr_framework import VPRFramework
from src.models.backbones.common import unwrap_state_dict
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Precision bf16-mixed is not supported by the model summary.*",
    category=UserWarning,
)

install()



def get_run_timestamp() -> str:
    """Return one timestamp shared by the parent process and its DDP workers."""
    return os.environ.setdefault(
        "OPENVPR_RUN_TIMESTAMP",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )


def get_instance(spec: dict[str, Any]):
    module = importlib.import_module(spec["module"])
    component = getattr(module, spec["class"])
    return component(**dict(spec.get("params") or {}))


def build_components(config: dict[str, Any]):
    backbone = get_instance(config["backbone"])
    aggregator_spec = config["aggregator"]
    aggregator_params = dict(aggregator_spec.get("params") or {})
    for channel_key in ("in_channels", "num_channels"):
        if channel_key in aggregator_params and aggregator_params[channel_key] is None:
            aggregator_params[channel_key] = backbone.out_channels
    aggregator = get_instance({**aggregator_spec, "params": aggregator_params})
    loss_function = get_instance(config["loss_function"])
    return backbone, aggregator, loss_function


def build_datamodule(config: dict[str, Any]) -> VPRDataModule:
    params = dict(config["datamodule"])
    params["inference_input"] = config["inference"].get("input")
    params["inference_recursive"] = config["inference"].get("recursive", True)
    return VPRDataModule(**params)


def build_model(config: dict[str, Any]) -> VPRFramework:
    backbone, aggregator, loss_function = build_components(config)
    trainer_config = config["trainer"]
    mode = config["mode"]
    descriptor_output = config["evaluation"].get("descriptor_output")
    if mode == "infer":
        descriptor_output = config["inference"].get("output")
    return VPRFramework(
        backbone=backbone,
        aggregator=aggregator,
        loss_function=loss_function,
        optimizer=trainer_config["optimizer"],
        lr=trainer_config["lr"],
        backbone_lr=trainer_config.get("backbone_lr"),
        aggregator_lr=trainer_config.get("aggregator_lr"),
        weight_decay=trainer_config["wd"],
        momentum=trainer_config.get("momentum", 0.9),
        warmup_steps=trainer_config["warmup"],
        lr_sched=trainer_config.get("lr_sched", "linear"),
        lr_sched_args=trainer_config.get("lr_sched_args"),
        milestones=trainer_config["milestones"],
        lr_mult=trainer_config["lr_mult"],
        cross_device_batch=trainer_config.get("cross_device_batch", True),
        global_token_source=trainer_config.get("global_token_source", "backbone"),
        k_values=config["evaluation"]["k_values"],
        descriptor_output=descriptor_output,
        verbose=not config["silent"],
        config_dict=config,
    )


def _strip_uniform_prefix(state_dict: dict[str, torch.Tensor], prefix: str):
    if state_dict and all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix) :]: value for key, value in state_dict.items()}
    return state_dict


def load_weights(
    model: VPRFramework,
    checkpoint_path: str | Path,
    *,
    strict: bool,
) -> None:
    checkpoint_path = Path(checkpoint_path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = unwrap_state_dict(payload)
    for prefix in ("module.", "_orig_mod."):
        state_dict = _strip_uniform_prefix(state_dict, prefix)
    incompatible = model.load_state_dict(state_dict, strict=strict)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            "Weights loaded with incompatible keys:\n"
            f"  missing: {list(incompatible.missing_keys)}\n"
            f"  unexpected: {list(incompatible.unexpected_keys)}"
        )


def build_callbacks(config: dict[str, Any], mode: str):
    from src.utils.callbacks import (
        CustomRichProgressBar,
        CustomRRichModelSummary,
        DatamoduleSummary,
    )

    callbacks = [CustomRichProgressBar(config["display_theme"])]
    if mode != "train":
        return callbacks

    checkpoint_config = config["checkpoint"]
    callbacks.extend(
        [
            ModelCheckpoint(
                monitor=checkpoint_config["monitor"],
                filename="epoch={epoch:03d}-step={step}",
                auto_insert_metric_name=False,
                save_weights_only=False,
                save_top_k=checkpoint_config["save_top_k"],
                save_last=checkpoint_config["save_last"],
                mode="max",
            ),
            DatamoduleSummary(config["display_theme"]),
            CustomRRichModelSummary(config["display_theme"]),
        ]
    )
    return callbacks


def build_trainer(config: dict[str, Any], model: VPRFramework) -> Trainer:
    runtime = config["runtime"]
    backbone_name = getattr(model.backbone, "backbone_name", type(model.backbone).__name__)
    logger = TensorBoardLogger(
        save_dir=str(config.get("log_dir", "./logs")),
        name=f"{backbone_name}/{type(model.aggregator).__name__}",
        version=get_run_timestamp(),
        default_hp_metric=False,
    )
    return Trainer(
        accelerator=runtime["accelerator"],
        devices=runtime["devices"],
        strategy=runtime["strategy"],
        num_nodes=runtime.get("num_nodes", 1),
        precision=runtime["precision"],
        accumulate_grad_batches=runtime.get("accumulate_grad_batches", 1),
        deterministic=runtime.get("deterministic", False),
        logger=logger,
        max_epochs=config["trainer"]["max_epochs"],
        callbacks=build_callbacks(config, config["mode"]),
        num_sanity_val_steps=0,
        check_val_every_n_epoch=1,
        reload_dataloaders_every_n_epochs=1,
        log_every_n_steps=10,
        fast_dev_run=config["dev"],
        enable_model_summary=False,
        use_distributed_sampler=True,
    )


def validate_lifecycle_config(config: dict[str, Any]) -> None:
    mode = config["mode"]
    resume = config["checkpoint"].get("resume")
    weights = config["checkpoint"].get("weights")
    if mode != "train" and resume:
        raise ValueError("checkpoint.resume is only valid in train mode; use weights for evaluation")
    if resume and weights:
        raise ValueError("Choose either resume (full state) or weights (model only), not both")
    if mode in {"test", "export", "infer"} and not weights:
        raise ValueError(f"{mode} mode requires checkpoint.weights or --weights")
    if mode == "export" and not config["evaluation"].get("descriptor_output"):
        raise ValueError("export mode requires evaluation.descriptor_output or --output")
    if mode == "infer" and not config["inference"].get("input"):
        raise ValueError("infer mode requires inference.input or --input")


def main() -> None:
    config = parse_args()
    validate_lifecycle_config(config)
    seed_everything(config["seed"], workers=True)
    
    if torch.cuda.is_available():
        # for acceleration
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.enable_flash_sdp(True)    

    datamodule = build_datamodule(config)
    model = build_model(config)
    weights = config["checkpoint"].get("weights")
    if weights:
        load_weights(model, weights, strict=config["checkpoint"].get("strict", True))
    if config["compile"]:
        model = torch.compile(model)
    trainer = build_trainer(config, model)

    mode = config["mode"]
    if mode == "train":
        resume = config["checkpoint"].get("resume")
        if resume is not None and not Path(resume).expanduser().is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume}")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=resume)
    elif mode in {"test", "export"}:
        trainer.test(model=model, datamodule=datamodule)
    elif mode == "infer":
        trainer.predict(model=model, datamodule=datamodule, return_predictions=False)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
