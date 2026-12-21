from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as differentiable_all_gather

import src.utils as utils
from src.models.backbones import BackboneOutput, DualPathEncoderOutput
from src.utils.descriptor_io import save_descriptor_archive
from src.utils.distributed import (
    broadcast_metrics,
    gather_indexed_tensors,
)


class VPRFramework(L.LightningModule):
    def __init__(
        self,
        backbone,
        aggregator,
        loss_function,
        lr=6e-5,
        backbone_lr=None,
        aggregator_lr=None,
        optimizer="adamw",
        weight_decay=9.5e-9,
        momentum=0.9,
        warmup_steps=0,
        lr_sched="linear",
        lr_sched_args=None,
        milestones=(5, 10, 15),
        lr_mult=0.25,
        k_values=(1, 5, 10, 15),
        descriptor_output=None,
        cross_device_batch=True,
        global_token_source="backbone",
        verbose=True,
        config_dict=None,
    ):
        super().__init__()
        self.backbone = backbone
        self.aggregator = aggregator
        self.loss_function = loss_function
        self.lr = lr
        self.backbone_lr = lr if backbone_lr is None else backbone_lr
        self.aggregator_lr = lr if aggregator_lr is None else aggregator_lr
        self.optimizer_name = optimizer
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.warmup_steps = warmup_steps
        self.lr_sched_name = str(lr_sched).lower()
        self.lr_sched_args = dict(lr_sched_args or {})
        self.milestones = list(milestones)
        self.lr_mult = lr_mult
        self.k_values = list(k_values)
        self.descriptor_output = descriptor_output
        self.cross_device_batch = cross_device_batch
        if global_token_source not in {"backbone", "mean"}:
            raise ValueError("global_token_source must be 'backbone' or 'mean'")
        self.global_token_source = global_token_source
        self.verbose = verbose
        self.config_dict = config_dict or {}
        self._stage_outputs: dict[str, dict[int, list[tuple[torch.Tensor, torch.Tensor]]]] = {}

        if self.lr_sched_name == "linear" and self.warmup_steps:
            raise ValueError(
                "warmup_steps must be 0 when lr_sched='linear'; configure a single "
                "step-based schedule instead of combining two LR controllers"
            )

        # Classes are reconstructed by run.py before checkpoint state is loaded.
        self.save_hyperparameters(
            {
                "config": self.config_dict,
                "backbone_name": getattr(backbone, "backbone_name", type(backbone).__name__),
                "aggregator_name": type(aggregator).__name__,
            }
        )

    def forward(self, images):
        if getattr(self.backbone, "supports_dual_path", False):
            features = self.backbone(images, need_geometry=False, need_retrieval=True)
        else:
            features = self.backbone(images)
        if isinstance(features, DualPathEncoderOutput):
            if features.retrieval is None:
                raise RuntimeError("The dual-path backbone did not return retrieval features")
            features = features.retrieval
        if isinstance(features, BackboneOutput):
            if getattr(self.aggregator, "requires_global_token", False):
                global_token = (
                    features.global_token
                    if self.global_token_source == "backbone"
                    else None
                )
                if global_token is None:
                    global_token = features.local_features.flatten(2).mean(dim=-1)
                aggregator_input = (features.local_features, global_token)
            else:
                aggregator_input = features.local_features
        else:
            # Backwards compatibility for user-defined legacy backbones.
            aggregator_input = features
        return self.aggregator(aggregator_input)

    @staticmethod
    def _descriptors(model_output):
        if isinstance(model_output, (tuple, list)):
            return model_output[0]
        return model_output

    def configure_optimizers(self):
        param_groups = []
        backbone_params = [param for param in self.backbone.parameters() if param.requires_grad]
        aggregator_params = [param for param in self.aggregator.parameters() if param.requires_grad]
        if backbone_params:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": self.backbone_lr,
                    "weight_decay": self.weight_decay,
                    "name": "backbone",
                }
            )
        if aggregator_params:
            param_groups.append(
                {
                    "params": aggregator_params,
                    "lr": self.aggregator_lr,
                    "weight_decay": self.weight_decay,
                    "name": "aggregator",
                }
            )
        if not param_groups:
            raise ValueError("The backbone and aggregator contain no trainable parameters")

        if self.optimizer_name.lower() == "sgd":
            optimizer = torch.optim.SGD(param_groups, momentum=self.momentum)
        elif self.optimizer_name.lower() == "adamw":
            optimizer = torch.optim.AdamW(param_groups)
        else:
            raise ValueError(f"Optimizer {self.optimizer_name} is not supported")

        if self.lr_sched_name == "linear":
            scheduler_args = {
                "start_factor": 1.0,
                "end_factor": 0.2,
                "total_iters": "auto",
            }
            scheduler_args.update(self.lr_sched_args)
            if scheduler_args.get("total_iters") in (None, "auto"):
                # Decay over exactly the optimizer steps this run will take, so
                # every run ends at end_factor whatever the device count,
                # dataset size or gradient accumulation.
                scheduler_args["total_iters"] = int(self.trainer.estimated_stepping_batches)
            if self.verbose and self.global_rank == 0:
                print(f"LinearLR schedule: {scheduler_args}")
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                **scheduler_args,
            )
            interval = "step"
        elif self.lr_sched_name in {"multistep", "multi_step"}:
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=self.milestones,
                gamma=self.lr_mult,
            )
            interval = "epoch"
        elif self.lr_sched_name in {"none", "null"}:
            return optimizer
        else:
            raise ValueError(
                f"LR scheduler {self.lr_sched_name!r} is not supported; "
                "choose linear, multistep, or none"
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": interval,
                "frequency": 1,
            },
        }

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        if self.warmup_steps and self.trainer.global_step < self.warmup_steps:
            scale = float(self.trainer.global_step + 1) / float(self.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = scale * group["initial_lr"]
        optimizer.step(closure=optimizer_closure)
        for group in optimizer.param_groups:
            self.log(
                f"_LR/{group.get('name', 'group')}",
                group["lr"],
                prog_bar=False,
                logger=True,
                sync_dist=True,
            )

    @torch.compiler.disable()
    def compute_loss(self, descriptors, labels):
        return self.loss_function(descriptors, labels)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        places, views, channels, height, width = images.shape
        images = images.reshape(places * views, channels, height, width)
        labels = labels.reshape(-1)
        descriptors = self._descriptors(self(images))
        if self.cross_device_batch and dist.is_available() and dist.is_initialized():
            # Metric learning benefits from negatives on every process. The
            # differentiable collective propagates gradients to each rank's
            # local descriptors; labels use the cheaper regular collective.
            descriptors = torch.cat(differentiable_all_gather(descriptors), dim=0)
            gathered_labels = [torch.empty_like(labels) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered_labels, labels)
            labels = torch.cat(gathered_labels, dim=0)
        loss, batch_accuracy = self.compute_loss(descriptors, labels)
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=places,
        )
        self.log(
            "train/batch_acc",
            batch_accuracy,
            prog_bar=True,
            logger=True,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            batch_size=places,
        )
        return loss

    def _reset_stage_outputs(self, stage: str, num_dataloaders: int) -> None:
        self._stage_outputs[stage] = {idx: [] for idx in range(num_dataloaders)}

    def on_validation_epoch_start(self):
        num_dataloaders = len(self.trainer.datamodule.val_datasets)
        self._reset_stage_outputs("validation", num_dataloaders)

    def on_test_epoch_start(self):
        num_dataloaders = len(self.trainer.datamodule.val_datasets)
        self._reset_stage_outputs("test", num_dataloaders)

    def on_predict_epoch_start(self):
        self._reset_stage_outputs("predict", 1)

    def _descriptor_step(self, stage: str, batch, dataloader_idx: int = 0):
        images, indices = batch
        descriptors = self._descriptors(self(images)).detach()
        self._stage_outputs[stage][dataloader_idx].append(
            (indices.detach().cpu(), descriptors.cpu())
        )

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        self._descriptor_step("validation", batch, dataloader_idx)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        self._descriptor_step("test", batch, dataloader_idx)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        self._descriptor_step("predict", batch, dataloader_idx)

    def _gather_stage_dataloader(
        self,
        stage: str,
        dataloader_idx: int,
        expected_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self._stage_outputs[stage][dataloader_idx]
        if not outputs:
            raise RuntimeError(
                f"Rank {self.global_rank} produced no descriptors for "
                f"{stage} dataloader {dataloader_idx}"
            )
        indices = torch.cat([item[0] for item in outputs]).to(self.device)
        descriptors = torch.cat([item[1] for item in outputs]).to(self.device)
        indices, descriptors = gather_indexed_tensors(indices, descriptors)
        if indices.numel() != expected_size:
            raise RuntimeError(
                f"Expected {expected_size} unique descriptors after distributed gather, "
                f"got {indices.numel()}. Missing or duplicate dataset indices remain."
            )
        expected_indices = torch.arange(expected_size, device=indices.device)
        if not torch.equal(indices, expected_indices):
            raise RuntimeError("Gathered descriptor indices do not cover the complete dataset")
        return indices, descriptors

    @staticmethod
    def _image_paths(dataset) -> list[str]:
        paths = getattr(dataset, "image_paths", None)
        if paths is None:
            raise AttributeError(
                f"{type(dataset).__name__} must expose image_paths for descriptor export"
            )
        base = Path(getattr(dataset, "dataset_path", "."))
        resolved = []
        for path in paths:
            path = Path(str(path))
            resolved.append(str(path if path.is_absolute() else base / path))
        return resolved

    def _finalize_retrieval_stage(self, stage: str) -> None:
        if self.trainer.fast_dev_run:
            self._stage_outputs[stage].clear()
            return
        datamodule = self.trainer.datamodule
        recalls_for_display = []
        for dataloader_idx, dataset in enumerate(datamodule.val_datasets):
            indices, descriptors = self._gather_stage_dataloader(
                stage,
                dataloader_idx,
                len(dataset),
            )
            dataset_name = datamodule.val_set_names[dataloader_idx]
            rank_zero_metrics = None
            descriptors_np = None
            indices_np = None
            if self.trainer.is_global_zero:
                descriptors_np = descriptors.float().cpu().numpy()
                indices_np = indices.cpu().numpy()
                rank_zero_metrics = utils.compute_recall_performance(
                    descriptors_np,
                    dataset.num_references,
                    dataset.num_queries,
                    dataset.ground_truth,
                    k_values=self.k_values,
                )
                if self.descriptor_output is not None:
                    save_descriptor_archive(
                        self.descriptor_output,
                        dataset_name=dataset_name,
                        descriptors=descriptors_np,
                        indices=indices_np,
                        image_paths=self._image_paths(dataset),
                        num_references=dataset.num_references,
                        num_queries=dataset.num_queries,
                    )

            recalls = broadcast_metrics(rank_zero_metrics, self.k_values, self.device)
            metric_prefix = "val" if stage == "validation" else "test"
            # self.log_dict(
            #     {
            #         f"{metric_prefix}/{dataset_name}/R{k}": value
            #         for k, value in recalls.items()
            #     },
            #     prog_bar=False,
            #     logger=True,
            #     sync_dist=False,
            # )
            # modify for distributed training
            self.log_dict(
                {
                    f"{metric_prefix}/{dataset_name}/R{k}": value
                    for k, value in recalls.items()
                },
                prog_bar=False,
                logger=True,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            recalls_for_display.append(recalls)

        if (
            self.verbose
            and self.trainer.is_global_zero
            and recalls_for_display
        ):
            utils.display_recall_performance(
                recalls_for_display,
                datamodule.val_set_names,
                title=f"{stage.title()} Recall@k",
            )
        self._stage_outputs[stage].clear()

    def on_validation_epoch_end(self):
        self._finalize_retrieval_stage("validation")

    def on_test_epoch_end(self):
        self._finalize_retrieval_stage("test")

    def on_predict_epoch_end(self):
        dataset = self.trainer.datamodule.predict_dataset
        indices, descriptors = self._gather_stage_dataloader(
            "predict",
            0,
            len(dataset),
        )
        if self.trainer.is_global_zero:
            if self.descriptor_output is None:
                raise ValueError("descriptor_output is required for inference")
            save_descriptor_archive(
                self.descriptor_output,
                dataset_name="inference",
                descriptors=descriptors.float().cpu().numpy(),
                indices=indices.cpu().numpy(),
                image_paths=dataset.image_paths,
            )
        self._stage_outputs["predict"].clear()
