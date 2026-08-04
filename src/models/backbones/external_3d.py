from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .common import (
    BackboneOutput,
    DinoLikeBackbone,
    ImageNetNormalizedBackbone,
    add_external_repo_to_path,
    configure_trainable_blocks,
    flatten_blocks,
    load_module_checkpoint,
    tokens_to_feature_map,
)


def _module_dim(module: nn.Module) -> int:
    for name in ("embed_dim", "num_features"):
        value = getattr(module, name, None)
        if value is not None:
            return int(value)
    norm = getattr(module, "norm", None)
    normalized_shape = getattr(norm, "normalized_shape", None)
    if normalized_shape:
        return int(normalized_shape[-1])
    raise AttributeError(f"Cannot infer feature dimension from {type(module).__name__}")


def _module_patch_size(module: nn.Module, default: int) -> int | tuple[int, int]:
    patch_size = getattr(module, "patch_size", default)
    if isinstance(patch_size, (tuple, list)):
        return tuple(int(v) for v in patch_size)
    return int(patch_size)


class Pi3Encoder(DinoLikeBackbone):
    """The DINOv2 ViT-L/14-register encoder after π³ pretraining."""

    def __init__(
        self,
        repo_path: str | None = None,
        model_id: str = "yyfz233/Pi3",
        checkpoint_path: str | None = None,
        checkpoint_key: str | None = None,
        strict: bool = True,
        num_unfrozen_blocks: int = 0,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        add_external_repo_to_path(repo_path, "Pi3")
        try:
            from pi3.models.pi3 import Pi3
        except ImportError as exc:
            raise ImportError(
                "Pi3 is not importable. Install it or set backbone.params.repo_path "
                "to a Pi3 source checkout."
            ) from exc

        model_kwargs = model_kwargs or {}
        if checkpoint_path is None:
            model = Pi3.from_pretrained(model_id, **model_kwargs)
        else:
            model = Pi3(**model_kwargs)
            load_module_checkpoint(
                model,
                checkpoint_path,
                checkpoint_key=checkpoint_key,
                strict=strict,
            )
        encoder = model.encoder
        super().__init__(
            encoder,
            backbone_name="pi3_dinov2_vitl14_reg",
            patch_size=_module_patch_size(encoder, 14),
            out_channels=_module_dim(encoder),
            num_unfrozen_blocks=num_unfrozen_blocks,
        )


class VGGTEncoder(DinoLikeBackbone):
    """The visual DINOv2 encoder stored in a trained VGGT checkpoint."""

    def __init__(
        self,
        repo_path: str | None = None,
        model_id: str = "facebook/VGGT-1B",
        checkpoint_path: str | None = None,
        checkpoint_key: str | None = None,
        strict: bool = True,
        num_unfrozen_blocks: int = 0,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        add_external_repo_to_path(repo_path, "VGGT")
        try:
            from vggt.models.vggt import VGGT
        except ImportError as exc:
            raise ImportError(
                "VGGT is not importable. Install it or set backbone.params.repo_path "
                "to a VGGT source checkout."
            ) from exc

        model_kwargs = model_kwargs or {}
        if checkpoint_path is None:
            model = VGGT.from_pretrained(model_id, **model_kwargs)
        else:
            model = VGGT(**model_kwargs)
            load_module_checkpoint(
                model,
                checkpoint_path,
                checkpoint_key=checkpoint_key,
                strict=strict,
            )
        encoder = model.aggregator.patch_embed
        super().__init__(
            encoder,
            backbone_name="vggt_dinov2_encoder",
            patch_size=_module_patch_size(encoder, model.aggregator.patch_size),
            out_channels=_module_dim(encoder),
            num_unfrozen_blocks=num_unfrozen_blocks,
        )


class VGGTOmegaEncoder(DinoLikeBackbone):
    """The DINOv3 visual encoder stored in a trained VGGT-Ω checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | None,
        repo_path: str | None = None,
        checkpoint_key: str | None = None,
        strict: bool = True,
        num_unfrozen_blocks: int = 0,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if checkpoint_path is None:
            raise ValueError(
                "VGGTOmegaEncoder requires the gated VGGT-Omega checkpoint_path"
            )
        add_external_repo_to_path(repo_path, "VGGT-Omega")
        try:
            from vggt_omega.models import VGGTOmega
        except ImportError as exc:
            raise ImportError(
                "VGGT-Omega is not importable. Install it or set "
                "backbone.params.repo_path to a VGGT-Omega source checkout."
            ) from exc

        model = VGGTOmega(**(model_kwargs or {}))
        load_module_checkpoint(
            model,
            checkpoint_path,
            checkpoint_key=checkpoint_key,
            strict=strict,
        )
        encoder = model.aggregator.patch_embed
        super().__init__(
            encoder,
            backbone_name="vggt_omega_dinov3_encoder",
            patch_size=_module_patch_size(encoder, model.aggregator.patch_size),
            out_channels=_module_dim(encoder),
            num_unfrozen_blocks=num_unfrozen_blocks,
        )


class DA3Encoder(ImageNetNormalizedBackbone):
    """The geometry-trained DINO encoder inside Depth Anything 3."""

    def __init__(
        self,
        repo_path: str | None = None,
        model_id: str = "depth-anything/DA3-LARGE",
        checkpoint_path: str | None = None,
        checkpoint_key: str | None = None,
        strict: bool = True,
        num_unfrozen_blocks: int = 0,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        add_external_repo_to_path(repo_path, "Depth-Anything-3")
        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise ImportError(
                "Depth Anything 3 is not importable. Install it or set "
                "backbone.params.repo_path to its source checkout."
            ) from exc

        model_kwargs = model_kwargs or {}
        if checkpoint_path is None:
            api_model = DepthAnything3.from_pretrained(model_id, **model_kwargs)
        else:
            api_model = DepthAnything3(**model_kwargs)
            load_module_checkpoint(
                api_model,
                checkpoint_path,
                checkpoint_key=checkpoint_key,
                strict=strict,
            )

        self.encoder = api_model.model.backbone.pretrained
        self.patch_size = _module_patch_size(self.encoder, 14)
        base_dim = _module_dim(self.encoder)
        self.out_channels = base_dim * (2 if getattr(self.encoder, "cat_token", False) else 1)
        self.backbone_name = f"da3_encoder_{Path(model_id).name.lower()}"
        self.num_unfrozen_blocks = num_unfrozen_blocks
        blocks = flatten_blocks(getattr(self.encoder, "blocks", None))
        self._frozen_blocks, self._trainable_blocks = configure_trainable_blocks(
            self.encoder,
            blocks,
            num_unfrozen_blocks,
            train_norm=getattr(self.encoder, "norm", None),
        )

    def train(self, mode: bool = True) -> "DA3Encoder":
        super().train(mode)
        for block in self._frozen_blocks:
            block.eval()
        if self.num_unfrozen_blocks == 0:
            self.encoder.eval()
        return self

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        normalized = self.normalize(images).unsqueeze(1)
        outputs, _ = self.encoder.get_intermediate_layers(normalized, n=1)
        patch_tokens, _camera_token = outputs[-1]
        patch_tokens = patch_tokens[:, 0]
        global_token = patch_tokens.mean(dim=1)
        local_features = tokens_to_feature_map(
            patch_tokens,
            images.shape[-2:],
            self.patch_size,
        )
        return BackboneOutput(local_features, global_token).validate()


class MASt3REncoder(nn.Module):
    """The CroCo ViT encoder from a trained MASt3R checkpoint."""

    def __init__(
        self,
        repo_path: str | None = None,
        model_id: str = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
        checkpoint_path: str | None = None,
        num_unfrozen_blocks: int = 0,
    ) -> None:
        super().__init__()
        add_external_repo_to_path(repo_path, "MASt3R")
        try:
            from mast3r.model import AsymmetricMASt3R
        except ImportError as exc:
            raise ImportError(
                "MASt3R is not importable. Install it (including its dust3r "
                "submodule) or set backbone.params.repo_path to its source checkout."
            ) from exc

        source = checkpoint_path if checkpoint_path is not None else model_id
        model = AsymmetricMASt3R.from_pretrained(source)
        self.patch_embed = model.patch_embed
        self.enc_blocks = model.enc_blocks
        self.enc_norm = model.enc_norm
        self.patch_size = _module_patch_size(self.patch_embed, 16)
        self.out_channels = int(self.enc_norm.normalized_shape[-1])
        self.backbone_name = "mast3r_vit_encoder"
        self.num_unfrozen_blocks = num_unfrozen_blocks
        blocks = flatten_blocks(self.enc_blocks)
        self._frozen_blocks, self._trainable_blocks = configure_trainable_blocks(
            self,
            blocks,
            num_unfrozen_blocks,
            train_norm=self.enc_norm,
        )

    def train(self, mode: bool = True) -> "MASt3REncoder":
        super().train(mode)
        for block in self._frozen_blocks:
            block.eval()
        if self.num_unfrozen_blocks == 0:
            self.patch_embed.eval()
            self.enc_blocks.eval()
            self.enc_norm.eval()
        return self

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        # MASt3R's released preprocessing maps RGB [0, 1] to [-1, 1].
        mast3r_images = images.mul(2.0).sub(1.0)
        batch_size, _, height, width = mast3r_images.shape
        true_shape = torch.tensor(
            [height, width],
            device=mast3r_images.device,
            dtype=torch.long,
        ).repeat(batch_size, 1)
        tokens, positions = self.patch_embed(mast3r_images, true_shape=true_shape)
        for block in self.enc_blocks:
            tokens = block(tokens, positions)
        tokens = self.enc_norm(tokens)
        local_features = tokens_to_feature_map(
            tokens,
            images.shape[-2:],
            self.patch_size,
        )
        return BackboneOutput(local_features, tokens.mean(dim=1)).validate()
