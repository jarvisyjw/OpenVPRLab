from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .common import (
    BackboneOutput,
    DinoLikeBackbone,
    DualPathEncoderOutput,
    ImageNetNormalizedBackbone,
    LoRALinear,
    PostEncoderLowRankAdapter,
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
        feature_mode: str = "norm_both",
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
        self.base_dim = _module_dim(self.encoder)
        # With cat_token=True (DA3 any-view models) the encoder returns
        # [local_x, x]: the first half is the residual stream of the last local
        # block WITHOUT the final LayerNorm (channel RMS up to ~400), the second
        # half is the LayerNorm-ed final-block output. Feature modes:
        #   norm_both  - apply the final LayerNorm to the local half too (2048-d)
        #   concat     - DA3's raw output, as its own heads consume it (2048-d)
        #   final_only - only the normalized final-block half (1024-d)
        #   last_local - only the last local (single-view) block, normalized (1024-d)
        modes = ("norm_both", "concat", "final_only", "last_local")
        if feature_mode not in modes:
            raise ValueError(f"feature_mode must be one of {modes}, got {feature_mode!r}")
        if not getattr(self.encoder, "cat_token", False):
            feature_mode = "final_only"
        self.feature_mode = feature_mode
        self.out_channels = self.base_dim * (1 if feature_mode in ("final_only", "last_local") else 2)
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
        if patch_tokens.shape[-1] == 2 * self.base_dim:
            if self.feature_mode == "final_only":
                patch_tokens = patch_tokens[..., self.base_dim :]
            elif self.feature_mode == "last_local":
                patch_tokens = self.encoder.norm(patch_tokens[..., : self.base_dim])
            elif self.feature_mode == "norm_both":
                patch_tokens = torch.cat(
                    [
                        self.encoder.norm(patch_tokens[..., : self.base_dim]),
                        patch_tokens[..., self.base_dim :],
                    ],
                    dim=-1,
                )
        global_token = patch_tokens.mean(dim=1)
        local_features = tokens_to_feature_map(
            patch_tokens,
            images.shape[-2:],
            self.patch_size,
        )
        return BackboneOutput(local_features, global_token).validate()


class MASt3REncoder(nn.Module):
    """MASt3R CroCo encoder with optional retrieval-only low-rank adaptation."""

    def __init__(
        self,
        repo_path: str | None = None,
        model_id: str = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
        checkpoint_path: str | None = None,
        num_unfrozen_blocks: int = 0,
        adapter_rank: int | None = None,
        adapter_dropout: float = 0.05,
        adapter_learnable_scale: bool = True,
        detach_adapter_input: bool = True,
    ) -> None:
        super().__init__()
        if adapter_rank is not None and num_unfrozen_blocks != 0:
            raise ValueError(
                "Choose either post-encoder adaptation (adapter_rank) or final-block "
                "fine-tuning (num_unfrozen_blocks), not both"
            )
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
        self.backbone_name = (
            f"mast3r_vit_encoder_adapter_r{adapter_rank}"
            if adapter_rank is not None
            else "mast3r_vit_encoder"
        )
        self.num_unfrozen_blocks = num_unfrozen_blocks
        self.detach_adapter_input = bool(detach_adapter_input)
        blocks = flatten_blocks(self.enc_blocks)
        self._frozen_blocks, self._trainable_blocks = configure_trainable_blocks(
            self,
            blocks,
            num_unfrozen_blocks,
            train_norm=self.enc_norm,
        )
        # Keeping this as a named child module places its state under the
        # distinct `backbone.retrieval_adapter.*` Lightning checkpoint namespace.
        self.retrieval_adapter = (
            PostEncoderLowRankAdapter(
                self.out_channels,
                adapter_rank,
                dropout=adapter_dropout,
                learnable_scale=adapter_learnable_scale,
            )
            if adapter_rank is not None
            else None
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

    def _encode_tokens(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return tokens, positions

    def encode_token_branches(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode once and return geometry tokens, retrieval tokens, and positions.

        The first tensor is never modified by the retrieval adapter and remains
        suitable for MASt3R's original decoder. The VPR forward path consumes
        only the second tensor.
        """
        encoder_gradients = self.retrieval_adapter is None or not self.detach_adapter_input
        with torch.set_grad_enabled(torch.is_grad_enabled() and encoder_gradients):
            geometry_tokens, positions = self._encode_tokens(images)

        if self.retrieval_adapter is None:
            retrieval_tokens = geometry_tokens
        else:
            adapter_input = (
                geometry_tokens.detach()
                if self.detach_adapter_input
                else geometry_tokens
            )
            retrieval_tokens = self.retrieval_adapter(adapter_input)
        return geometry_tokens, retrieval_tokens, positions

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        _geometry_tokens, retrieval_tokens, _positions = self.encode_token_branches(images)
        local_features = tokens_to_feature_map(
            retrieval_tokens,
            images.shape[-2:],
            self.patch_size,
        )
        return BackboneOutput(
            local_features,
            retrieval_tokens.mean(dim=1),
        ).validate()


class DualPathLoRAMASt3REncoder(MASt3REncoder):
    """MASt3R encoder with shared stem and explicit geometry/retrieval tails."""

    SUPPORTED_RANKS = (4, 8, 16)
    supports_dual_path = True

    def __init__(
        self,
        repo_path: str | None = None,
        model_id: str = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
        checkpoint_path: str | None = None,
        num_unfrozen_blocks: int = 0,
        lora_rank: int = 8,
        lora_alpha: float | None = None,
        lora_dropout: float = 0.05,
        lora_tail_blocks: int = 4,
    ) -> None:
        if num_unfrozen_blocks != 0:
            raise ValueError(
                "Dual-path LoRA requires a frozen base encoder; "
                "num_unfrozen_blocks must be 0"
            )
        if lora_rank not in self.SUPPORTED_RANKS:
            raise ValueError(
                f"LoRA rank must be one of {self.SUPPORTED_RANKS}, got {lora_rank}"
            )
        super().__init__(
            repo_path=repo_path,
            model_id=model_id,
            checkpoint_path=checkpoint_path,
            num_unfrozen_blocks=0,
        )
        blocks = flatten_blocks(self.enc_blocks)
        if not 1 <= lora_tail_blocks <= len(blocks):
            raise ValueError(
                f"lora_tail_blocks must be in [1, {len(blocks)}], "
                f"got {lora_tail_blocks}"
            )

        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(2 * lora_rank if lora_alpha is None else lora_alpha)
        self.lora_tail_blocks = int(lora_tail_blocks)
        self.tail_start = len(blocks) - self.lora_tail_blocks
        self.backbone_name = f"mast3r_dual_lora_r{self.lora_rank}"
        self._encoder_blocks = blocks
        self._lora_modules = self._install_attention_lora(
            blocks[self.tail_start :],
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            dropout=lora_dropout,
        )

    @staticmethod
    def _install_attention_lora(
        blocks: list[nn.Module],
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> tuple[LoRALinear, ...]:
        installed: list[LoRALinear] = []
        for block_index, block in enumerate(blocks):
            attention = getattr(block, "attn", None)
            if attention is None:
                raise AttributeError(
                    f"LoRA tail block {block_index} does not expose an 'attn' module"
                )
            for projection_name in ("qkv", "proj"):
                projection = getattr(attention, projection_name, None)
                if not isinstance(projection, nn.Linear):
                    raise TypeError(
                        f"Expected attention.{projection_name} to be nn.Linear, "
                        f"got {type(projection).__name__}"
                    )
                wrapped = LoRALinear(projection, rank, alpha, dropout)
                setattr(attention, projection_name, wrapped)
                installed.append(wrapped)
        return tuple(installed)

    @contextmanager
    def lora_routing(self, enabled: bool) -> Iterator[None]:
        """Temporarily route all installed projections through one LoRA state."""
        previous = [module.enabled for module in self._lora_modules]
        try:
            for module in self._lora_modules:
                module.enabled = enabled
            yield
        finally:
            for module, was_enabled in zip(self._lora_modules, previous):
                module.enabled = was_enabled

    def train(self, mode: bool = True) -> "DualPathLoRAMASt3REncoder":
        super().train(mode)
        # The frozen blocks stay in evaluation mode, but LoRA dropout follows
        # the wrapper's train/eval state.
        for module in self._lora_modules:
            module.train(mode)
        return self

    def _shared_stem(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mast3r_images = images.mul(2.0).sub(1.0)
        batch_size, _, height, width = mast3r_images.shape
        true_shape = torch.tensor(
            [height, width],
            device=mast3r_images.device,
            dtype=torch.long,
        ).repeat(batch_size, 1)
        with torch.no_grad():
            tokens, positions = self.patch_embed(
                mast3r_images,
                true_shape=true_shape,
            )
            for block in self._encoder_blocks[: self.tail_start]:
                tokens = block(tokens, positions)
        return tokens.detach(), positions

    def _tail(
        self,
        stem_tokens: torch.Tensor,
        positions: torch.Tensor,
        *,
        lora_enabled: bool,
        gradients: bool,
    ) -> torch.Tensor:
        with self.lora_routing(lora_enabled):
            with torch.set_grad_enabled(torch.is_grad_enabled() and gradients):
                tokens = stem_tokens
                for block in self._encoder_blocks[self.tail_start :]:
                    tokens = block(tokens, positions)
                return self.enc_norm(tokens)

    def forward(
        self,
        images: torch.Tensor,
        *,
        need_geometry: bool = True,
        need_retrieval: bool = True,
    ) -> DualPathEncoderOutput:
        if not need_geometry and not need_retrieval:
            raise ValueError("At least one of need_geometry or need_retrieval must be true")
        stem_tokens, positions = self._shared_stem(images)

        geometry_tokens = None
        if need_geometry:
            geometry_tokens = self._tail(
                stem_tokens,
                positions,
                lora_enabled=False,
                gradients=False,
            )

        retrieval = None
        if need_retrieval:
            retrieval_tokens = self._tail(
                stem_tokens,
                positions,
                lora_enabled=True,
                gradients=True,
            )
            retrieval = BackboneOutput(
                tokens_to_feature_map(
                    retrieval_tokens,
                    images.shape[-2:],
                    self.patch_size,
                ),
                retrieval_tokens.mean(dim=1),
            ).validate()
        return DualPathEncoderOutput(
            geometry_tokens=geometry_tokens,
            retrieval=retrieval,
            positions=positions,
        ).validate()

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only clearly namespaced LoRA parameters for adapter export."""
        return {
            name: parameter.detach().clone()
            for name, parameter in self.named_parameters()
            if ".lora_down." in name or ".lora_up." in name
        }
