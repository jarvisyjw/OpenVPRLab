from __future__ import annotations

import torch

from .common import DinoLikeBackbone, load_module_checkpoint


class DinoV3(DinoLikeBackbone):
    AVAILABLE_MODELS = [
        "dinov3_vits16",
        "dinov3_vits16plus",
        "dinov3_vitb16",
        "dinov3_vitl16",
        "dinov3_vitl16plus",
        "dinov3_vith16plus",
        "dinov3_vit7b16",
    ]

    def __init__(
        self,
        backbone_name: str = "dinov3_vitb16",
        num_unfrozen_blocks: int = 0,
        repository: str = "facebookresearch/dinov3",
        source: str = "github",
        pretrained: bool = True,
        weights_path: str | None = None,
        checkpoint_key: str | None = None,
        strict: bool = True,
    ) -> None:
        if backbone_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Backbone {backbone_name} is not recognized. "
                f"Supported backbones: {self.AVAILABLE_MODELS}"
            )
        encoder = torch.hub.load(
            repository,
            backbone_name,
            source=source,
            pretrained=pretrained and weights_path is None,
        )
        if weights_path is not None:
            load_module_checkpoint(
                encoder,
                weights_path,
                checkpoint_key=checkpoint_key,
                strict=strict,
            )
        patch_size = getattr(encoder, "patch_size", 16)
        out_channels = getattr(encoder, "embed_dim", None)
        if out_channels is None:
            out_channels = getattr(encoder, "num_features")
        super().__init__(
            encoder,
            backbone_name=backbone_name,
            patch_size=patch_size,
            out_channels=out_channels,
            num_unfrozen_blocks=num_unfrozen_blocks,
        )
