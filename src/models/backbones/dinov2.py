from __future__ import annotations

import warnings
import torch

from .common import DinoLikeBackbone, load_module_checkpoint

class DinoV2(DinoLikeBackbone):
    AVAILABLE_MODELS = [
        "dinov2_vits14",
        "dinov2_vitb14",
        "dinov2_vitl14",
        "dinov2_vitg14",
        "dinov2_vits14_reg",
        "dinov2_vitb14_reg",
        "dinov2_vitl14_reg",
        "dinov2_vitg14_reg",
    ]

    def __init__(
        self,
        backbone_name: str = "dinov2_vitb14",
        num_unfrozen_blocks: int = 2,
        return_cls_token: bool = True,
        repository: str = "facebookresearch/dinov2",
        source: str = "github",
        pretrained: bool = True,
        weights_path: str | None = None,
        checkpoint_key: str | None = None,
        strict: bool = True,
    ) -> None:
        # return_cls_token is retained for backwards-compatible YAML configs.
        del return_cls_token
        if backbone_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Backbone {backbone_name} is not recognized. "
                f"Supported backbones: {self.AVAILABLE_MODELS}"
            )
            
        with warnings.catch_warnings():
        # deal with warnings
            warnings.filterwarnings(
                "ignore",
                message=r"xFormers is not available.*",
                category=UserWarning,
            )
            encoder = torch.hub.load(
                repository,
                backbone_name,
                source=source,
                pretrained=pretrained and weights_path is None,
            )
        # encoder = torch.hub.load(
        #     repository,
        #     backbone_name,
        #     source=source,
        #     pretrained=pretrained and weights_path is None,
        # )
        if weights_path is not None:
            load_module_checkpoint(
                encoder,
                weights_path,
                checkpoint_key=checkpoint_key,
                strict=strict,
            )
        super().__init__(
            encoder,
            backbone_name=backbone_name,
            patch_size=14,
            out_channels=encoder.embed_dim,
            num_unfrozen_blocks=num_unfrozen_blocks,
        )
