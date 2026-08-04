from __future__ import annotations

import torch
from torch import nn
import torchvision

from .common import BackboneOutput, ImageNetNormalizedBackbone


class ResNet(ImageNetNormalizedBackbone):
    AVAILABLE_MODELS = {
        "resnet18": torchvision.models.resnet18,
        "resnet34": torchvision.models.resnet34,
        "resnet50": torchvision.models.resnet50,
        "resnet101": torchvision.models.resnet101,
        "resnet152": torchvision.models.resnet152,
        "resnext50": torchvision.models.resnext50_32x4d,
    }

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        crop_last_block: bool = True,
        num_unfrozen_blocks: int = 1,
    ) -> None:
        super().__init__()
        if backbone_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Backbone {backbone_name} is not recognized. "
                f"Supported backbones: {list(self.AVAILABLE_MODELS)}"
            )

        self.backbone_name = backbone_name
        weights = "IMAGENET1K_V1" if pretrained else None
        resnet = self.AVAILABLE_MODELS[backbone_name](weights=weights)
        all_layers = [
            nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool),
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        ]
        if crop_last_block:
            all_layers.pop()
        if not 0 <= num_unfrozen_blocks <= len(all_layers):
            raise ValueError(
                f"num_unfrozen_blocks must be in [0, {len(all_layers)}], "
                f"got {num_unfrozen_blocks}"
            )

        split = len(all_layers) - num_unfrozen_blocks
        self.frozen_layers = nn.Sequential(*all_layers[:split])
        self.unfrozen_layers = nn.Sequential(*all_layers[split:])
        if pretrained:
            self.frozen_layers.requires_grad_(False)
        else:
            self.frozen_layers = nn.Identity()
            self.unfrozen_layers = nn.Sequential(*all_layers)

        final_block = all_layers[-1][-1]
        self.out_channels = (
            final_block.conv2.out_channels
            if backbone_name in {"resnet18", "resnet34"}
            else final_block.conv3.out_channels
        )

    def train(self, mode: bool = True) -> "ResNet":
        super().train(mode)
        self.frozen_layers.eval()
        return self

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        images = self.normalize(images)
        with torch.no_grad():
            features = self.frozen_layers(images)
        features = self.unfrozen_layers(features.detach())
        return BackboneOutput(features, features.flatten(2).mean(dim=-1)).validate()
