from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import torch
from torch import nn


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class BackboneOutput:
    """Normalized interface shared by every benchmark backbone."""

    local_features: torch.Tensor
    global_token: Optional[torch.Tensor] = None

    def validate(self) -> "BackboneOutput":
        if self.local_features.ndim != 4:
            raise ValueError(
                "local_features must have shape [B, C, H, W], "
                f"got {tuple(self.local_features.shape)}"
            )
        if self.global_token is not None:
            if self.global_token.ndim != 2:
                raise ValueError(
                    "global_token must have shape [B, C], "
                    f"got {tuple(self.global_token.shape)}"
                )
            if self.global_token.shape[0] != self.local_features.shape[0]:
                raise ValueError("local_features and global_token batch sizes differ")
        return self


def add_external_repo_to_path(repo_path: str | Path | None, package_name: str) -> None:
    """Make an optional source checkout importable with an actionable error."""
    if repo_path is None:
        return
    path = Path(repo_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{package_name} repository not found: {path}")
    candidates = [path]
    if (path / "src").is_dir():
        candidates.insert(0, path / "src")
    for candidate in reversed(candidates):
        path_str = str(candidate)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


def unwrap_state_dict(payload: Any, checkpoint_key: str | None = None) -> dict[str, torch.Tensor]:
    """Extract a state dict from common Lightning and research-checkpoint layouts."""
    if checkpoint_key is not None:
        for key in checkpoint_key.split("."):
            payload = payload[key]
    elif isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            value = payload.get(key)
            if isinstance(value, dict):
                payload = value
                break
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint does not contain a state dictionary")
    return payload


def load_module_checkpoint(
    module: nn.Module,
    checkpoint_path: str | Path,
    *,
    checkpoint_key: str | None = None,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    path = Path(checkpoint_path).expanduser()
    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "Loading a .safetensors checkpoint requires the safetensors package"
            ) from exc
        payload = load_file(path, device="cpu")
    else:
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    state_dict = unwrap_state_dict(payload, checkpoint_key)
    incompatible = module.load_state_dict(state_dict, strict=strict)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def flatten_blocks(blocks: Any) -> list[nn.Module]:
    """Flatten regular or chunked transformer block containers."""
    if blocks is None:
        return []
    flattened: list[nn.Module] = []
    for block in blocks:
        if isinstance(block, (nn.ModuleList, nn.Sequential)):
            flattened.extend(flatten_blocks(block))
        elif isinstance(block, nn.Identity):
            continue
        else:
            flattened.append(block)
    return flattened


def configure_trainable_blocks(
    module: nn.Module,
    blocks: Iterable[nn.Module],
    num_unfrozen_blocks: int,
    *,
    train_norm: nn.Module | None = None,
) -> tuple[list[nn.Module], list[nn.Module]]:
    """Freeze a backbone and enable only its last N transformer blocks."""
    blocks = list(blocks)
    if not 0 <= num_unfrozen_blocks <= len(blocks):
        raise ValueError(
            f"num_unfrozen_blocks must be in [0, {len(blocks)}], "
            f"got {num_unfrozen_blocks}"
        )
    module.requires_grad_(False)
    trainable = blocks[len(blocks) - num_unfrozen_blocks :] if num_unfrozen_blocks else []
    for block in trainable:
        block.requires_grad_(True)
    if train_norm is not None and num_unfrozen_blocks:
        train_norm.requires_grad_(True)
    frozen = blocks[: len(blocks) - num_unfrozen_blocks]
    return frozen, trainable


def tokens_to_feature_map(
    patch_tokens: torch.Tensor,
    image_hw: tuple[int, int],
    patch_size: int | tuple[int, int],
) -> torch.Tensor:
    if patch_tokens.ndim != 3:
        raise ValueError(
            f"Patch tokens must have shape [B, N, C], got {tuple(patch_tokens.shape)}"
        )
    if isinstance(patch_size, int):
        patch_h = patch_w = patch_size
    else:
        patch_h, patch_w = patch_size
    height, width = image_hw
    grid_h, grid_w = height // patch_h, width // patch_w
    expected_tokens = grid_h * grid_w
    if patch_tokens.shape[1] != expected_tokens:
        raise ValueError(
            f"Expected {expected_tokens} patch tokens for image {image_hw} and "
            f"patch size {(patch_h, patch_w)}, got {patch_tokens.shape[1]}"
        )
    return (
        patch_tokens.reshape(patch_tokens.shape[0], grid_h, grid_w, patch_tokens.shape[-1])
        .permute(0, 3, 1, 2)
        .contiguous()
    )


def parse_dino_output(output: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Parse DINOv2/DINOv3-compatible feature outputs."""
    if isinstance(output, dict):
        patch_tokens = output.get("x_norm_patchtokens")
        global_token = output.get("x_norm_clstoken")
        if patch_tokens is None:
            raise KeyError("DINO output is missing x_norm_patchtokens")
        return patch_tokens, global_token
    if isinstance(output, (tuple, list)) and output:
        last = output[-1]
        if isinstance(last, dict):
            return parse_dino_output(last)
        if isinstance(last, (tuple, list)) and len(last) >= 2:
            return last[0], last[1]
        if torch.is_tensor(last):
            return last, None
    if torch.is_tensor(output):
        return output, None
    raise TypeError(f"Unsupported encoder output type: {type(output)!r}")


class ImageNetNormalizedBackbone(nn.Module):
    """Base class for adapters receiving raw RGB tensors in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "_input_mean",
            torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_input_std",
            torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False,
        )

    def normalize(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self._input_mean) / self._input_std


class DinoLikeBackbone(ImageNetNormalizedBackbone):
    """Adapter for encoders exposing DINO-style normalized token dictionaries."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        backbone_name: str,
        patch_size: int | tuple[int, int],
        out_channels: int,
        num_unfrozen_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.backbone_name = backbone_name
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.num_unfrozen_blocks = num_unfrozen_blocks

        blocks = flatten_blocks(getattr(self.encoder, "blocks", None))
        norm = getattr(self.encoder, "norm", None)
        self._frozen_blocks, self._trainable_blocks = configure_trainable_blocks(
            self.encoder,
            blocks,
            num_unfrozen_blocks,
            train_norm=norm,
        )

    def train(self, mode: bool = True) -> "DinoLikeBackbone":
        super().train(mode)
        for block in self._frozen_blocks:
            block.eval()
        if self.num_unfrozen_blocks == 0:
            self.encoder.eval()
        return self

    def _forward_encoder(self, images: torch.Tensor) -> Any:
        if hasattr(self.encoder, "forward_features"):
            return self.encoder.forward_features(images)
        try:
            return self.encoder(images, is_training=True)
        except TypeError:
            return self.encoder(images)

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        normalized = self.normalize(images)
        output = self._forward_encoder(normalized)
        patch_tokens, global_token = parse_dino_output(output)
        if global_token is None:
            global_token = patch_tokens.mean(dim=1)
        local_features = tokens_to_feature_map(
            patch_tokens,
            images.shape[-2:],
            self.patch_size,
        )
        return BackboneOutput(local_features, global_token).validate()
