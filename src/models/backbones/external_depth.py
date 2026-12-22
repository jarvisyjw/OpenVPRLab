"""Encoder-only adapters for monocular geometry-pretrained ViT-B/14 models.

Both adapters receive benchmark RGB tensors in ``[0, 1]`` and apply ImageNet
normalization exactly once.  They retain only the checkpoint-trained ViT and
return normalized tokens from its final transformer block; depth, point-map,
normal, DPT, neck, and other decoder modules are deliberately discarded.
"""

from __future__ import annotations

import importlib.util
import sys
import types

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .common import (
    BackboneOutput,
    ImageNetNormalizedBackbone,
    add_external_repo_to_path,
    configure_trainable_blocks,
    flatten_blocks,
    parse_dino_output,
    tokens_to_feature_map,
    unwrap_state_dict,
)


FINAL_FEATURE_LAYER = "final encoder block"
INPUT_NORMALIZATION = "RGB [0,1] -> ImageNet mean/std (once, in backbone)"


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_file(path: str | Path, *, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"{label} checkpoint was not found: {resolved}. "
            "Set the corresponding backbone checkpoint/model path to an official file."
        )
    return resolved


def _module_dim(module: nn.Module) -> int:
    for attribute in ("embed_dim", "num_features"):
        value = getattr(module, attribute, None)
        if value is not None:
            return int(value)
    norm = getattr(module, "norm", None)
    shape = getattr(norm, "normalized_shape", None)
    if shape:
        return int(shape[-1])
    raise AttributeError(
        f"Cannot infer the output dimension of encoder {type(module).__name__}"
    )


def _module_patch_size(module: nn.Module) -> int | tuple[int, int]:
    value = getattr(module, "patch_size", None)
    if value is None:
        value = getattr(getattr(module, "patch_embed", None), "patch_size", None)
    if value is None:
        raise AttributeError(
            f"Cannot infer the patch size of encoder {type(module).__name__}"
        )
    if isinstance(value, (tuple, list)):
        return tuple(int(item) for item in value)
    return int(value)


def _parameter_count(module: nn.Module, *, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def benchmark_parameter_counts(
    backbone: nn.Module, aggregator: nn.Module | None = None
) -> dict[str, int]:
    """Return encoder/probe counts without conflating discarded decoder weights."""
    encoder = getattr(backbone, "encoder", backbone)
    encoder_parameters = _parameter_count(encoder)
    trainable_encoder_parameters = _parameter_count(encoder, trainable_only=True)
    aggregator_parameters = _parameter_count(aggregator) if aggregator is not None else 0
    return {
        "encoder_parameters": encoder_parameters,
        "trainable_encoder_parameters": trainable_encoder_parameters,
        "aggregator_parameters": aggregator_parameters,
        "total_benchmark_parameters": encoder_parameters + aggregator_parameters,
        "total_trainable_parameters": trainable_encoder_parameters
        + (
            _parameter_count(aggregator, trainable_only=True)
            if aggregator is not None
            else 0
        ),
    }


def compare_final_block_weights(
    geometry_encoder: nn.Module, vanilla_encoder: nn.Module
) -> dict[str, Any]:
    """Compare matching final-block tensors to detect vanilla-weight fallback.

    The caller supplies a separately loaded vanilla DINOv2-B encoder.  No
    network access or fallback model loading happens inside this diagnostic.
    """
    geometry_blocks = flatten_blocks(getattr(geometry_encoder, "blocks", None))
    vanilla_blocks = flatten_blocks(getattr(vanilla_encoder, "blocks", None))
    if not geometry_blocks or not vanilla_blocks:
        raise ValueError("Both encoders must expose non-empty transformer blocks")
    geometry_state = geometry_blocks[-1].state_dict()
    vanilla_state = vanilla_blocks[-1].state_dict()
    compared: list[torch.Tensor] = []
    for name, geometry_weight in geometry_state.items():
        vanilla_weight = vanilla_state.get(name)
        if vanilla_weight is not None and vanilla_weight.shape == geometry_weight.shape:
            compared.append(
                (
                    geometry_weight.detach().cpu()
                    - vanilla_weight.detach().cpu()
                ).float()
            )
    if not compared:
        raise ValueError("The final encoder blocks have no matching tensors to compare")
    squared_sum = sum(tensor.square().sum().item() for tensor in compared)
    element_count = sum(tensor.numel() for tensor in compared)
    return {
        "compared_tensors": len(compared),
        "compared_elements": element_count,
        "rms_difference": (squared_sum / element_count) ** 0.5,
        "max_abs_difference": max(tensor.abs().max().item() for tensor in compared),
        "exactly_equal": all(torch.count_nonzero(tensor).item() == 0 for tensor in compared),
    }


class _FinalBlockViTBackbone(ImageNetNormalizedBackbone):
    """Common final-block-only feature extraction for DINOv2-shaped ViTs."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        backbone_name: str,
        num_unfrozen_blocks: int,
        return_cls_token: bool,
        audit: dict[str, Any],
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.backbone_name = backbone_name
        self.num_unfrozen_blocks = int(num_unfrozen_blocks)
        self.return_cls_token = bool(return_cls_token)
        self.patch_size = _module_patch_size(encoder)
        self.out_channels = _module_dim(encoder)

        blocks = flatten_blocks(getattr(encoder, "blocks", None))
        if not blocks:
            raise AttributeError(
                f"Unsupported {type(encoder).__name__}: no transformer blocks found"
            )
        self._frozen_blocks, self._trainable_blocks = configure_trainable_blocks(
            encoder,
            blocks,
            self.num_unfrozen_blocks,
            train_norm=getattr(encoder, "norm", None),
        )
        self._audit = {
            **audit,
            "backbone_class": type(self).__name__,
            "encoder_class": f"{type(encoder).__module__}.{type(encoder).__qualname__}",
            "encoder_parameter_count": _parameter_count(encoder),
            "trainable_encoder_parameter_count": _parameter_count(
                encoder, trainable_only=True
            ),
            "patch_size": self.patch_size,
            "output_channels": self.out_channels,
            "selected_feature_layer": FINAL_FEATURE_LAYER,
            "input_normalization": INPUT_NORMALIZATION,
            "final_patch_token_shape": None,
            "cls_token_shape": None,
        }

    def train(self, mode: bool = True) -> "_FinalBlockViTBackbone":
        super().train(mode)
        for block in self._frozen_blocks:
            block.eval()
        if self.num_unfrozen_blocks == 0:
            self.encoder.eval()
        return self

    def checkpoint_audit(self) -> dict[str, Any]:
        """Return a copy of the reproducibility/load audit for serialization."""
        return deepcopy(self._audit)

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"Expected RGB images with shape [B,3,H,W], got {tuple(images.shape)}"
            )
        # forward_features runs every block and applies the encoder's final norm.
        # Its patch-token field excludes CLS and register tokens by definition.
        output = self.encoder.forward_features(self.normalize(images))
        patch_tokens, cls_token = parse_dino_output(output)
        if patch_tokens.shape[-1] != self.out_channels:
            raise RuntimeError(
                f"Encoder reported {self.out_channels} channels but returned "
                f"{patch_tokens.shape[-1]}"
            )
        local_features = tokens_to_feature_map(
            patch_tokens, images.shape[-2:], self.patch_size
        )
        if not self.return_cls_token:
            cls_token = None
        self._audit["final_patch_token_shape"] = tuple(patch_tokens.shape)
        self._audit["cls_token_shape"] = (
            tuple(cls_token.shape) if cls_token is not None else None
        )
        return BackboneOutput(local_features, cls_token).validate()


class DepthAnythingV2Backbone(_FinalBlockViTBackbone):
    """Official relative-depth Depth Anything V2 checkpoint's ViT-B/14 or ViT-L/14."""

    MODEL_CONFIGS = {
        "vitb": {
            "encoder": "vitb",
            "features": 128,
            "out_channels": [96, 192, 384, 768],
        },
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }
    MODEL_CONFIG = MODEL_CONFIGS["vitb"]

    def __init__(
        self,
        checkpoint_path: str,
        repo_path: str | None = None,
        num_unfrozen_blocks: int = 0,
        return_cls_token: bool = True,
        strict: bool = True,
        encoder_size: str = "vitb",
    ) -> None:
        if encoder_size not in self.MODEL_CONFIGS:
            raise ValueError(
                f"encoder_size must be one of {tuple(self.MODEL_CONFIGS)}, got {encoder_size!r}"
            )
        path = _checkpoint_file(checkpoint_path, label=f"Depth Anything V2 {encoder_size}")
        lowered_name = path.name.lower()
        if any(
            marker in lowered_name
            for marker in ("metric", "nyu", "kitti", "vkitti", "hypersim")
        ):
            raise ValueError(
                "DepthAnythingV2Backbone requires the general relative-depth "
                f"depth_anything_v2_{encoder_size}.pth checkpoint, not a metric-depth checkpoint"
            )
        add_external_repo_to_path(repo_path, "Depth Anything V2")
        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except ImportError as exc:
            missing = getattr(exc, "name", None) or "an upstream dependency"
            raise ImportError(
                f"Depth Anything V2 is not importable (missing {missing!r}). Clone "
                "https://github.com/DepthAnything/Depth-Anything-V2 to "
                "external/Depth-Anything-V2 (or set repo_path to its checkout)."
            ) from exc

        full_model = DepthAnythingV2(**self.MODEL_CONFIGS[encoder_size])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = unwrap_state_dict(payload)
        encoder_keys = [key for key in state_dict if key.startswith("pretrained.")]
        if not encoder_keys:
            raise RuntimeError(
                f"Checkpoint {path} contains no 'pretrained.*' encoder weights; "
                "refusing to use an uninitialized or vanilla encoder"
            )
        incompatible = full_model.load_state_dict(state_dict, strict=strict)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        missing_encoder = [key for key in missing if key.startswith("pretrained.")]
        if missing_encoder:
            raise RuntimeError(
                "Depth Anything V2 checkpoint is missing encoder weights: "
                f"{missing_encoder[:8]}"
            )
        encoder = full_model.pretrained
        del full_model

        super().__init__(
            encoder,
            backbone_name=f"depth_anything_v2_{encoder_size}14",
            num_unfrozen_blocks=num_unfrozen_blocks,
            return_cls_token=return_cls_token,
            audit={
                "official_identifier": f"depth_anything_v2_{encoder_size}.pth",
                "local_checkpoint_path": str(path),
                "checkpoint_sha256": _file_sha256(path),
                "missing_checkpoint_keys": missing,
                "unexpected_checkpoint_keys": unexpected,
            },
        )


def _resolve_moge_checkpoint(
    identifier: str, *, local_files_only: bool
) -> tuple[Path, str | None]:
    candidate = Path(identifier).expanduser()
    if candidate.is_dir():
        candidate = candidate / "model.pt"
    if candidate.is_file():
        resolved = candidate.resolve()
        return resolved, _file_sha256(resolved)
    if candidate.is_absolute() or candidate.suffix in {".pt", ".pth", ".ckpt"}:
        raise FileNotFoundError(
            f"MoGe-2 model checkpoint was not found: {candidate}. Supply an official "
            "model.pt file, a directory containing it, or a Hugging Face model ID."
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Loading MoGe-2 by Hugging Face ID requires the huggingface_hub package. "
            "Alternatively set pretrained_model_name_or_path to a local model.pt."
        ) from exc
    try:
        downloaded = hf_hub_download(
            repo_id=identifier,
            repo_type="model",
            filename="model.pt",
            local_files_only=local_files_only,
        )
    except Exception as exc:
        offline_hint = " in the local Hugging Face cache" if local_files_only else ""
        raise RuntimeError(
            f"Could not resolve MoGe-2 checkpoint {identifier!r}{offline_hint}. "
            "Set pretrained_model_name_or_path to microsoft/moge-2-vitb-normal, "
            "a local model.pt, or a directory containing model.pt."
        ) from exc
    # Cached HF files are local files too, but record the public identifier rather
    # than hashing a potentially implementation-specific cache link.
    return Path(downloaded).resolve(), None


def _allow_missing_utils3d() -> None:
    """Let MoGe import without utils3d, which only its geometry outputs use.

    The encoder features never touch utils3d. Any attempt to use the placeholder
    raises, so a point-map or intrinsics call cannot silently misbehave.
    """
    if "utils3d" in sys.modules or importlib.util.find_spec("utils3d") is not None:
        return
    placeholder = types.ModuleType("utils3d")

    def _missing(name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        raise ImportError(
            f"utils3d.{name} was requested, but utils3d is not installed. "
            "Only MoGe encoder features are available without it."
        )

    placeholder.__getattr__ = _missing
    sys.modules["utils3d"] = placeholder


class MoGe2Backbone(_FinalBlockViTBackbone):
    """Official MoGe-2 model's final ViT/14 encoder features (size from checkpoint)."""

    def __init__(
        self,
        pretrained_model_name_or_path: str = "microsoft/moge-2-vitb-normal",
        repo_path: str | None = None,
        local_files_only: bool = False,
        num_unfrozen_blocks: int = 0,
        return_cls_token: bool = True,
        model_kwargs: dict[str, Any] | None = None,
        backbone_name: str = "moge2_vitb14_normal",
        official_identifier: str = "microsoft/moge-2-vitb-normal",
    ) -> None:
        add_external_repo_to_path(repo_path, "MoGe")
        _allow_missing_utils3d()
        try:
            from moge.model.v2 import MoGeModel
        except ImportError as exc:
            missing = getattr(exc, "name", None) or "an upstream dependency"
            raise ImportError(
                f"MoGe-2 is not importable (missing {missing!r}). Clone "
                "https://github.com/microsoft/MoGe "
                "to external/MoGe (or set repo_path to its checkout) and install "
                "only its genuinely missing lightweight dependencies."
            ) from exc

        checkpoint_path, local_sha = _resolve_moge_checkpoint(
            pretrained_model_name_or_path,
            local_files_only=local_files_only,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(
            checkpoint.get("model"), dict
        ):
            raise RuntimeError(
                f"MoGe-2 checkpoint {checkpoint_path} lacks the official 'model' state dict"
            )
        state_dict = checkpoint["model"]
        encoder_keys = [key for key in state_dict if key.startswith("encoder.backbone.")]
        if not encoder_keys:
            raise RuntimeError(
                f"MoGe-2 checkpoint {checkpoint_path} contains no "
                "'encoder.backbone.*' weights; refusing vanilla/random fallback"
            )
        model_config = dict(checkpoint.get("model_config") or {})
        model_config.update(model_kwargs or {})
        full_model = MoGeModel(**model_config)
        incompatible = full_model.load_state_dict(state_dict, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        missing_encoder = [key for key in missing if key.startswith("encoder.backbone.")]
        if missing_encoder:
            raise RuntimeError(
                "MoGe-2 checkpoint is missing encoder weights: "
                f"{missing_encoder[:8]}"
            )

        official_encoder = getattr(full_model, "encoder", None)
        encoder = getattr(official_encoder, "backbone", None)
        if not isinstance(encoder, nn.Module):
            raise RuntimeError(
                "Unsupported MoGe-2 version: expected model.encoder.backbone to be "
                "the checkpoint-trained DINOv2 ViT. Inspect the official model layout "
                "or use a compatible microsoft/MoGe checkout."
            )
        del full_model

        super().__init__(
            encoder,
            backbone_name=backbone_name,
            num_unfrozen_blocks=num_unfrozen_blocks,
            return_cls_token=return_cls_token,
            audit={
                "official_identifier": official_identifier,
                "requested_model_source": pretrained_model_name_or_path,
                "local_checkpoint_path": (
                    str(checkpoint_path)
                    if Path(pretrained_model_name_or_path).expanduser().exists()
                    else None
                ),
                "checkpoint_sha256": local_sha,
                "missing_checkpoint_keys": missing,
                "unexpected_checkpoint_keys": unexpected,
            },
        )
