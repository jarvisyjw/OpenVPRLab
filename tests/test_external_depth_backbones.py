from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from src.models.aggregators import BoQ, GeMPool, SALAD
from src.models.backbones.external_depth import (
    DepthAnythingV2Backbone,
    MoGe2Backbone,
    benchmark_parameter_counts,
)
from src.core.vpr_framework import VPRFramework


class TinyViT(nn.Module):
    def __init__(self, dim: int = 32, depth: int = 6, patch_size: int = 14):
        super().__init__()
        self.embed_dim = dim
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([nn.Linear(dim, dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward_features(self, images):
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1)
        for block in self.blocks:
            tokens = tokens + block(tokens)
        tokens = self.norm(tokens)
        return {
            "x_norm_clstoken": tokens[:, 0],
            "x_norm_regtokens": tokens[:, 1:1],
            "x_norm_patchtokens": tokens[:, 1:],
        }


class TinyDepthAnythingV2(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.constructor_kwargs = kwargs
        self.pretrained = TinyViT()
        self.depth_head = nn.Conv2d(32, 1, 1)


class TinyMoGeModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.constructor_kwargs = kwargs
        self.encoder = nn.Module()
        self.encoder.backbone = TinyViT()
        self.encoder.output_projections = nn.ModuleList([nn.Conv2d(32, 8, 1)])
        self.neck = nn.Conv2d(8, 8, 1)
        self.normal_head = nn.Conv2d(8, 3, 1)


@pytest.fixture
def fake_official_modules(monkeypatch):
    depth_package = ModuleType("depth_anything_v2")
    depth_module = ModuleType("depth_anything_v2.dpt")
    depth_module.DepthAnythingV2 = TinyDepthAnythingV2
    monkeypatch.setitem(sys.modules, "depth_anything_v2", depth_package)
    monkeypatch.setitem(sys.modules, "depth_anything_v2.dpt", depth_module)

    moge_package = ModuleType("moge")
    moge_model_package = ModuleType("moge.model")
    moge_module = ModuleType("moge.model.v2")
    moge_module.MoGeModel = TinyMoGeModel
    monkeypatch.setitem(sys.modules, "moge", moge_package)
    monkeypatch.setitem(sys.modules, "moge.model", moge_model_package)
    monkeypatch.setitem(sys.modules, "moge.model.v2", moge_module)


@pytest.fixture
def fake_checkpoints(tmp_path: Path, fake_official_modules):
    depth_path = tmp_path / "depth_anything_v2_vitb.pth"
    torch.save(TinyDepthAnythingV2().state_dict(), depth_path)
    moge_path = tmp_path / "moge-model" / "model.pt"
    moge_path.parent.mkdir()
    torch.save(
        {
            "model_config": {"variant": "vitb-normal"},
            "model": TinyMoGeModel().state_dict(),
        },
        moge_path,
    )
    return depth_path, moge_path.parent


def build_backbone(kind: str, checkpoint, *, num_unfrozen_blocks=0):
    if kind == "depth":
        return DepthAnythingV2Backbone(
            checkpoint_path=str(checkpoint),
            num_unfrozen_blocks=num_unfrozen_blocks,
        )
    return MoGe2Backbone(
        pretrained_model_name_or_path=str(checkpoint),
        local_files_only=True,
        num_unfrozen_blocks=num_unfrozen_blocks,
    )


@pytest.mark.parametrize("kind,index", [("depth", 0), ("moge", 1)])
def test_official_load_final_grid_and_rectangular_forward(
    fake_checkpoints, kind, index
):
    backbone = build_backbone(kind, fake_checkpoints[index])
    assert not hasattr(backbone, "depth_head")
    assert not hasattr(backbone, "neck")
    assert backbone.out_channels == 32
    assert backbone.patch_size == 14

    square = backbone(torch.rand(2, 3, 280, 280))
    assert square.local_features.shape == (2, 32, 20, 20)
    assert square.global_token.shape == (2, 32)
    assert torch.isfinite(square.local_features).all()
    audit = backbone.checkpoint_audit()
    assert audit["selected_feature_layer"] == "final encoder block"
    assert audit["missing_checkpoint_keys"] == []
    assert audit["unexpected_checkpoint_keys"] == []
    assert audit["final_patch_token_shape"] == (2, 400, 32)
    assert len(audit["checkpoint_sha256"]) == 64
    assert all(
        not any(marker in key for marker in ("depth_head", "neck", "normal_head"))
        for key in backbone.state_dict()
    )

    rectangular = backbone(torch.rand(2, 3, 280, 392))
    assert rectangular.local_features.shape == (2, 32, 20, 28)


@pytest.mark.parametrize("kind,index", [("depth", 0), ("moge", 1)])
def test_salad_gem_and_boq_forward_compatibility(fake_checkpoints, kind, index):
    backbone = build_backbone(kind, fake_checkpoints[index])
    images = torch.rand(2, 3, 280, 280)
    features = backbone(images)

    salad = SALAD(
        num_channels=32, num_clusters=4, cluster_dim=8, token_dim=16, dropout=0
    )
    gem = GeMPool(in_channels=32, out_dim=16)
    boq = BoQ(
        in_channels=32,
        proj_channels=64,
        num_queries=2,
        num_layers=1,
        row_dim=4,
    )
    assert salad((features.local_features, features.global_token)).shape == (2, 48)
    assert gem(features.local_features).shape == (2, 16)
    assert boq(features.local_features)[0].shape == (2, 256)

    framework = VPRFramework(backbone, salad, loss_function=nn.Identity())
    assert framework(images).shape == (2, 48)


@pytest.mark.parametrize("kind,index", [("depth", 0), ("moge", 1)])
@pytest.mark.parametrize("unfrozen", [0, 4])
def test_frozen_and_ft4_gradients_and_optimizer_step(
    fake_checkpoints, kind, index, unfrozen
):
    backbone = build_backbone(
        kind, fake_checkpoints[index], num_unfrozen_blocks=unfrozen
    )
    aggregator = GeMPool(in_channels=32, out_dim=16)
    before = backbone.encoder.blocks[-1].weight.detach().clone()
    parameters = [
        parameter
        for module in (backbone, aggregator)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.SGD(parameters, lr=1e-3)
    descriptor = aggregator(backbone(torch.rand(2, 3, 28, 42)).local_features)
    descriptor.sum().backward()

    for block in backbone.encoder.blocks[:-4] if unfrozen else backbone.encoder.blocks:
        assert all(parameter.grad is None for parameter in block.parameters())
    if unfrozen:
        assert all(
            any(parameter.requires_grad for parameter in block.parameters())
            for block in backbone.encoder.blocks[-4:]
        )
        assert backbone.encoder.blocks[-1].weight.grad is not None
    optimizer.step()
    if unfrozen:
        assert not torch.equal(before, backbone.encoder.blocks[-1].weight)
    else:
        torch.testing.assert_close(before, backbone.encoder.blocks[-1].weight)


@pytest.mark.parametrize("kind,index", [("depth", 0), ("moge", 1)])
def test_framework_state_round_trip_preserves_descriptor(
    fake_checkpoints, kind, index
):
    def make_model():
        backbone = build_backbone(kind, fake_checkpoints[index])
        aggregator = GeMPool(in_channels=32, out_dim=16)
        return VPRFramework(backbone, aggregator, loss_function=nn.Identity())

    images = torch.rand(2, 3, 28, 42)
    original = make_model().eval()
    with torch.no_grad():
        expected = original(images)
    state = original.state_dict()
    restored = make_model().eval()
    incompatible = restored.load_state_dict(state, strict=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys
    with torch.no_grad():
        actual = restored(images)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    counts = benchmark_parameter_counts(restored.backbone, restored.aggregator)
    assert counts["encoder_parameters"] > 0
    assert counts["aggregator_parameters"] > 0
    assert counts["total_benchmark_parameters"] == (
        counts["encoder_parameters"] + counts["aggregator_parameters"]
    )


def test_depth_checkpoint_without_encoder_fails(fake_official_modules, tmp_path):
    checkpoint = tmp_path / "depth_anything_v2_vitb.pth"
    torch.save({"depth_head.weight": torch.ones(1)}, checkpoint)
    with pytest.raises(RuntimeError, match="no 'pretrained\\.\\*' encoder weights"):
        DepthAnythingV2Backbone(checkpoint_path=str(checkpoint))


@pytest.mark.skipif(
    not (
        os.getenv("DEPTH_ANYTHING_V2_REPO")
        and os.getenv("DEPTH_ANYTHING_V2_CHECKPOINT")
    ),
    reason="set DEPTH_ANYTHING_V2_REPO and DEPTH_ANYTHING_V2_CHECKPOINT",
)
def test_real_depth_anything_v2_checkpoint():
    backbone = DepthAnythingV2Backbone(
        repo_path=os.environ["DEPTH_ANYTHING_V2_REPO"],
        checkpoint_path=os.environ["DEPTH_ANYTHING_V2_CHECKPOINT"],
    ).eval()
    with torch.no_grad():
        output = backbone(torch.rand(2, 3, 280, 280))
    assert output.local_features.shape == (2, 768, 20, 20)
    assert torch.isfinite(output.local_features).all()


@pytest.mark.skipif(
    not (os.getenv("MOGE_REPO") and os.getenv("MOGE_MODEL")),
    reason="set MOGE_REPO and MOGE_MODEL",
)
def test_real_moge2_checkpoint():
    backbone = MoGe2Backbone(
        repo_path=os.environ["MOGE_REPO"],
        pretrained_model_name_or_path=os.environ["MOGE_MODEL"],
        local_files_only=True,
    ).eval()
    with torch.no_grad():
        output = backbone(torch.rand(2, 3, 280, 280))
    assert output.local_features.shape == (2, 768, 20, 20)
    assert torch.isfinite(output.local_features).all()
