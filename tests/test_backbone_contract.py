import torch
from torch import nn

from src.models.backbones.common import (
    BackboneOutput,
    DinoLikeBackbone,
    PostEncoderLowRankAdapter,
    tokens_to_feature_map,
)
from src.models.backbones.external_3d import MASt3REncoder


class DummyDino(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
        self.norm = nn.LayerNorm(4)

    def forward_features(self, images):
        batch_size = images.shape[0]
        return {
            "x_norm_patchtokens": torch.ones(batch_size, 4, 4),
            "x_norm_clstoken": torch.full((batch_size, 4), 2.0),
        }


def test_dino_adapter_contract_and_freezing():
    backbone = DinoLikeBackbone(
        DummyDino(),
        backbone_name="dummy",
        patch_size=2,
        out_channels=4,
        num_unfrozen_blocks=1,
    )
    output = backbone(torch.rand(2, 3, 4, 4))
    assert isinstance(output, BackboneOutput)
    assert output.local_features.shape == (2, 4, 2, 2)
    assert output.global_token.shape == (2, 4)
    assert not any(param.requires_grad for param in backbone.encoder.blocks[0].parameters())
    assert all(param.requires_grad for param in backbone.encoder.blocks[-1].parameters())


def test_token_grid_validation():
    tokens = torch.ones(1, 5, 8)
    try:
        tokens_to_feature_map(tokens, (4, 4), 2)
    except ValueError as error:
        assert "Expected 4 patch tokens" in str(error)
    else:
        raise AssertionError("A mismatched token grid must fail")


def test_post_encoder_adapter_is_identity_at_initialization_and_backpropagates():
    adapter = PostEncoderLowRankAdapter(dim=32, rank=16, dropout=0.0)
    base_tokens = torch.randn(2, 6, 32).detach()

    retrieval_tokens = adapter(base_tokens)

    torch.testing.assert_close(retrieval_tokens, base_tokens)
    assert retrieval_tokens.shape == base_tokens.shape
    assert retrieval_tokens.requires_grad
    retrieval_tokens.sum().backward()
    assert adapter.up.weight.grad is not None
    assert torch.count_nonzero(adapter.up.weight.grad) > 0
    assert torch.count_nonzero(adapter.up.weight) == 0


def test_post_encoder_adapter_supports_only_benchmark_ranks():
    for rank in (16, 32, 64):
        adapter = PostEncoderLowRankAdapter(dim=128, rank=rank)
        assert adapter.rank == rank

    try:
        PostEncoderLowRankAdapter(dim=128, rank=8)
    except ValueError as error:
        assert "rank must be one of" in str(error)
    else:
        raise AssertionError("An unsupported adapter rank must fail")


class DummyMASt3RPatchEmbed(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.projection = nn.Conv2d(3, dim, kernel_size=2, stride=2)
        self.calls = 0

    def forward(self, images, true_shape):
        self.calls += 1
        tokens = self.projection(images).flatten(2).transpose(1, 2)
        positions = torch.zeros(
            tokens.shape[:2], device=tokens.device, dtype=torch.long
        )
        return tokens, positions


class DummyMASt3RBlock(nn.Module):
    def forward(self, tokens, positions):
        return tokens


def build_dummy_mast3r_adapter() -> MASt3REncoder:
    backbone = MASt3REncoder.__new__(MASt3REncoder)
    nn.Module.__init__(backbone)
    backbone.patch_embed = DummyMASt3RPatchEmbed()
    backbone.enc_blocks = nn.ModuleList([DummyMASt3RBlock()])
    backbone.enc_norm = nn.LayerNorm(32)
    backbone.patch_size = 2
    backbone.out_channels = 32
    backbone.backbone_name = "dummy_mast3r_adapter"
    backbone.num_unfrozen_blocks = 0
    backbone.detach_adapter_input = True
    backbone.retrieval_adapter = PostEncoderLowRankAdapter(32, 16, dropout=0.0)
    backbone.patch_embed.requires_grad_(False)
    backbone.enc_blocks.requires_grad_(False)
    backbone.enc_norm.requires_grad_(False)
    backbone._frozen_blocks = list(backbone.enc_blocks)
    backbone._trainable_blocks = []
    return backbone


def test_mast3r_adapter_encodes_once_and_preserves_geometry_tokens():
    backbone = build_dummy_mast3r_adapter()
    images = torch.rand(2, 3, 4, 6)

    trainable_names = {
        name for name, parameter in backbone.named_parameters() if parameter.requires_grad
    }
    assert trainable_names
    assert all(name.startswith("retrieval_adapter.") for name in trainable_names)

    geometry_tokens, retrieval_tokens, positions = backbone.encode_token_branches(images)

    assert backbone.patch_embed.calls == 1
    assert geometry_tokens.shape == retrieval_tokens.shape == (2, 6, 32)
    assert positions.shape == (2, 6)
    torch.testing.assert_close(retrieval_tokens, geometry_tokens)
    assert not geometry_tokens.requires_grad
    assert retrieval_tokens.requires_grad


def test_mast3r_adapter_output_shape_dtype_and_checkpoint_namespace():
    backbone = build_dummy_mast3r_adapter()
    images = torch.rand(3, 3, 6, 8)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = backbone(images)

    assert backbone.patch_embed.calls == 1
    assert output.local_features.shape == (3, 32, 3, 4)
    assert output.global_token.shape == (3, 32)
    assert output.local_features.dtype == torch.bfloat16
    state_keys = backbone.state_dict().keys()
    assert "retrieval_adapter.up.weight" in state_keys
    assert all(not key.startswith("retrieval_adapter.enc_") for key in state_keys)


def test_mast3r_adapter_and_unfrozen_blocks_are_mutually_exclusive():
    try:
        MASt3REncoder(num_unfrozen_blocks=1, adapter_rank=16)
    except ValueError as error:
        assert "not both" in str(error)
    else:
        raise AssertionError("Adapter training and block fine-tuning must not be combined")
