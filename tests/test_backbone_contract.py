import torch
from torch import nn

from src.models.backbones.common import (
    BackboneOutput,
    DinoLikeBackbone,
    tokens_to_feature_map,
)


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
