import torch
from torch import nn

from src.core.vpr_framework import VPRFramework
from src.models.backbones import DualPathLoRAMASt3REncoder, LoRALinear


class DummyPatchEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=2, stride=2)
        self.calls = 0

    def forward(self, images, true_shape):
        self.calls += 1
        tokens = self.proj(images).flatten(2).transpose(1, 2)
        batch, count = tokens.shape[:2]
        positions = torch.zeros(batch, count, 2, dtype=torch.long, device=images.device)
        return tokens, positions


class DummyCombinedAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens, positions):
        query, key, value = self.qkv(tokens).chunk(3, dim=-1)
        return self.proj((query + key + value) / 3)


class DummyEncoderBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = DummyCombinedAttention(dim)
        self.calls = 0

    def forward(self, tokens, positions):
        self.calls += 1
        return tokens + self.attn(self.norm(tokens), positions)


class DummyLoss(nn.Module):
    def forward(self, descriptors, labels):
        return descriptors.sum(), 0.0


def build_dual_path_encoder() -> DualPathLoRAMASt3REncoder:
    dim = 32
    encoder = DualPathLoRAMASt3REncoder.__new__(DualPathLoRAMASt3REncoder)
    nn.Module.__init__(encoder)
    encoder.patch_embed = DummyPatchEmbed(dim)
    encoder.enc_blocks = nn.ModuleList([DummyEncoderBlock(dim) for _ in range(6)])
    encoder.enc_norm = nn.LayerNorm(dim)
    encoder.patch_size = 2
    encoder.out_channels = dim
    encoder.backbone_name = "dummy_dual_lora"
    encoder.num_unfrozen_blocks = 0
    encoder.detach_adapter_input = True
    encoder.retrieval_adapter = None
    encoder._frozen_blocks = list(encoder.enc_blocks)
    encoder._trainable_blocks = []
    encoder.requires_grad_(False)
    encoder.lora_rank = 4
    encoder.lora_alpha = 8.0
    encoder.lora_tail_blocks = 4
    encoder.tail_start = 2
    encoder._encoder_blocks = list(encoder.enc_blocks)
    encoder._lora_modules = encoder._install_attention_lora(
        encoder._encoder_blocks[encoder.tail_start :],
        rank=encoder.lora_rank,
        alpha=encoder.lora_alpha,
        dropout=0.0,
    )
    return encoder


def test_lora_is_installed_only_on_final_four_attention_blocks():
    encoder = build_dual_path_encoder()

    assert isinstance(encoder.enc_blocks[0].attn.qkv, nn.Linear)
    assert isinstance(encoder.enc_blocks[1].attn.proj, nn.Linear)
    for block in encoder.enc_blocks[2:]:
        assert isinstance(block.attn.qkv, LoRALinear)
        assert isinstance(block.attn.proj, LoRALinear)
    assert len(encoder._lora_modules) == 8

    trainable = {
        name for name, parameter in encoder.named_parameters() if parameter.requires_grad
    }
    assert trainable
    assert all(".lora_down." in name or ".lora_up." in name for name in trainable)


def test_geometry_is_invariant_while_retrieval_uses_lora():
    torch.manual_seed(1)
    encoder = build_dual_path_encoder().eval()
    images = torch.rand(2, 3, 4, 6)

    initial = encoder(images, need_geometry=True, need_retrieval=True)
    torch.testing.assert_close(
        initial.geometry_tokens,
        initial.retrieval.local_features.flatten(2).transpose(1, 2),
    )

    for module in encoder._lora_modules:
        nn.init.normal_(module.lora_up.weight, std=0.02)
    adapted = encoder(images, need_geometry=True, need_retrieval=True)

    torch.testing.assert_close(adapted.geometry_tokens, initial.geometry_tokens)
    retrieval_tokens = adapted.retrieval.local_features.flatten(2).transpose(1, 2)
    assert not torch.allclose(retrieval_tokens, adapted.geometry_tokens)


def test_retrieval_only_skips_geometry_tail_and_backpropagates_through_lora():
    encoder = build_dual_path_encoder().train()
    images = torch.rand(3, 3, 6, 8)

    output = encoder(images, need_geometry=False, need_retrieval=True)

    assert output.geometry_tokens is None
    assert encoder.patch_embed.calls == 1
    assert [block.calls for block in encoder.enc_blocks[:2]] == [1, 1]
    assert [block.calls for block in encoder.enc_blocks[2:]] == [1, 1, 1, 1]
    output.retrieval.local_features.sum().backward()
    assert all(module.lora_up.weight.grad is not None for module in encoder._lora_modules)
    frozen_parameters = [
        parameter
        for name, parameter in encoder.named_parameters()
        if ".lora_down." not in name and ".lora_up." not in name
    ]
    assert all(parameter.grad is None for parameter in frozen_parameters)


def test_full_dual_path_runs_shared_stem_once_and_each_tail_once():
    encoder = build_dual_path_encoder().eval()

    output = encoder(
        torch.rand(2, 3, 4, 4),
        need_geometry=True,
        need_retrieval=True,
    )

    assert output.geometry_tokens is not None
    assert output.retrieval is not None
    assert encoder.patch_embed.calls == 1
    assert [block.calls for block in encoder.enc_blocks[:2]] == [1, 1]
    assert [block.calls for block in encoder.enc_blocks[2:]] == [2, 2, 2, 2]


def test_lora_routing_restores_state_after_an_exception():
    encoder = build_dual_path_encoder()
    assert all(module.enabled for module in encoder._lora_modules)

    try:
        with encoder.lora_routing(False):
            assert not any(module.enabled for module in encoder._lora_modules)
            raise RuntimeError("test")
    except RuntimeError:
        pass

    assert all(module.enabled for module in encoder._lora_modules)


def test_dual_path_supports_bf16_batches_variable_sizes_and_namespaced_state():
    encoder = build_dual_path_encoder().eval()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        output = encoder(
            torch.rand(3, 3, 8, 10),
            need_geometry=True,
            need_retrieval=True,
        )

    assert output.geometry_tokens.shape == (3, 20, 32)
    assert output.retrieval.local_features.shape == (3, 32, 4, 5)
    assert output.retrieval.local_features.dtype == torch.bfloat16
    lora_state = encoder.lora_state_dict()
    assert len(lora_state) == 16
    assert all(".lora_down." in key or ".lora_up." in key for key in lora_state)
    assert "enc_blocks.2.attn.qkv.lora_down.weight" in lora_state


def test_vpr_framework_requests_retrieval_only_route():
    encoder = build_dual_path_encoder().eval()
    framework = VPRFramework(
        backbone=encoder,
        aggregator=nn.AdaptiveAvgPool2d((1, 1)),
        loss_function=DummyLoss(),
        verbose=False,
    )

    framework(torch.rand(2, 3, 4, 6))

    assert encoder.patch_embed.calls == 1
    assert [block.calls for block in encoder.enc_blocks[2:]] == [1, 1, 1, 1]
