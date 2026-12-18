"""Encoder pooling, trainable blocks and the checkpoint format, on tiny random backbones."""

import pytest
import torch
from transformers import (
    CLIPVisionConfig,
    CLIPVisionModel,
    Dinov2Config,
    Dinov2Model,
    SiglipVisionConfig,
    SiglipVisionModel,
    VJEPA2Config,
    VJEPA2Model,
)

from allocentric import encoders
from allocentric.model import CECLModel, encode

SMALL = {"hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 2}
IMAGE = {**SMALL, "intermediate_size": 64, "image_size": 32, "patch_size": 16}
TINY = {
    "siglip2": lambda: SiglipVisionModel(SiglipVisionConfig(**IMAGE)),
    "clip": lambda: CLIPVisionModel(CLIPVisionConfig(**IMAGE)),
    "dinov2": lambda: Dinov2Model(Dinov2Config(**IMAGE)),
    "vjepa2": lambda: VJEPA2Model(
        VJEPA2Config(
            **SMALL,
            mlp_ratio=2,
            crop_size=32,
            patch_size=16,
            frames_per_clip=4,
            tubelet_size=2,
            pred_hidden_size=16,
            pred_num_hidden_layers=1,
            pred_num_attention_heads=2,
            num_pooler_layers=1,
        )
    ),
}
NAMES = {v: k for k, v in encoders.BACKBONES.items()}
TRAINABLE = {  # parameter-name prefixes that receive gradients with trainable_blocks=2
    "siglip2": ("encoder.layers.2.", "encoder.layers.3.", "post_layernorm."),
    "clip": ("encoder.layers.2.", "encoder.layers.3.", "post_layernorm."),
    "dinov2": ("encoder.layer.2.", "encoder.layer.3.", "layernorm."),
    "vjepa2": ("encoder.layer.2.", "encoder.layer.3.", "encoder.layernorm."),
}


@pytest.fixture(autouse=True)
def tiny_backbones(monkeypatch):
    class Auto:
        @staticmethod
        def from_pretrained(name):
            torch.manual_seed(0)
            return TINY[NAMES[name]]()

    monkeypatch.setattr(encoders, "AutoModel", Auto)


def clips(n: int = 3) -> torch.Tensor:
    return torch.randn(n, 4, 3, 32, 32, generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("backbone", list(TINY))
def test_trainable_parameters(backbone):
    encoder = encoders.VideoEncoder(backbone, trainable_blocks=2)
    trainable = {n for n, p in encoder.named_parameters() if p.requires_grad}
    prefixes = tuple(f"model.{p}" for p in TRAINABLE[backbone]) + ("pooler.",)
    expected = {n for n, _ in encoder.named_parameters() if n.startswith(prefixes)}
    assert trainable == expected
    assert any(n.startswith("model.") for n in trainable)
    frozen = encoders.VideoEncoder(backbone, trainable_blocks=0)
    assert all(n.startswith("pooler.") for n, p in frozen.named_parameters() if p.requires_grad)


@pytest.mark.parametrize("backbone", list(TINY))
def test_pooling(backbone):
    encoder = encoders.VideoEncoder(backbone).eval()
    video = clips()
    h = encoder(video)
    assert h.shape == (3, encoder.dim)
    assert encoder.dim == (64 if backbone == "dinov2" else 32)
    if backbone == "vjepa2":
        return
    with torch.no_grad():
        tokens = encoder.model(pixel_values=video.flatten(0, 1)).last_hidden_state
    tokens = tokens.view(3, 4, *tokens.shape[1:])
    if backbone == "siglip2":
        expected = tokens.mean(dim=(1, 2))
    elif backbone == "clip":
        expected = tokens[:, :, 1:].mean(dim=(1, 2))
    else:
        cls, patches = tokens[:, :, 0].mean(dim=1), tokens[:, :, 1:].mean(dim=(1, 2))
        expected = torch.cat([cls, patches], dim=-1)
    torch.testing.assert_close(h, expected)


def test_model_init_and_loss():
    model = CECLModel(proj_dim=16)
    assert model.logit_scale.exp().item() == pytest.approx(10.0)
    assert model.logit_bias.item() == -3.0
    z = model(clips(4))
    assert z.shape == (4, 16)
    loss = model.loss(z, torch.tensor([0, 0, 1, 1]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.logit_scale.grad is not None and model.projector[0].weight.grad is not None


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(3)
    model = CECLModel(proj_dim=16)
    with torch.no_grad():
        model.encoder.model.post_layernorm.weight.add_(1.0)
    model.save(tmp_path / "model.pt")
    checkpoint = torch.load(tmp_path / "model.pt", weights_only=True)
    assert set(checkpoint) == {"config", "state_dict"}
    assert checkpoint["config"]["backbone"] == "siglip2"
    loaded = CECLModel.load(tmp_path / "model.pt").eval()
    video = clips()
    with torch.no_grad():
        assert torch.equal(model.eval()(video), loaded(video))


def test_encode():
    encoder = encoders.VideoEncoder("siglip2")
    h = encode(encoder, clips())
    assert not encoder.training
    assert h.dtype == torch.float32 and not h.requires_grad and h.shape == (3, 32)
