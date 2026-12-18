"""Pretrained video encoders and their input processors (Sec. 4.2, Appendix C)."""

import torch
from torch import Tensor, nn
from transformers import AutoImageProcessor, AutoModel, VJEPA2VideoProcessor
from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2AttentivePooler

BACKBONES = {
    "clip": "openai/clip-vit-base-patch32",
    "siglip2": "google/siglip2-base-patch16-224",
    "dinov2": "facebook/dinov2-base",
    "vjepa2": "facebook/vjepa2-vitl-fpc16-256-ssv2",
}


class VideoEncoder(nn.Module):
    """Maps clips ``[B, T, 3, H, W]`` to features ``h`` of shape ``[B, dim]``.

    CLIP, SigLIP2 and DINOv2 encode every frame and average the frame features over time.
    V-JEPA2 encodes the clip jointly and pools its tokens with an attentive pooler that is
    randomly initialized and trained with the last blocks. Only the last ``trainable_blocks``
    transformer blocks and the final norm of the backbone receive gradients.
    """

    def __init__(self, backbone: str, trainable_blocks: int = 3) -> None:
        super().__init__()
        self.backbone = backbone
        model = AutoModel.from_pretrained(BACKBONES[backbone])
        if backbone in ("clip", "siglip2"):
            model = model.vision_model
        self.model = model
        self.pooler = VJEPA2AttentivePooler(model.config) if backbone == "vjepa2" else None
        hidden = model.config.hidden_size
        self.dim = 2 * hidden if backbone == "dinov2" else hidden

        self.model.requires_grad_(False)
        if trainable_blocks > 0:
            if backbone in ("clip", "siglip2"):
                blocks, norm = model.encoder.layers, model.post_layernorm
            elif backbone == "dinov2":
                blocks, norm = model.encoder.layer, model.layernorm
            else:
                blocks, norm = model.encoder.layer, model.encoder.layernorm
            for module in [*blocks[-trainable_blocks:], norm]:
                module.requires_grad_(True)

    def forward(self, video: Tensor) -> Tensor:
        if self.pooler is not None:
            tokens = self.model(pixel_values_videos=video, skip_predictor=True).last_hidden_state
            return self.pooler(tokens)
        b, t = video.shape[:2]
        tokens = self.model(pixel_values=video.flatten(0, 1)).last_hidden_state
        tokens = tokens.view(b, t, *tokens.shape[1:])  # [B, T, L, E]
        if self.backbone == "siglip2":  # no class token
            frames = tokens.mean(dim=2)
        elif self.backbone == "clip":  # patch tokens after the class token
            frames = tokens[:, :, 1:].mean(dim=2)
        else:  # dinov2: class token and mean patch token
            frames = torch.cat([tokens[:, :, 0], tokens[:, :, 1:].mean(dim=2)], dim=-1)
        return frames.mean(dim=1)


class Preprocessor:
    """Resizes and normalizes ``[T, 3, H, W]`` frames in 0-255 with the backbone's processor."""

    def __init__(self, backbone: str) -> None:
        name = BACKBONES[backbone]
        self.video = backbone == "vjepa2"
        if self.video:
            self.processor = VJEPA2VideoProcessor.from_pretrained(name)
        else:
            self.processor = AutoImageProcessor.from_pretrained(name, use_fast=True)

    def __call__(self, frames: Tensor) -> Tensor:
        if self.video:
            return self.processor(videos=frames, return_tensors="pt").pixel_values_videos[0]
        return self.processor(images=frames, return_tensors="pt").pixel_values
