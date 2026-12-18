"""CECL model: encoder, projector, and the learned logit scale and bias of Eq. 1 (Sec. 4.1)."""

from pathlib import Path

import torch
from torch import Tensor, nn

from allocentric.encoders import VideoEncoder
from allocentric.loss import cecl_loss


class CECLModel(nn.Module):
    """Encoder ``f``, projector ``g`` and the scale ``e^a`` and bias ``b`` of the CECL loss.

    The projector has one hidden layer. Stage 2 discards it and probes the encoder output ``h``.
    """

    def __init__(
        self,
        backbone: str = "siglip2",
        trainable_blocks: int = 3,
        proj_dim: int = 768,
        logit_scale_init: float = 10.0,
        logit_bias_init: float = -3.0,
    ) -> None:
        super().__init__()
        self.config = {
            "backbone": backbone,
            "trainable_blocks": int(trainable_blocks),
            "proj_dim": int(proj_dim),
            "logit_scale_init": float(logit_scale_init),
            "logit_bias_init": float(logit_bias_init),
        }
        self.encoder = VideoEncoder(backbone, trainable_blocks)
        self.projector = nn.Sequential(
            nn.Linear(self.encoder.dim, proj_dim), nn.GELU(), nn.Linear(proj_dim, proj_dim)
        )
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)).log())
        self.logit_bias = nn.Parameter(torch.tensor(float(logit_bias_init)))

    def forward(self, video: Tensor) -> Tensor:
        """Projected embeddings ``g(f(V))`` of clips ``[N, T, 3, H, W]``, before normalization."""
        return self.projector(self.encoder(video))

    def loss(self, z: Tensor, group: Tensor) -> Tensor:
        return cecl_loss(z, group, self.logit_scale, self.logit_bias)

    def save(self, path: str | Path) -> None:
        """Save ``{"config": constructor kwargs, "state_dict": weights}`` with ``torch.save``."""
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CECLModel":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model


@torch.no_grad()
def encode(encoder: VideoEncoder, video: Tensor) -> Tensor:
    """Frozen features ``h`` for the probes, in float32, with bfloat16 autocast on GPU."""
    encoder.eval()
    with torch.autocast(video.device.type, torch.bfloat16, enabled=video.device.type == "cuda"):
        return encoder(video).float()
