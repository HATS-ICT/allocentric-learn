"""Cross-Ego Contrastive Learning (CECL) objective."""

import torch
import torch.nn.functional as F
from torch import Tensor


def cecl_loss(
    z: Tensor, group: Tensor, logit_scale: Tensor, logit_bias: Tensor | None = None
) -> Tensor:
    """Sigmoid contrastive loss over synchronized views.

    Views that share a ``group`` id (teammates observed at the same moment) are
    positives, and every other pair in the batch is a negative.

    Args:
        z: ``[N, D]`` projected embeddings of N views.
        group: ``[N]`` integer group id of each view.
        logit_scale: log-temperature (scalar). Similarities are scaled by ``exp(logit_scale)``.
        logit_bias: optional additive logit bias (scalar), as in SigLIP.

    Returns:
        Scalar loss: the per-view sum of pairwise negative log-likelihoods,
        averaged over views. Self-pairs are excluded.
    """
    z = F.normalize(z, dim=-1)
    logits = z @ z.T * logit_scale.exp()
    if logit_bias is not None:
        logits = logits + logit_bias
    # A float32 sign keeps the log-sigmoid in float32 when logits are bfloat16.
    sign = (group[:, None] == group[None, :]).float() * 2 - 1
    loglik = F.logsigmoid(sign * logits)
    loglik = loglik.masked_fill(torch.eye(len(z), dtype=torch.bool, device=z.device), 0.0)
    return -loglik.sum(dim=-1).mean()
