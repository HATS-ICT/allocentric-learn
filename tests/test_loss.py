"""The CECL loss equals the reference formula of the legacy X-Ego training code."""

import pytest
import torch
import torch.nn.functional as F

from allocentric.loss import cecl_loss


def reference_loss(embeddings, counts, logit_scale, logit_bias):
    """Frozen copy of the legacy ``create_alignment_matrix`` and ``compute_contrastive_loss``."""
    batch = torch.repeat_interleave(torch.arange(len(counts)), counts)
    labels = (batch.unsqueeze(0) == batch.unsqueeze(1)).float()
    normalized = F.normalize(embeddings, p=2, dim=-1)
    logits = torch.matmul(normalized, normalized.t()) * logit_scale.exp() + logit_bias
    loglik = F.logsigmoid((2 * labels - 1) * logits)
    loglik = loglik.masked_fill(torch.eye(logits.shape[0], dtype=torch.bool), 0.0)
    return -torch.sum(loglik, dim=-1).mean()


COUNTS = [[2], [5, 5], [3, 2], [2, 3, 4, 5, 1], [1, 1, 1], [4] * 16]


@pytest.mark.parametrize("counts", COUNTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_reference(counts, dtype):
    torch.manual_seed(len(counts))
    counts = torch.tensor(counts)
    z = torch.randn(int(counts.sum()), 768).to(dtype)
    scale, bias = torch.tensor(10.0).log(), torch.tensor(-3.0)
    group = torch.repeat_interleave(torch.arange(len(counts)), counts)
    new, ref = cecl_loss(z, group, scale, bias), reference_loss(z, counts, scale, bias)
    assert new.dtype == ref.dtype == torch.float32
    assert torch.equal(new, ref)


def test_gradients_match_reference():
    torch.manual_seed(0)
    counts = torch.tensor([3, 5, 2, 4])
    group = torch.repeat_interleave(torch.arange(4), counts)
    grads = []
    for loss_fn, groups in ((cecl_loss, group), (reference_loss, counts)):
        z = torch.randn(14, 64, generator=torch.Generator().manual_seed(1)).requires_grad_()
        scale = torch.tensor(2.3).requires_grad_()
        bias = torch.tensor(-3.0).requires_grad_()
        loss_fn(z, groups, scale, bias).backward()
        grads.append((z.grad, scale.grad, bias.grad))
    for new, ref in zip(*grads, strict=True):
        assert torch.equal(new, ref)


def test_group_ids_need_not_be_contiguous():
    torch.manual_seed(0)
    z = torch.randn(6, 16)
    scale, bias = torch.tensor(1.0), torch.tensor(0.0)
    a = cecl_loss(z, torch.tensor([0, 0, 1, 1, 2, 2]), scale, bias)
    b = cecl_loss(z, torch.tensor([7, 7, 3, 3, 9, 9]), scale, bias)
    assert torch.equal(a, b)
