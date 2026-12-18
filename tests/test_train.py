"""Learning-rate schedule, the cached-embedding backward and the update counts of ``fit``."""

import json
import math

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from allocentric.loss import cecl_loss
from allocentric.train import cached_backward, cosine_schedule, fit, group_ids


class Stub(nn.Module):
    """Linear embedding of flat clips, with the loss interface of ``CECLModel``."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Linear(8, 4).double()
        self.logit_scale = nn.Parameter(torch.tensor(10.0, dtype=torch.float64).log())
        self.logit_bias = nn.Parameter(torch.tensor(-3.0, dtype=torch.float64))

    def forward(self, video):
        return self.net(video)

    def loss(self, z, group):
        return cecl_loss(z, group, self.logit_scale, self.logit_bias)


def batches(n: int, seed: int = 0) -> list[dict]:
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        counts = torch.randint(2, 6, (3,), generator=gen)
        out.append({"video": torch.randn(int(counts.sum()), 8, generator=gen).double()})
        out[-1]["counts"] = counts
    return out


def train_cfg(**overrides):
    train = {
        "epochs": 2,
        "max_steps": None,
        "grad_accum": 4,
        "microbatches_per_loss": 1,
        "clip_grad_norm": 1.0,
        "lr": 1.0e-3,
        "weight_decay": 0.01,
        "fused_adamw": False,
        "warmup_steps": 1,
        "min_lr_ratio": 0.1,
        "val_fraction": 1.0,
        "log_every": 1,
    }
    return OmegaConf.create({"train": train | overrides})


def records(out_dir):
    return [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]


def test_cosine_schedule():
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = cosine_schedule(optimizer, total_steps=12, warmup_steps=4, min_lr_ratio=0.1)
    lrs = []
    for _ in range(13):
        lrs.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    assert lrs[:5] == [0.25, 0.25, 0.5, 0.75, 1.0]
    assert lrs[8] == pytest.approx(0.55)
    assert lrs[12] == pytest.approx(0.1)


def test_cached_backward_equals_one_large_batch():
    cache_model, full_model = Stub(), Stub()
    data = batches(3)
    with torch.no_grad():
        cache = [(b["video"], b["counts"], cache_model(b["video"])) for b in data]
    loss = cached_backward(cache_model, cache)
    video = torch.cat([b["video"] for b in data])
    counts = torch.cat([b["counts"] for b in data])
    full = full_model.loss(full_model(video), group_ids(counts, video.device))
    full.backward()
    assert loss.item() == pytest.approx(full.item())
    for a, b in zip(cache_model.parameters(), full_model.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


@pytest.mark.parametrize(
    "overrides, updates, total",
    [
        ({}, [3, 3], 6),  # 10 microbatches per epoch, windows of 4, 4 and 2
        ({"max_steps": 4}, [3, 1], 4),
        # one loss per 4 cached microbatches; the schedule length is ceil(20 / 4)
        ({"grad_accum": 1, "microbatches_per_loss": 4, "clip_grad_norm": None}, [3, 3], 5),
    ],
)
def test_update_counts(tmp_path, overrides, updates, total):
    cfg = train_cfg(**overrides)
    fit(Stub(), {"train": batches(10), "val": batches(2, seed=1)}, cfg, tmp_path)
    logged = records(tmp_path)
    steps = [r for r in logged if "loss" in r]
    assert [sum(r["epoch"] == e for r in steps) for e in range(2)] == updates
    assert [r["step"] for r in steps] == list(range(1, sum(updates) + 1))
    progress = min((sum(updates) - 2) / (total - 1), 1.0)  # the last update runs at step n - 1
    expected = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    assert steps[-1]["lr"] == pytest.approx(cfg.train.lr * expected)
    assert all(math.isfinite(r.get("loss", r.get("val_loss"))) for r in logged)


def test_accumulation_averages_microbatch_losses(tmp_path):
    data = batches(4)
    accumulated = fit(Stub(), {"train": data, "val": data[:1]}, train_cfg(epochs=1), tmp_path)
    reference = Stub()
    optimizer = torch.optim.AdamW(reference.parameters(), lr=1.0e-3, weight_decay=0.01)
    for b in data:
        z = reference(b["video"])
        (reference.loss(z, group_ids(b["counts"], z.device)) / 4).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    optimizer.step()
    for a, b in zip(accumulated.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a, b)


def test_cached_regime_rejects_accumulation(tmp_path):
    cfg = train_cfg(microbatches_per_loss=2)
    with pytest.raises(ValueError):
        fit(Stub(), {"train": batches(4), "val": batches(1)}, cfg, tmp_path)
