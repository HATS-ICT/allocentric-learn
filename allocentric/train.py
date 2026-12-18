"""Stage-1 CECL training (Sec. 4.1, Sec. 6, Appendix D, Tables 14-15).

Two regimes share this loop. The benchmark regime computes one loss per microbatch of
synchronized groups and accumulates gradients over ``grad_accum`` microbatches. The large-batch
regime computes one loss over the embeddings of ``microbatches_per_loss`` microbatches. It
first embeds each microbatch without gradients, takes the loss and its gradient with respect to
the cached embeddings, and then replays every microbatch to carry that gradient into the encoder.
"""

import json
import logging
import math
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader

from allocentric.data import GroupDataset, make_loader
from allocentric.encoders import Preprocessor
from allocentric.model import CECLModel

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_schedule(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup, then cosine decay to ``min_lr_ratio`` of the base learning rate."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def group_ids(counts: Tensor, device: torch.device) -> Tensor:
    """Group index of every clip, from the group sizes of a batch."""
    return torch.repeat_interleave(torch.arange(len(counts)), counts).to(device)


def cached_backward(model: CECLModel, cache: list[tuple[Tensor, Tensor, Tensor]]) -> Tensor:
    """Backward of one loss over all cached microbatches ``(video, counts, embeddings)``."""
    z = torch.cat([emb for _, _, emb in cache]).requires_grad_()
    loss = model.loss(z, group_ids(torch.cat([c for _, c, _ in cache]), z.device))
    loss.backward()
    for (video, _, _), grad in zip(cache, z.grad.split([len(e) for _, _, e in cache])):
        (model(video.to(z.device)) * grad).sum().backward()
    return loss.detach()


@torch.no_grad()
def evaluate(model: CECLModel, loader: DataLoader, fraction: float, autocast) -> float:
    """Mean loss over the first ``fraction`` of the validation batches (monitoring only)."""
    model.eval()
    device = model.logit_scale.device
    losses = []
    for batch in islice(loader, max(1, int(fraction * len(loader)))):
        with autocast:
            z = model(batch["video"].to(device))
            losses.append(model.loss(z, group_ids(batch["counts"], device)).item())
    model.train()
    return sum(losses) / len(losses)


def fit(
    model: CECLModel, loaders: dict[str, DataLoader], cfg: DictConfig, out_dir: Path
) -> CECLModel:
    """Run the optimization of ``cfg.train`` and return the model after the last update."""
    t = cfg.train
    device = model.logit_scale.device
    autocast = torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay, fused=t.fused_adamw)
    per_loss = t.microbatches_per_loss
    if per_loss > 1 and t.grad_accum > 1:
        raise ValueError("microbatches_per_loss > 1 requires grad_accum = 1")
    n = len(loaders["train"])
    total = math.ceil(n / t.grad_accum) * t.epochs
    total = math.ceil(min(total, t.max_steps or total) / per_loss)
    scheduler = cosine_schedule(optimizer, total, t.warmup_steps, t.min_lr_ratio)
    log.info("%d trainable tensors, %d batches per epoch, %d updates", len(params), n, total)

    step, cache, losses = 0, [], []
    with open(out_dir / "log.jsonl", "a") as log_file:
        for epoch in range(t.epochs):
            model.train()
            for i, batch in enumerate(islice(loaders["train"], n)):
                last = i + 1 == n
                if per_loss > 1:
                    with autocast, torch.no_grad():
                        z = model(batch["video"].to(device, non_blocking=True))
                    cache.append((batch["video"], batch["counts"], z))
                    if len(cache) < per_loss and not last:
                        continue
                    with autocast:  # replayed forwards run in the precision of the cached ones
                        losses.append(cached_backward(model, cache).item())
                    cache = []
                else:
                    with autocast:
                        z = model(batch["video"].to(device, non_blocking=True))
                        loss = model.loss(z, group_ids(batch["counts"], device))
                    (loss / t.grad_accum).backward()
                    losses.append(loss.item())
                    if (i + 1) % t.grad_accum and not last:
                        continue
                if t.clip_grad_norm:
                    torch.nn.utils.clip_grad_norm_(params, t.clip_grad_norm)
                lr = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % t.log_every == 0:
                    record = {"step": step, "epoch": epoch, "loss": sum(losses) / len(losses)}
                    record["lr"] = lr
                    log_file.write(json.dumps(record) + "\n")
                    log.info(
                        "step %d/%d  loss %.4f  lr %.2e", step, total, record["loss"], record["lr"]
                    )
                    losses = []
                if step == t.max_steps:
                    return model
            val_loss = evaluate(model, loaders["val"], t.val_fraction, autocast)
            log_file.write(json.dumps({"step": step, "epoch": epoch, "val_loss": val_loss}) + "\n")
            log.info("epoch %d  val loss %.4f", epoch, val_loss)
    return model


def train(cfg: DictConfig) -> Path:
    """Train CECL as configured, then write ``model.pt`` to ``cfg.out_dir``."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")
    torch.set_float32_matmul_precision("medium")
    seed_everything(cfg.seed)
    d = cfg.data
    map_dir = Path(d.root) / d.map
    preprocess = Preprocessor(cfg.model.backbone)
    datasets = {
        p: GroupDataset(map_dir, d.groups, p, d.positives, preprocess) for p in ("train", "val")
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CECLModel(**cfg.model).to(device)
    loaders = {
        p: make_loader(
            ds, d.batch_size, d.batch_unit, d.num_workers, d.persistent_workers, p == "train"
        )
        for p, ds in datasets.items()
    }
    fit(model, loaders, cfg, out_dir).save(out_dir / "model.pt")
    log.info("saved %s", out_dir / "model.pt")
    return out_dir / "model.pt"
