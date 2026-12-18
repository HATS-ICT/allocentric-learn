"""Encode every observer window of a task set once per encoder into a feature shard.

    python scripts/extract.py checkpoints.synchronized_s1=runs/synchronized_s1/model.pt
    python scripts/extract.py backbone=clip labels=all_tasks shard=0 num_shards=4

Each window is decoded once and passed through every encoder of ``checkpoints``. A null
checkpoint names the unadapted ``backbone``. Encoders already present in the shard are skipped.
Clips follow the probe protocol of the paper: 5 s at 4 fps, HUD masked, no augmentation.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from omegaconf import OmegaConf
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from allocentric.data import clip_path, load_clip, load_offsets
from allocentric.encoders import Preprocessor, VideoEncoder
from allocentric.features import load_shard, save_shard
from allocentric.model import CECLModel, encode
from allocentric.tasks import expand, windows

log = logging.getLogger("extract")
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TICK_RATE = 64


class WindowDataset(Dataset):
    """Preprocessed clips of observer windows.

    A window starts at ``start_tick_norm / 64`` seconds plus the offset of its video. As in the
    probe loader of the paper, a video without an offset starts at 0 s.
    """

    def __init__(self, map_dir: Path, rows: pl.DataFrame, preprocess: Preprocessor) -> None:
        self.map_dir, self.rows, self.preprocess = map_dir, rows.to_dicts(), preprocess
        self.offsets = load_offsets(map_dir)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        r = self.rows[i]
        match, agent, rnd = r["match_id"], str(r["pov_steamid"]), int(r["round_num"])
        offset = self.offsets.get(match, {}).get(agent, {}).get(f"round_{rnd}", {})
        start = r["start_tick_norm"] / TICK_RATE + offset.get("offset_sec", 0.0)
        return self.preprocess(load_clip(clip_path(self.map_dir, match, agent, rnd), start)), i


def load_encoder(backbone: str, checkpoint: str | None) -> VideoEncoder:
    """The unadapted ``backbone`` for a null checkpoint, else the encoder of a CECL model."""
    if checkpoint is None:
        return VideoEncoder(backbone, 0)
    model = CECLModel.load(checkpoint)
    if model.config["backbone"] != backbone:
        raise ValueError(f"{checkpoint} holds {model.config['backbone']}, expected {backbone}")
    return model.encoder


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = OmegaConf.merge(
        OmegaConf.load(CONFIGS / "probe.yaml"), OmegaConf.from_dotlist(sys.argv[1:])
    )
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)  # the untrained V-JEPA2 pooler of the unadapted encoder
    rows = windows(Path(cfg.data_root), cfg.map, cfg.labels, expand(list(cfg.tasks)))
    rows = rows.gather_every(cfg.num_shards, offset=cfg.shard)
    ids = rows["window_id"].to_numpy()
    path = Path(cfg.features) / f"shard{cfg.shard:03d}of{cfg.num_shards:03d}.npz"
    done = {}
    if path.exists():
        have, done = load_shard(path)
        if not np.array_equal(have, ids):
            raise ValueError(f"{path} holds other windows than this task set and shard")
    todo = {n: c for n, c in cfg.checkpoints.items() if n not in done}
    if not todo:
        log.info("%s already holds %s", path, sorted(done))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoders = {n: load_encoder(cfg.backbone, c).to(device) for n, c in todo.items()}
    dataset = WindowDataset(Path(cfg.data_root) / cfg.map, rows, Preprocessor(cfg.backbone))
    loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    h = {n: np.zeros((len(ids), e.dim), np.float16) for n, e in encoders.items()}
    log.info("%d windows, encoders %s, on %s", len(ids), sorted(todo), device)
    for b, (video, index) in enumerate(loader):
        video = video.to(device)
        for n, encoder in encoders.items():
            h[n][index.numpy()] = encode(encoder, video).cpu().numpy()
        if b % 50 == 0:
            log.info("%d/%d windows", min((b + 1) * cfg.batch_size, len(ids)), len(ids))
    if not all(np.isfinite(v).all() for v in h.values()):
        raise FloatingPointError("non-finite features")
    save_shard(path, ids, {**done, **h})
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
