"""Clip loading, HUD masking and the positive groups of Stage 1 (Sec. 3, Sec. 6, Appendix B)."""

import csv
import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

SECONDS, FPS = 5.0, 4  # one window: 20 frames
TUBES, TUBE_MIN, TUBE_MAX = 3, 0.15, 0.35  # random tube mask: 3 boxes, 15-35% of each side
# HUD regions (x, y, w, h) in pixels of the 1280x720 recordings, scaled to the frame size:
# minimap, kill feed, status, chat, inventory and notifications (Fig. 9).
HUD_BOXES = [
    (0, 0, 214, 221),
    (0, 671, 130, 42),
    (410, 0, 477, 122),
    (0, 514, 361, 141),
    (1085, 495, 195, 225),
    (370, 655, 434, 65),
    (536, 531, 207, 44),
    (1010, 40, 270, 151),
    (538, 498, 205, 29),
    (802, 668, 108, 37),
    (607, 626, 67, 44),
    (623, 501, 33, 169),
]
Clip = tuple[str, int, str, float]  # match_id, round_num, agent_id, start_seconds


def clip_path(map_dir: Path, match_id: str, agent_id: str, round_num: int) -> Path:
    return map_dir / "video_306x306_4fps" / match_id / agent_id / f"round_{round_num}.mp4"


def load_offsets(map_dir: Path) -> dict:
    """Per-video synchronization offsets: ``offsets[match][agent][f"round_{n}"]["offset_sec"]``."""
    return json.loads((map_dir / "time_offset.json").read_text())


def load_clip(path: str | Path, start: float) -> Tensor:
    """Decode a 5 s window at 4 fps from ``start`` seconds and black out the HUD.

    Returns ``[20, 3, H, W]`` float16 in 0-255.
    """
    reader = VideoReader(str(path), ctx=cpu(0))
    times = np.linspace(start, start + SECONDS, int(SECONDS * FPS), endpoint=False)
    index = np.clip((times * reader.get_avg_fps()).astype(int), 0, len(reader) - 1)
    clip = torch.from_numpy(reader.get_batch(index.tolist()).asnumpy()).permute(0, 3, 1, 2).half()
    return hud_mask(clip)


def hud_mask(clip: Tensor) -> Tensor:
    """Zero the HUD regions of ``[T, 3, H, W]`` in place."""
    h, w = clip.shape[-2:]
    for x, y, bw, bh in HUD_BOXES:
        x1, x2 = round(x * w / 1280), round((x + bw) * w / 1280)
        y1, y2 = round(y * h / 720), round((y + bh) * h / 720)
        clip[:, :, y1:y2, x1:x2] = 0
    return clip


def tube_mask(clip: Tensor) -> Tensor:
    """Zero random boxes through all frames of ``[T, 3, H, W]`` (training augmentation)."""
    h, w = clip.shape[-2:]
    for _ in range(TUBES):
        tw = random.randint(int(w * TUBE_MIN), int(w * TUBE_MAX))
        th = random.randint(int(h * TUBE_MIN), int(h * TUBE_MAX))
        x, y = random.randint(0, w - tw), random.randint(0, h - th)
        clip[:, :, y : y + th, x : x + tw] = 0
    return clip


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_groups(path: Path, partition: str, positives: str) -> list[list[Clip]]:
    """Positive groups of one partition.

    ``synchronized``: the alive teammates of each row of the contrastive CSV, at the same moment.
    ``single_view``: each row's first teammate repeated, so views differ only in augmentation.
    ``manifest``: groups of a CSV written by ``scripts/make_pairs.py`` (pseudo-teams,
    time-shifted teammates, size-matched synchronized groups).
    """
    rows = [r for r in read_csv(path) if r["partition"] == partition]
    if positives == "manifest":
        groups = defaultdict(list)
        for r in sorted(rows, key=lambda r: (int(r["group_id"]), int(r["member_idx"]))):
            clip = (r["match_id"], int(r["round_num"]), r["agent_id"], float(r["start_seconds"]))
            groups[int(r["group_id"])].append(clip)
        return list(groups.values())
    if positives not in ("synchronized", "single_view"):
        raise ValueError(f"unknown positives: {positives}")
    groups = []
    for r in rows:
        agents = [r[f"teammate_{i}_id"] for i in range(int(r["num_alive_teammates"]))]
        if positives == "single_view":
            agents = agents[:1] * len(agents)
        groups.append(
            [(r["match_id"], int(r["round_num"]), a, float(r["start_seconds"])) for a in agents]
        )
    return groups


class GroupDataset(Dataset):
    """Item ``i`` is the list of preprocessed clips of positive group ``i``.

    Indexing with ``(i, n)`` loads only the first ``n`` clips of the group. Every clip gets its
    own random tube mask, so the views of a single-view group are independent augmentations.
    """

    def __init__(
        self,
        map_dir: str | Path,
        groups_csv: str,
        partition: str,
        positives: str,
        preprocess: Callable[[Tensor], Tensor],
    ) -> None:
        self.map_dir = Path(map_dir)
        self.offsets = load_offsets(self.map_dir)
        self.groups = read_groups(self.map_dir / "labels" / groups_csv, partition, positives)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, item: int | tuple[int, int]) -> list[Tensor]:
        index, size = item if isinstance(item, tuple) else (item, None)
        clips = []
        for match_id, round_num, agent_id, start in self.groups[index][:size]:
            offset = self.offsets[match_id][agent_id][f"round_{round_num}"]["offset_sec"]
            clip = load_clip(clip_path(self.map_dir, match_id, agent_id, round_num), start + offset)
            clips.append(self.preprocess(tube_mask(clip)))
        return clips


def collate(items: list[list[Tensor]]) -> dict[str, Tensor]:
    """Concatenate all clips of a batch; ``counts`` holds the size of each group in order."""
    return {
        "video": torch.stack([clip for clips in items for clip in clips]),
        "counts": torch.tensor([len(clips) for clips in items]),
    }


class VideoBudgetSampler(Sampler[list[tuple[int, int]]]):
    """Batches of exactly ``budget`` clips. The group that overflows a batch is truncated.

    Used by the large-batch regime, where the batch size counts videos. Epoch ``e`` shuffles with
    seed ``torch.initial_seed() + e``. Incomplete final batches are dropped.
    """

    def __init__(self, sizes: list[int], budget: int, shuffle: bool) -> None:
        self.sizes, self.budget, self.shuffle, self.epoch = sizes, budget, shuffle, 0

    def _batches(self, order: list[int]) -> Iterator[list[tuple[int, int]]]:
        batch, left = [], self.budget
        for i in order:
            take = min(self.sizes[i], left)
            batch.append((i, take))
            left -= take
            if left == 0:
                yield batch
                batch, left = [], self.budget

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        order = list(range(len(self.sizes)))
        if self.shuffle:
            generator = torch.Generator().manual_seed(torch.initial_seed() + self.epoch)
            self.epoch += 1
            order = torch.randperm(len(order), generator=generator).tolist()
        yield from self._batches(order)

    def __len__(self) -> int:
        return sum(1 for _ in self._batches(list(range(len(self.sizes)))))


def seed_worker(worker_id: int) -> None:
    """Seed a loader worker exactly as Lightning's ``seed_everything(seed, workers=True)`` does."""
    base = torch.initial_seed() - worker_id
    state, seeds = (base << 32) | (worker_id << 16), []
    for _ in range(3):
        state = (state * 6364136223846793005 + 1) & ((1 << 64) - 1)
        seeds.append(state)
    torch.manual_seed(seeds[0])
    random.seed((seeds[1] << 32) | seeds[2])


def make_loader(
    dataset: GroupDataset,
    batch_size: int,
    batch_unit: str,
    num_workers: int,
    persistent_workers: bool,
    shuffle: bool,
) -> DataLoader:
    """``batch_unit="groups"``: ``batch_size`` whole groups. ``"videos"``: ``batch_size`` clips."""
    kwargs = {
        "collate_fn": collate,
        "num_workers": num_workers,
        "worker_init_fn": seed_worker,
        "persistent_workers": persistent_workers and num_workers > 0,
        "pin_memory": torch.cuda.is_available(),
    }
    if batch_unit == "groups":
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True, **kwargs)
    sizes = [min(len(g), batch_size) for g in dataset.groups]
    return DataLoader(
        dataset, batch_sampler=VideoBudgetSampler(sizes, batch_size, shuffle), **kwargs
    )
