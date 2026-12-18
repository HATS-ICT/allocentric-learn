"""Masks, positive groups, batching, worker seeding and the pairing-control manifests."""

import csv
import importlib.util
import random
from collections import defaultdict
from pathlib import Path

import pytest
import torch

from allocentric import data

ROOT = Path(__file__).resolve().parents[1]


def test_hud_mask_at_recording_resolution():
    clip = data.hud_mask(torch.ones(2, 3, 720, 1280))
    expected = torch.ones(720, 1280)
    for x, y, w, h in data.HUD_BOXES:
        expected[y : y + h, x : x + w] = 0
    assert torch.equal(clip, expected.expand(2, 3, 720, 1280))


def test_hud_mask_scales_to_frame_size():
    clip = data.hud_mask(torch.ones(1, 3, 306, 306))
    assert clip[0, 0, :94, :51].eq(0).all()  # minimap, (214, 221) of 1280x720 scaled
    assert clip[0, 0, 94, 50] == 1 and clip[0, 0, 93, 51] == 1
    assert int(clip[0, 0].eq(0).sum()) == 30312  # same pixels as the legacy 306x306 mask


def test_tube_mask():
    random.seed(0)
    a = data.tube_mask(torch.ones(4, 3, 224, 224))
    random.seed(0)
    b = data.tube_mask(torch.ones(4, 3, 224, 224))
    assert torch.equal(a, b)
    assert all(torch.equal(a[0], frame) for frame in a)  # one mask through all frames
    masked = a[0, 0].eq(0).float().mean().item()
    assert 0.15**2 <= masked <= 3 * 0.35**2


def write_csv(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def contrastive_rows(rounds: int = 4, windows: int = 12) -> list[dict]:
    """Synthetic synchronized groups of six matches: two teams of five, windows every 5 s."""
    rows = []
    for m, partition in enumerate(["train"] * 4 + ["val", "test"]):
        for r in range(1, rounds + 1):
            for side in ("t", "ct"):
                for w in range(windows):
                    alive = 2 + (m + r + w) % 4
                    row = {
                        "idx": len(rows),
                        "partition": partition,
                        "match_id": f"m{m}",
                        "round_num": r,
                        "start_seconds": 5.0 * w,
                        "end_seconds": 5.0 * w + 5,
                        "pov_team_side": side,
                        "num_alive_teammates": alive,
                    }
                    for i in range(5):
                        row[f"teammate_{i}_id"] = f"{side}{(i + w) % 5}" if i < alive else ""
                    rows.append(row)
    return rows


def test_read_groups(tmp_path):
    path = write_csv(tmp_path / "groups.csv", contrastive_rows())
    sync = data.read_groups(path, "train", "synchronized")
    single = data.read_groups(path, "train", "single_view")
    assert len(sync) == len(single) == 4 * 4 * 2 * 12
    assert sync[0] == [("m0", 1, "t0", 0.0), ("m0", 1, "t1", 0.0), ("m0", 1, "t2", 0.0)]
    assert single[0] == [("m0", 1, "t0", 0.0)] * 3
    manifest = [
        {"group_id": g, "partition": "train", "member_idx": i, "match_id": "m", "round_num": 1}
        | {"agent_id": f"a{g}{i}", "start_seconds": 5.0 * i}
        for g, i in ((1, 1), (0, 0), (1, 0), (0, 1), (0, 2))
    ]
    groups = data.read_groups(write_csv(tmp_path / "m.csv", manifest), "train", "manifest")
    assert [[c[2] for c in g] for g in groups] == [["a00", "a01", "a02"], ["a10", "a11"]]
    with pytest.raises(ValueError):
        data.read_groups(path, "train", "mixed")


def test_collate():
    items = [[torch.zeros(4, 3, 8, 8)] * 3, [torch.ones(4, 3, 8, 8)] * 2]
    batch = data.collate(items)
    assert batch["video"].shape == (5, 4, 3, 8, 8)
    assert batch["counts"].tolist() == [3, 2]


def test_video_budget_sampler():
    sizes = [5, 3, 2, 4, 5, 1, 2, 5, 3, 4]
    sampler = data.VideoBudgetSampler(sizes, budget=6, shuffle=False)
    batches = list(sampler)
    assert batches[:2] == [[(0, 5), (1, 1)], [(2, 2), (3, 4)]]
    assert all(sum(n for _, n in b) == 6 for b in batches)
    assert len(sampler) == len(batches) == sum(sizes) // 6
    torch.manual_seed(5)
    shuffled = data.VideoBudgetSampler(sizes, budget=6, shuffle=True)
    first, second = list(shuffled), list(shuffled)
    assert first != second
    torch.manual_seed(5)
    assert list(data.VideoBudgetSampler(sizes, budget=6, shuffle=True)) == first


@pytest.mark.parametrize(
    "worker_id, initial_seed, value",  # reference values from Lightning 2.6 for global rank 0
    [(0, 1234, 0.15195886199343145), (3, 98765, 0.12928067014809141)],
)
def test_seed_worker_matches_lightning(worker_id, initial_seed, value):
    torch.manual_seed(initial_seed)
    data.seed_worker(worker_id)
    assert random.random() == value


def make_pairs():
    spec = importlib.util.spec_from_file_location("make_pairs", ROOT / "scripts" / "make_pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def by_group(members: list[dict]) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    for m in members:
        groups[m["group_id"]].append(m)
    return groups


def test_pseudo_teams():
    mp, rows = make_pairs(), contrastive_rows()
    clips = mp.explode(rows)
    members = mp.pseudo_teams(clips, seed=1)
    assert members == mp.pseudo_teams(clips, seed=1)
    assert members != mp.pseudo_teams(clips, seed=2)
    used = [(m["src_idx"], m["agent_id"]) for m in members]
    assert len(used) == len(set(used))
    train = [c for c in clips if c["partition"] == "train"]
    assert sum(m["partition"] == "train" for m in members) > 0.95 * len(train)
    for group in by_group(members).values():
        assert len(group) >= 2
        assert len({(m["match_id"], m["round_num"]) for m in group}) == len(group)
        assert len({m["agent_id"] for m in group}) == len(group)
        assert len({(m["partition"], m["pov_team_side"], m["phase_bin"]) for m in group}) == 1


def test_time_shifted_and_size_matched():
    mp, rows = make_pairs(), contrastive_rows()
    clips = mp.explode(rows)
    shifted = mp.time_shifted(clips, seed=1)
    assert shifted == mp.time_shifted(clips, seed=1)
    used = [(m["src_idx"], m["agent_id"]) for m in shifted]
    assert len(used) == len(set(used))
    for group in by_group(shifted).values():
        starts = [m["start_seconds"] for m in group]
        assert len(group) >= 2 and starts == sorted(starts)
        assert len({(m["match_id"], m["round_num"], m["pov_team_side"]) for m in group}) == 1
        assert len({m["agent_id"] for m in group}) == len(group)
        assert min(b - a for a, b in zip(starts, starts[1:])) >= mp.MIN_GAP
        assert all(min(abs(s - t) for t in starts if t != s) <= mp.MAX_GAP for s in starts)
    matched = mp.size_matched(rows, shifted, seed=1)
    for partition in mp.PARTITIONS:

        def sizes(members, partition=partition):
            groups = by_group([m for m in members if m["partition"] == partition])
            return sorted(len(g) for g in groups.values())

        assert sizes(matched) == sizes(shifted)
    for group in by_group(matched).values():
        assert len({m["src_idx"] for m in group}) == 1
        assert len({m["agent_id"] for m in group}) == len(group)
