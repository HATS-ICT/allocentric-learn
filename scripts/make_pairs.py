"""Build the positive groups of the pairing controls (Sec. 6, Appendix L).

    python scripts/make_pairs.py <data_root>/mirage/labels/contrastive_matchheldout_v1.csv \
        --seeds 1 2 3 4 5

For each seed this writes three group CSVs next to the input, which training reads with
``data.positives=manifest``:

* ``pseudo_team_s<seed>.csv``: the clips of synchronized teammates, each at most once, regrouped
  within (side, 10-second phase) strata so that members come from different rounds and players.
  Group sizes follow the synchronized groups of each stratum.
* ``time_shift_s<seed>.csv``: distinct teammates of the same match, round and team whose windows
  start at least 10 s apart, each within 20 s of another member. Each clip is used at most once.
* ``size_matched_s<seed>.csv``: synchronized teammates cut into subgroups with exactly the group
  sizes of ``time_shift_s<seed>.csv`` in every partition.

All three are deterministic given the seed and the input rows.
"""

import argparse
import csv
import heapq
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

PARTITIONS = ("train", "val", "test")
PHASE_SECONDS = 10.0
MIN_STRATUM_CLIPS = 200  # sparse late phases merge into one tail bin, chosen on train clips
MIN_GAP, MAX_GAP = 10.0, 20.0
COLUMNS = [
    "group_id",
    "partition",
    "member_idx",
    "src_idx",
    "match_id",
    "round_num",
    "agent_id",
    "start_seconds",
    "end_seconds",
    "pov_team_side",
    "phase_bin",
]
log = logging.getLogger("make_pairs")


def explode(rows: list[dict]) -> list[dict]:
    """One record per observer clip of the synchronized rows."""
    return [
        {
            "src_idx": int(r["idx"]),
            "partition": r["partition"],
            "match_id": r["match_id"],
            "round_num": int(r["round_num"]),
            "agent_id": r[f"teammate_{slot}_id"],
            "start_seconds": float(r["start_seconds"]),
            "end_seconds": float(r["end_seconds"]),
            "pov_team_side": r["pov_team_side"],
            "group_size": int(r["num_alive_teammates"]),
        }
        for r in rows
        for slot in range(int(r["num_alive_teammates"]))
    ]


def member(group_id: int, partition: str, index: int, clip: dict, phase: int) -> dict:
    keys = ("src_idx", "match_id", "round_num", "agent_id", "start_seconds", "end_seconds")
    return {
        "group_id": group_id,
        "partition": partition,
        "member_idx": index,
        **{k: clip[k] for k in keys},
        "pov_team_side": clip["pov_team_side"],
        "phase_bin": phase,
    }


def fill_stratum(clips: list[dict], sizes: list[int], rng: random.Random) -> list[list[dict]]:
    """Largest groups first, drawing from the (match, round) buckets with most clips left."""
    buckets = defaultdict(list)
    for clip in clips:
        buckets[(clip["match_id"], clip["round_num"])].append(clip)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    heap = [(-len(v), k) for k, v in buckets.items()]
    heapq.heapify(heap)
    groups = []
    for size in sorted(sizes, reverse=True):
        picked, held, agents = [], [], set()
        while len(picked) < size and heap:
            neg, key = heapq.heappop(heap)
            bucket = buckets[key]
            if not bucket:
                continue
            pos = next((i for i, c in enumerate(bucket) if c["agent_id"] not in agents), None)
            if pos is None:
                held.append((neg, key))
                continue
            clip = bucket.pop(pos)
            picked.append(clip)
            agents.add(clip["agent_id"])
            held.append((-len(bucket), key))
        for neg, key in held:
            if buckets[key]:
                heapq.heappush(heap, (neg, key))
        if len(picked) < size:  # too few distinct rounds left in this stratum
            for clip in picked:
                buckets[(clip["match_id"], clip["round_num"])].append(clip)
            break
        groups.append(picked)
    return groups


def pseudo_teams(clips: list[dict], seed: int) -> list[dict]:
    raw = Counter(
        int(c["start_seconds"] // PHASE_SECONDS) for c in clips if c["partition"] == "train"
    )
    tail, total = 0, 0
    for b in range(max(raw), -1, -1):
        total += raw.get(b, 0)
        if total >= MIN_STRATUM_CLIPS:
            tail = b
            break
    rng, out = random.Random(seed * 1_000_003 + 7), []
    for partition in PARTITIONS:
        strata = defaultdict(list)
        for c in clips:
            if c["partition"] == partition:
                phase = min(int(c["start_seconds"] // PHASE_SECONDS), tail)
                strata[(c["pov_team_side"], phase)].append(c)
        for (_, phase), members in sorted(strata.items()):
            sizes = list({c["src_idx"]: c["group_size"] for c in members}.values())
            for group in fill_stratum(members, sizes, rng):
                gid = out[-1]["group_id"] + 1 if out else 0
                out += [member(gid, partition, i, c, phase) for i, c in enumerate(group)]
    return out


def valid(group: list[dict], cand: dict) -> bool:
    gaps = [abs(cand["start_seconds"] - m["start_seconds"]) for m in group]
    distinct = all(cand["agent_id"] != m["agent_id"] for m in group)
    return distinct and min(gaps) >= MIN_GAP and any(g <= MAX_GAP for g in gaps)


def grow(group: list[dict], target: int, pool: dict[int, dict], rng: random.Random) -> list[dict]:
    while len(group) < target:
        cands = [c for c in pool.values() if valid(group, c)]
        if not cands:
            break
        pick = rng.choice(cands)
        group.append(pick)
        del pool[pick["clip_id"]]
    return group


def shift_stratum(clips: list[dict], rng: random.Random) -> list[list[dict]]:
    """Groups of one (partition, match, round, side) with the synchronized sizes as targets."""
    pool = {c["clip_id"]: c for c in clips}
    rows = sorted({c["src_idx"]: c["group_size"] for c in clips}.items())
    rng.shuffle(rows)
    groups = []
    for src_idx, size in rows:
        own = [c for c in pool.values() if c["src_idx"] == src_idx]
        if not own:
            continue
        anchor = rng.choice(own)
        del pool[anchor["clip_id"]]
        group = grow([anchor], size, pool, rng)
        if len(group) >= 2:
            groups.append(group)
        else:
            pool[anchor["clip_id"]] = anchor
    left = sorted(pool.values(), key=lambda c: (c["start_seconds"], c["agent_id"]))
    rng.shuffle(left)
    for c in left:  # leftover clips form further groups under the same rules
        if c["clip_id"] not in pool:
            continue
        del pool[c["clip_id"]]
        group = grow([c], 5, pool, rng)
        if len(group) >= 2:
            groups.append(group)
        else:
            pool[c["clip_id"]] = c
    return groups


def time_shifted(clips: list[dict], seed: int) -> list[dict]:
    rng, strata, out, gid = random.Random(seed * 1_000_003 + 11), defaultdict(list), [], 0
    for i, c in enumerate(clips):
        key = (c["partition"], c["match_id"], c["round_num"], c["pov_team_side"])
        strata[key].append({**c, "clip_id": i})
    for key in sorted(strata, key=str):
        for group in shift_stratum(strata[key], rng):
            group = sorted(group, key=lambda c: c["start_seconds"])
            phases = [int(c["start_seconds"] // PHASE_SECONDS) for c in group]
            out += [member(gid, key[0], i, c, p) for i, (c, p) in enumerate(zip(group, phases))]
            gid += 1
    return out


def size_matched(rows: list[dict], shifted: list[dict], seed: int) -> list[dict]:
    rng, out, gid = random.Random(seed * 1_000_003 + 17), [], 0
    for partition in PARTITIONS:
        left = Counter(
            Counter(m["group_id"] for m in shifted if m["partition"] == partition).values()
        )
        part = [r for r in rows if r["partition"] == partition]
        rng.shuffle(part)
        for r in part:
            if sum(left.values()) == 0:
                continue
            agents = [r[f"teammate_{i}_id"] for i in range(int(r["num_alive_teammates"]))]
            rng.shuffle(agents)
            clip = {
                "src_idx": int(r["idx"]),
                "match_id": r["match_id"],
                "round_num": int(r["round_num"]),
                "start_seconds": float(r["start_seconds"]),
                "end_seconds": float(r["end_seconds"]),
                "pov_team_side": r["pov_team_side"],
            }
            while len(agents) >= 2:
                fits = [k for k in sorted(left, reverse=True) if left[k] > 0 and k <= len(agents)]
                if not fits:
                    break
                k = fits[0]
                left[k] -= 1
                phase = int(clip["start_seconds"] // PHASE_SECONDS)
                out += [
                    member(gid, partition, i, {**clip, "agent_id": a}, phase)
                    for i, a in enumerate(agents[:k])
                ]
                gid += 1
                agents = agents[k:]
    return out


def write(path: Path, members: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(members)
    counts = Counter(m["partition"] for m in members)
    log.info(
        "%s: %d groups, clips per partition %s",
        path.name,
        len({m["group_id"] for m in members}),
        dict(counts),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("groups_csv", type=Path, help="synchronized groups (contrastive CSV)")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, help="output directory (default: next to the input)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with open(args.groups_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    clips, out = explode(rows), args.out or args.groups_csv.parent
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        write(out / f"pseudo_team_s{seed}.csv", pseudo_teams(clips, seed))
        shifted = time_shifted(clips, seed)
        write(out / f"time_shift_s{seed}.csv", shifted)
        write(out / f"size_matched_s{seed}.csv", size_matched(rows, shifted, seed))


if __name__ == "__main__":
    main()
