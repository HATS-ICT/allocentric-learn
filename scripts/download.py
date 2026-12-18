"""Download the CS2 benchmark files and the raw recordings they need from X-EGO-CS.

    python scripts/download.py --map mirage                    # match-held-out split, all rows
    python scripts/download.py --map mirage --partition test   # its 9 test matches only
    python scripts/download.py --map mirage --split round      # rows of the round split
    python scripts/download.py --map mirage --matches <match_id> ...
    python scripts/download.py --map mirage --no-video         # labels, splits and offsets only

The benchmark files (``labels/``, ``splits/``) land in ``<out>/<map>/`` and are checked against
``benchmark/SHA256SUMS``. ``time_offset.json`` collects the ``align/`` offsets of every match the
labels use, and ``metadata/`` holds the metadata of the selected matches. Raw round videos land in
``<out>/raw/<map>/video/<match_id>/<steamid>/round_<n>.mp4``. Only the player-rounds that the
chosen label rows reference are fetched. Convert them afterwards with ``scripts/preprocess.py``.
"""

import argparse
import csv
import hashlib
import json
import logging
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

log = logging.getLogger("download")

REPO = "wangyz1999/X-EGO-CS"
# Revision with the Mirage match metadata from which the labels were built (v1 layout).
METADATA_REVISION = "c0d92695363df39791f6b7b176fb50f9278f1489"
LABELS = {
    "matchheldout_v1": ("contrastive_matchheldout_v1.csv", "all_tasks_matchheldout_v1"),
    "round": ("contrastive.csv", "all_tasks"),
}
OBSERVER_COLUMNS = ("pov_steamid", *(f"teammate_{k}_id" for k in range(5)))
# Fields of each player in align/match=<id>/round=<n>/offsets.json kept in time_offset.json.
OFFSET_FIELDS = (
    "offset_sec",
    "video_fps",
    "start_timer",
    "transition_timer",
    "transition_frame",
    "transition_video_sec",
    "transition_game_sec",
)


def hub(fn, *args, **kwargs):
    """Call a Hub download function and wait out rate limits (HTTP 429). A retry skips the files
    that are already in the local cache."""
    for _ in range(30):
        try:
            return fn(*args, **kwargs)
        except HfHubHTTPError as e:
            if e.response is None or e.response.status_code != 429:
                raise
            reset = re.search(r"t=(\d+)", e.response.headers.get("RateLimit", ""))
            wait = int(reset.group(1)) + 1 if reset else 60
            log.info("rate limited by the Hub, retrying in %d s (see `hf auth login`)", wait)
            time.sleep(wait)
    raise SystemExit("still rate limited by the Hub after 30 retries")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_benchmark(map_name: str, out: Path, revision: str) -> Path:
    """Copy ``benchmark/<map>/`` into ``<out>/<map>/`` and verify every file's sha256."""
    patterns = [f"benchmark/{map_name}/*", "benchmark/SHA256SUMS"]
    root = hub(
        snapshot_download, REPO, repo_type="dataset", revision=revision, allow_patterns=patterns
    )
    snap = Path(root) / "benchmark"
    if not (snap / map_name).is_dir():
        raise SystemExit(f"benchmark/{map_name} is not in {REPO}@{revision}")
    for line in (snap / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if not rel.startswith(f"{map_name}/"):
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snap / rel, dst)
        if sha256(dst) != digest:
            raise SystemExit(f"sha256 mismatch: {rel}")
    log.info("benchmark files verified in %s", out / map_name)
    return out / map_name


def read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def needed_clips(map_dir: Path, split: str, partition: str | None, matches: set[str]) -> set:
    """(match_id, steamid, round) of every observer referenced by the chosen label rows."""
    groups_csv, tasks_dir = LABELS[split]
    labels = map_dir / "labels"
    files = [labels / groups_csv, *sorted((labels / tasks_dir).glob("*.csv"))]
    if split == "matchheldout_v1":
        files.append(labels / "matched_suite_matchheldout_v1.csv")
    clips = set()
    for path in files:
        for r in read_rows(path):
            if partition and r["partition"] != partition:
                continue
            if matches and r["match_id"] not in matches:
                continue
            for col in OBSERVER_COLUMNS:
                if r.get(col):
                    clips.add((r["match_id"], r[col], int(r["round_num"])))
    return clips


def fetch_offsets(map_dir: Path, revision: str) -> None:
    """Write ``time_offset.json``: ``offsets[match][steamid][f"round_{n}"]`` for every match of
    the labels, from the per-round ``align/`` files of X-EGO-CS."""
    labels = map_dir / "labels"
    matches = sorted({r["match_id"] for g, _ in LABELS.values() for r in read_rows(labels / g)})
    patterns = [f"align/match={m}/*" for m in matches]
    root = hub(
        snapshot_download, REPO, repo_type="dataset", revision=revision, allow_patterns=patterns
    )
    offsets = {}
    for m in matches:
        players: dict[str, dict] = {}
        for path in sorted(Path(root, "align", f"match={m}").glob("round=*/offsets.json")):
            record = json.loads(path.read_text())
            for steamid, v in record["players"].items():
                players.setdefault(steamid, {})[f"round_{record['round']}"] = {
                    k: v[k] for k in OFFSET_FIELDS
                }
        if not players:
            raise SystemExit(f"align/match={m} is not in {REPO}@{revision}")
        offsets[m] = {s: dict(sorted(r.items())) for s, r in sorted(players.items())}
    (map_dir / "time_offset.json").write_text(json.dumps(offsets, indent=2) + "\n")
    n = sum(len(r) for p in offsets.values() for r in p.values())
    log.info("time_offset.json: %d player-rounds of %d matches", n, len(offsets))


def fetch_metadata(map_dir: Path, match_ids: set[str], revision: str) -> None:
    rev = METADATA_REVISION if map_dir.name == "mirage" else revision
    (map_dir / "metadata").mkdir(exist_ok=True)
    for m in sorted(match_ids):
        src = hub(hf_hub_download, REPO, f"metadata/{m}.json", repo_type="dataset", revision=rev)
        shutil.copyfile(src, map_dir / "metadata" / f"{m}.json")


def fetch_videos(clips: set, raw_dir: Path, revision: str, workers: int) -> None:
    paths = [f"video/{m}/{s}/round_{r}.mp4" for m, s, r in sorted(clips)]
    log.info("fetching %d raw round videos into %s", len(paths), raw_dir)

    def get(path: str) -> None:
        hub(hf_hub_download, REPO, path, repo_type="dataset", revision=revision, local_dir=raw_dir)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(get, paths), 1):
            if i % 200 == 0 or i == len(paths):
                log.info("%d/%d videos", i, len(paths))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", default="mirage")
    parser.add_argument("--split", choices=sorted(LABELS), default="matchheldout_v1")
    parser.add_argument("--partition", choices=("train", "val", "test"), help="default: all three")
    parser.add_argument("--matches", nargs="+", help="restrict to these match ids")
    parser.add_argument("--no-video", action="store_true", help="skip the raw round videos")
    parser.add_argument("--out", type=Path, default=Path("data"), help="data root")
    parser.add_argument("--revision", default="main", help="X-EGO-CS revision")
    parser.add_argument("--workers", type=int, default=8, help="parallel video downloads")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)

    map_dir = fetch_benchmark(args.map, args.out, args.revision)
    fetch_offsets(map_dir, args.revision)
    clips = needed_clips(map_dir, args.split, args.partition, set(args.matches or ()))
    if not clips:
        raise SystemExit("no label rows match the selection")
    fetch_metadata(map_dir, {m for m, _, _ in clips}, args.revision)
    log.info("%d matches, %d player-rounds selected", len({m for m, _, _ in clips}), len(clips))
    if args.no_video:
        return
    raw_dir = args.out / "raw" / args.map
    fetch_videos(clips, raw_dir, args.revision, args.workers)
    dst = map_dir / "video_306x306_4fps"
    log.info("next: python scripts/preprocess.py %s %s", raw_dir / "video", dst)


if __name__ == "__main__":
    main()
