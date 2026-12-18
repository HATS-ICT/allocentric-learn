"""Convert raw X-EGO-CS recordings into the 306x306, 4 fps clips used for training and probing.

    python scripts/preprocess.py data/raw/mirage/video data/mirage/video_306x306_4fps --workers 8

Every raw round video (1280x720 H.264, about 30 fps) passes through three ffmpeg steps
(docs/data.md):

1. bilinear resize to 544x306 at the source frame rate,
2. frame-rate conversion to 4 fps,
3. square resize to 306x306 (the aspect ratio is not preserved).

Each step encodes H.264 with libx264 at CRF 18 and drops audio. The output tree mirrors the input
tree, ``<match_id>/<steamid>/round_<n>.mp4``. Existing outputs are skipped, so an interrupted run
resumes. Requires ``ffmpeg`` built with libx264 on the PATH.
"""

import argparse
import logging
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

log = logging.getLogger("preprocess")

X264 = ("-c:v", "libx264", "-crf", "18", "-an")
STEPS = (
    ("-vf", "scale=544:306:flags=bilinear", *X264, "-preset", "slow"),
    ("-r", "4", *X264, "-preset", "fast"),
    ("-vf", "scale=306:306,setsar=1", *X264, "-preset", "slow"),
)


def convert(src: Path, dst: Path, ffmpeg: str) -> None:
    """Run the three steps on one clip and move the result to ``dst`` atomically."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        cur = src
        for i, step in enumerate(STEPS):
            out = Path(tmp) / f"step{i}.mp4"
            cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(cur), *step, str(out)]
            subprocess.run(cmd, check=True, capture_output=True)
            cur = out
        os.replace(cur, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path, help="raw video root, <match_id>/<steamid>/round_<n>.mp4")
    parser.add_argument("dst", type=Path, help="output root, <data_root>/<map>/video_306x306_4fps")
    parser.add_argument("--workers", type=int, default=8, help="clips converted in parallel")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    jobs = [(p, args.dst / p.relative_to(args.src)) for p in sorted(args.src.rglob("round_*.mp4"))]
    todo = [(s, d) for s, d in jobs if not d.exists()]
    log.info("%d raw clips, %d to convert", len(jobs), len(todo))

    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(convert, s, d, ffmpeg): s for s, d in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except subprocess.CalledProcessError as err:
                failed += 1
                tail = err.stderr.decode(errors="replace").strip()[-300:]
                log.error("%s: %s", futures[fut], tail)
            if i % 100 == 0 or i == len(todo):
                log.info("%d/%d done", i, len(todo))
    if failed:
        raise SystemExit(f"{failed} clips failed")


if __name__ == "__main__":
    main()
