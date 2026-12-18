# Data

All Counter-Strike 2 data comes from the Hugging Face dataset
[X-EGO-CS](https://huggingface.co/datasets/wangyz1999/X-EGO-CS). Its `benchmark/` folder holds the
task labels and split definitions of the paper for Mirage, its `align/` folder the per-round
video alignment offsets, and its `video/` folder the raw first-person recordings (1280x720, about
30 fps). `benchmark/README.md` on the dataset documents every file and column.

## Layout

The code reads one data root per map:

```
<data_root>/<map>/
  time_offset.json                                   video offset per player-round, from align/
  labels/task_definitions.csv                        the 33 tasks of Table 1
  labels/all_tasks/<task>.csv                        round split
  labels/all_tasks_matchheldout_v1/<task>.csv        match-held-out split (26/9/9 matches)
  labels/contrastive.csv                             synchronized teammate groups, round split
  labels/contrastive_matchheldout_v1.csv             synchronized teammate groups, match-held-out
  labels/matched_suite_matchheldout_v1.csv           matched perspectives (Sec. 5.3)
  labels/{pseudo_team,time_shift,size_matched}_s<seed>.csv   pairing controls, scripts/make_pairs.py
  splits/eval_subsets/                               restricted subsets (Sec. 5.4, Appendix G)
  splits/matchheldout_v1/                            split record and sha256 manifests
  metadata/<match_id>.json                           rounds, kills and alive windows
  video_306x306_4fps/<match_id>/<steamid>/round_<n>.mp4
```

`scripts/download.py` fills every entry except the pairing controls and the converted videos.

## Download

`scripts/download.py` copies `benchmark/<map>/` into the data root, checks every file against
`benchmark/SHA256SUMS`, writes `time_offset.json` from the `align/` files of every match the
labels use, fetches the metadata of the selected matches and downloads only the raw
round videos that the selected label rows reference.

```bash
python scripts/download.py --map mirage                     # match-held-out split, all partitions
python scripts/download.py --map mirage --partition test    # its 9 test matches
python scripts/download.py --map mirage --split round       # rows of the round split
python scripts/download.py --map mirage --no-video          # labels, splits, offsets and metadata
```

The Hub rate-limits anonymous downloads, and `time_offset.json` alone takes about a thousand small
files. Log in once with `hf auth login` for a higher limit. The script waits out rate limits and
skips files that are already in the local cache, so an interrupted run can simply be restarted.

Raw videos land in `<out>/raw/<map>/video/`. The Mirage labels were built from the match metadata
at dataset revision `c0d92695363df39791f6b7b176fb50f9278f1489`, which the script pins.

## Preprocessing

The encoders read 306x306 clips at 4 fps (Appendix D). `scripts/preprocess.py` converts each raw
round video in three ffmpeg steps, each encoded with libx264 at CRF 18:

1. bilinear resize to 544x306 at the source frame rate,
2. frame-rate conversion to 4 fps (`-r 4`),
3. square resize to 306x306 (`scale=306:306,setsar=1`).

```bash
python scripts/preprocess.py data/raw/mirage/video data/mirage/video_306x306_4fps --workers 8
```

The script needs `ffmpeg` with libx264 on the `PATH`, skips clips that already exist and keeps
the `<match_id>/<steamid>/round_<n>.mp4` tree. Each raw video maps to exactly one processed clip.
The output has the frame count, resolution and frame rate of the clips used in the paper. Its
pixel values differ slightly from those clips because every step re-encodes the video.

## Pairing controls

The pseudo-team, time-shifted and size-matched arms of Sec. 6 and Appendix L train on group CSVs
that `scripts/make_pairs.py` builds from the synchronized groups of the match-held-out split,
deterministically for each seed. Run it once before training these arms:

```bash
python scripts/make_pairs.py data/mirage/labels/contrastive_matchheldout_v1.csv --seeds 1 2 3 4 5
```

It writes `data/mirage/labels/pseudo_team_s<seed>.csv`, `time_shift_s<seed>.csv` and
`size_matched_s<seed>.csv`, the files that `configs/arms/pseudo_team.yaml`, `time_shift.yaml` and
`size_matched.yaml` read ([training](training.md)).

## Alignment

A video frame of a player-round is at `game_sec + offset_sec`, with `offset_sec` from
`time_offset.json` (Appendix B). `scripts/download.py` copies each player's record of the
dataset's `align/match=<id>/round=<n>/offsets.json` into
`time_offset.json[<match_id>][<steamid>]["round_<n>"]`, with `offset_sec` and the round-timer
transition it was measured from (`video_fps`, `start_timer`, `transition_*`). The loaders read
`offset_sec`.
