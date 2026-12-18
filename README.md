# The Allocentric Shift

**Multi-Ego Contrastive Perceptual Alignment from Coordinated Behavior**

[![Paper on OpenReview](https://img.shields.io/badge/Paper-OpenReview-b31b1b.svg)](https://openreview.net/forum?id=i1SbXixzzz)
[![Project](https://img.shields.io/badge/Project-page-1f6feb.svg)](https://hats-ict.github.io/allocentric-shift/)
[![X-EGO-CS Dataset](https://img.shields.io/badge/X--EGO--CS-Dataset-ffcc00.svg)](https://huggingface.co/datasets/wangyz1999/X-EGO-CS)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

**TL;DR.** Aligning the synchronized first-person views of teammates makes one player's video
representation more predictive of where teammates and opponents are, at a cost to self-centric
prediction. We call this trade-off the
Allocentric Shift. We measure it with a 33-task benchmark on the X-EGO-CS Dataset, which contains
273 hours of synchronized Counter-Strike 2 gameplay from 101 matches.

<p align="center">
  <a href="https://hats-ict.github.io/projects/allocentric-shift/media/explainer.mp4">
    <img src="https://hats-ict.github.io/projects/allocentric-shift/media/explainer-poster.webp" width="600" alt="Two teammates’ first-person recordings and their positions on a shared map"><br>
    <strong>▶ Watch the explainer (3:33)</strong>
  </a>
</p>

## Method

Cross-Ego Contrastive Learning (CECL) treats the views of teammates recorded at the same moment as
positives and every other view in the batch as a negative, under a sigmoid contrastive loss
(Sec. 4.1). Stage 1 fine-tunes the last three blocks of a pretrained video encoder with this loss
through a small projector. Stage 2 freezes the encoder, discards the projector, and reads what one
player's view reveals about the player, teammates, opponents and game with linear probes (Sec. 4.2).

<p align="center"><img src="assets/overview.webp" width="100%" alt="Overview of Cross-Ego Contrastive Learning and the Allocentric Shift"></p>

## Quick start

The commands below train and evaluate CECL with SigLIP2 on Mirage for one encoder seed of the
match-held-out study (Table 4a). Training runs on one GPU. Training produces the checkpoints that
every result uses.

```bash
uv venv && source .venv/bin/activate
uv pip install -e .

# 1. Labels, splits, alignment offsets and raw recordings of the match-held-out split (docs/data.md)
python scripts/download.py --map mirage
# 2. Convert the recordings into 306x306, 4 fps clips
python scripts/preprocess.py data/raw/mirage/video data/mirage/video_306x306_4fps --workers 8
# 3. Group CSVs of the pairing controls, needed before training pseudo-teams, time-shifted or
#    size-matched arms: data/mirage/labels/{pseudo_team,time_shift,size_matched}_s<seed>.csv
python scripts/make_pairs.py data/mirage/labels/contrastive_matchheldout_v1.csv --seeds 1 2 3 4 5
# 4. Stage 1: CECL on synchronized teammates (docs/training.md)
python scripts/train.py configs/cecl.yaml seed=3
# 5. Frozen features of the adapted encoder and of the unadapted one (docs/evaluation.md)
python scripts/extract.py checkpoints.synchronized_s3=runs/synchronized_s3/model.pt
# 6. Stage 2: linear probes
python scripts/probe.py encoder=unadapted
python scripts/probe.py encoder=synchronized_s3
```

[`reproduce/`](reproduce/README.md) holds one recipe per paper experiment, which chains these steps
with the settings of that experiment and names the table or figure to compare with.

## Repository

| Path | Content |
|---|---|
| `allocentric/` | the package: CECL loss, encoders, model, data, training, tasks, probes, metrics, features |
| `configs/` | YAML configs for training (`cecl.yaml`, `large_batch.yaml`, `arms/`, `round_split/`) and probes |
| `scripts/` | command-line entry points: download, preprocess, pairing controls, train, extract, probe |
| `reproduce/` | one recipe per paper experiment (train, extract, probe) and a summary of the probe outputs |
| `analysis/` | teammate similarity, language probe and the paired bootstrap of Appendix L |
| `docs/` | [data](docs/data.md), [training](docs/training.md) and [evaluation](docs/evaluation.md) |
| `tests/` | unit tests (`pytest`) |

## Related

- X-Ego, the predecessor of this work: [paper](https://arxiv.org/abs/2510.19150) and
  [code](https://github.com/HATS-ICT/x-ego).
- [multi-ego-cs](https://github.com/wangyz1999/multi-ego-cs), the recording pipeline for the X-EGO-CS Dataset.
- The two-agent ViZDoom control experiment (Sec. 5.7) is in
  [X-Ego-DOOM](https://github.com/HATS-ICT/X-Ego-DOOM).

## Citation

```bibtex
@inproceedings{wang2027allocentric,
  title     = {The Allocentric Shift: Multi-Ego Contrastive Perceptual Alignment from Coordinated Behavior},
  author    = {Wang, Yunzhe and Hans, Soham and Ustun, Volkan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=i1SbXixzzz}
}
```

## License

The code is released under the [MIT License](LICENSE). The X-EGO-CS Dataset carries its own
license, given on its [dataset card](https://huggingface.co/datasets/wangyz1999/X-EGO-CS).
