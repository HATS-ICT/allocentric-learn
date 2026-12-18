# Training

Stage 1 adapts a pretrained video encoder with Cross-Ego Contrastive Learning (CECL, Sec. 4.1).

```bash
python scripts/train.py configs/cecl.yaml [more.yaml ...] [key=value ...]
```

YAML files merge in order, then `key=value` overrides apply (OmegaConf dot-list). A run writes
three files to `out_dir`: the resolved `config.yaml`, `log.jsonl` with the training loss and
learning rate of every `train.log_every` updates and the validation loss of every epoch, and
`model.pt`, the model after the last update. `model.pt` holds
`{"config": CECLModel kwargs, "state_dict": weights}` and loads with
`allocentric.model.CECLModel.load`. Stage 2 reads it through `scripts/extract.py`
([evaluation](evaluation.md)).

## Inputs

Training reads `<data_root>/<map>/` as described in [data](data.md): `time_offset.json`,
`video_306x306_4fps/` and one positive-group CSV in `labels/`. Each row of a group CSV is one
synchronized group, the alive teammates (`teammate_<i>_id`, `num_alive_teammates`) of one side in
one 5 s window (`start_seconds`) of one round, tagged with its `partition`.

| CSV | Split | Used by |
|---|---|---|
| `contrastive.csv` | round split of the 33-task benchmark, 44 Mirage matches | Table 2 (Mirage, four encoders), Table 3 |
| `contrastive_matchheldout_v1.csv` | match-held-out split, 26/9/9 matches | Sec. 5.3, Sec. 6, Appendix L |

The pairing controls of Sec. 6 and Appendix L regroup the clips of the match-held-out CSV.
Before training them, build their group CSVs with `scripts/make_pairs.py`, which writes them next
to the input, deterministically for each seed:

```bash
python scripts/make_pairs.py data/mirage/labels/contrastive_matchheldout_v1.csv --seeds 1 2 3 4 5
```

The arm configs read these files from `<data_root>/mirage/labels/` through `data.groups`:

| File | Config | Positives |
|---|---|---|
| `pseudo_team_s<seed>.csv` | `configs/arms/pseudo_team.yaml` | pseudo-teams: the synchronized clips regrouped within strata of team side and 10 s round phase so that the members of a group come from different rounds and players |
| `time_shift_s<seed>.csv` | `configs/arms/time_shift.yaml` | time-shifted teammates: distinct players of the same match, round and team whose windows start at least 10 s apart, each within 20 s of another member |
| `size_matched_s<seed>.csv` | `configs/arms/size_matched.yaml` | size-matched synchronized groups: real-team groups cut into synchronized subgroups with the group sizes of `time_shift_s<seed>.csv` in every partition |

## Configurations of the paper

`configs/cecl.yaml` is the benchmark regime with synchronized teammates on the match-held-out
split. The other files override parts of it.

| Result | Positives | Seeds | Command |
|---|---|---|---|
| Tables 2-3, Mirage, four encoders | synchronized teammates, round split | 42 | `python scripts/train.py configs/cecl.yaml configs/round_split/<encoder>.yaml` with `<encoder>` one of `clip`, `siglip2`, `dinov2`, `vjepa2` |
| Table 4a, C | synchronized teammates | 3 | `python scripts/train.py configs/cecl.yaml seed=3` |
| Table 4a, S | single-view adaptation | 3 | `python scripts/train.py configs/cecl.yaml configs/arms/single_view.yaml seed=3` |
| Table 4a, H | pseudo-teams | 3 | `python scripts/train.py configs/cecl.yaml configs/arms/pseudo_team.yaml seed=3` |
| Tables 30-31, encoder seeds | C, S and H as above | 1-5 | the three commands above with `seed=<s>` |
| Table 31, T | time-shifted teammates | 1-5 | `python scripts/train.py configs/cecl.yaml configs/arms/time_shift.yaml seed=<s>` |
| Table 31, C-size | size-matched synchronized groups | 1-3 | `python scripts/train.py configs/cecl.yaml configs/arms/size_matched.yaml seed=<s>` |
| Table 4a, large-batch row | C, S and H | three seeds | append `configs/large_batch.yaml` to the C, S or H command |

Runs land in `runs/<arm>_s<seed>/`, `runs/large_batch/<arm>_s<seed>/` and
`runs/round_split/<encoder>/`. The scripts in [`reproduce/`](../reproduce/README.md) chain these
commands with feature extraction and probing.

## Settings

The settings follow Tables 14 and 15.

| Setting | Value | Key |
|---|---|---|
| Backbones | `openai/clip-vit-base-patch32`, `google/siglip2-base-patch16-224`, `facebook/dinov2-base`, `facebook/vjepa2-vitl-fpc16-256-ssv2` | `model.backbone` |
| Backbone adaptation | last three transformer blocks and the final norm; the V-JEPA2 attentive pooler is created at initialization and trained | `model.trainable_blocks` |
| Aggregation | image encoders average a per-frame feature over the 20 frames: the mean patch token (CLIP excludes its class token), and for DINOv2 the class token concatenated with the mean patch token (1,536 dimensions); V-JEPA2 pools the tokens of the clip with its attentive pooler | |
| Projector | Linear, GELU, Linear; 768-dimensional output | `model.proj_dim` |
| Loss | sigmoid CECL with learned scale and bias, initially 10 and -3 | `model.logit_*_init` |
| Clips | 20 frames at 4 fps from `start_seconds` plus the offset of the video; HUD regions blacked out (Fig. 9); three random tube masks of 15-35% of each side through all frames | |
| Loader batch, accumulation | SigLIP2 10 groups and 4 steps; CLIP 16 and 4; DINOv2 and V-JEPA2 4 and 10 | `data.batch_size`, `train.grad_accum` |
| Epochs, precision | 40; bfloat16 autocast on GPU | `train.epochs` |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01, PyTorch default betas and epsilon | `train.lr`, `train.weight_decay` |
| Schedule | linear warmup over 500 updates, then cosine decay to 0.1 of the learning rate, stepped once per update | `train.warmup_steps`, `train.min_lr_ratio` |
| Gradient clipping | global norm 1.0 | `train.clip_grad_norm` |

In the benchmark regime one loss covers the views of one loader batch, and gradients of
`train.grad_accum` consecutive batches are averaged before each update. An epoch of 1,718
SigLIP2 batches of the match-held-out split thus gives 430 updates. The last accumulation window
of an epoch may be shorter. The learning-rate schedule spans `ceil(batches / grad_accum)` updates
per epoch, or `train.max_steps` when set. The time-shifted and size-matched arms set
`train.max_steps=17200` to keep the number of updates of C.

The large-batch regime of Sec. 6 (`configs/large_batch.yaml`) computes one loss over 1,024
videos. Its loader batch counts clips (`data.batch_unit=videos`, 64 clips), and a group that
overflows a batch keeps only the clips that fit. Each of 16 microbatches is embedded without
gradients and cached. One loss over the cache gives the gradient with respect to the cached
embeddings, and every microbatch is then encoded again to carry that gradient into the encoder.
This regime gives about 2,600 updates in 40 epochs and used fused AdamW without gradient
clipping.

Validation computes the same loss on validation groups after every epoch for monitoring only
(`train.val_fraction` of the validation batches). Training always keeps the model after the last
update.

## Seeds and determinism

`seed` sets the Python, NumPy and PyTorch generators, and each loader worker is seeded from it,
so a seed fixes initialization, data order and augmentation (Appendix L). The random tube masks
also depend on the number of loader workers. The Table 4a runs at seed 3 and the S and H runs at
seeds 1 and 2 used 12 workers, the default. The remaining runs of Appendix L, which are C at seeds
1, 2, 4 and 5, S and H at seeds 4 and 5, and every T and C-size run, used 20 workers:

```bash
python scripts/train.py configs/cecl.yaml configs/arms/time_shift.yaml seed=1 data.num_workers=20
```

GPU kernels in bfloat16 are not bitwise deterministic, so two GPU runs with the same seed agree up
to floating-point noise.

## Checks

The Stage 1 unit tests cover the loss, the encoders and checkpoints, data loading, the pairing
controls and the optimization loop. They need no data or pretrained weights:

```bash
uv pip install -e ".[dev]"
pytest tests/test_loss.py tests/test_model.py tests/test_data.py tests/test_train.py
```

A CPU smoke run trains two updates on 12 groups from one training and one validation match.
Download and convert the two matches, write the subset CSV, and train:

```bash
A=1-559fc553-f0a8-4cd1-ba39-789cbc9a54b0-1-1
B=1-878a6f00-d364-4a4c-9364-e27d38cfb340-1-1
python scripts/download.py --map mirage --matches $A $B
python scripts/preprocess.py data/raw/mirage/video data/mirage/video_306x306_4fps
L=data/mirage/labels/contrastive_matchheldout_v1.csv
{ head -1 $L; grep $A $L | head -8; grep $B $L | head -4; } > data/mirage/labels/contrastive_smoke.csv
python scripts/train.py configs/cecl.yaml configs/smoke.yaml
```

The large-batch path runs on the same subset with
`configs/cecl.yaml configs/large_batch.yaml configs/smoke.yaml data.batch_size=6 train.grad_accum=1 train.microbatches_per_loss=2`.

On one GPU, the seed-3 synchronized run of Table 4a checks a full reproduction. Train it with the
12 workers of record, then read it with converged probes on the eight other-player location tasks:

```bash
python scripts/train.py configs/cecl.yaml seed=3
python scripts/extract.py checkpoints.synchronized_s3=runs/synchronized_s3/model.pt
python scripts/probe.py encoder=synchronized_s3 'tasks=[other_location]' 'families=[converged]'
```

`python reproduce/tables.py heldout 'columns.C=[synchronized_s3]'` prints its test macro-AUROC
over these tasks in the first row. Compare it with Table 30, seed 3.
