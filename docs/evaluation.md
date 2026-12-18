# Evaluation

Stage 2 freezes an encoder, discards the projector and reads its output `h` with one linear probe
per task (Sec. 4.2). Evaluation runs in two resumable steps:

```bash
python scripts/extract.py checkpoints.synchronized_s3=runs/synchronized_s3/model.pt   # features
python scripts/probe.py encoder=synchronized_s3                                       # probes
```

Both read `configs/probe.yaml`, and any key can be overridden with `key=value`. The paired
bootstrap of Appendix L, `python -m analysis.bootstrap`, reads the probe outputs
(`analysis/README.md`). `reproduce/` chains these steps into one script per paper result
(`reproduce/README.md`).

Arms carry the names of the paper: `unadapted` (B), `synchronized` (C), `single_view` (S),
`pseudo_team` (H), `time_shift` (T) and `size_matched` (C-size), with `_s<seed>` for the encoder
seed of a trained arm.

## Tasks

`allocentric/tasks.py` holds the task registry.

| Group | Tasks | Use |
|---|---|---|
| `benchmark` | the 33 tasks of Table 1 and Appendix A: 12 Self, 7 Teammate, 5 Enemy, 9 Global | Tables 2-4 |
| `matched` | region of the observer, one teammate and one enemy at 0, 5 and 10 s on identical windows with one 23-way output, and self and teammate speed | Table 4a |
| `other_location` | teammate and enemy occupancy at 0, 5, 10 and 20 s | Table 4a, Appendix L |

Every row is one observer window of 5 s at 4 fps (20 frames). With window start `s` in
round-relative ticks at 64 ticks per second, the window covers `[s, s + 320]`, a nowcast targets
the window midpoint `s + 160` and an `h`-second forecast targets `s + 320 + 64h`. The label CSVs
carry these ticks (`prediction_tick_norm`). Forms are binary, multiclass (self location: one of
the map's callout regions; alive counts; round outcome), multi-label (occupied regions of
teammates or enemies) and regression (speed).

Labels are read from `<data_root>/<map>/labels/<labels>/<task>.csv` (`docs/data.md`). The
released labels cover Mirage. `labels=all_tasks_matchheldout_v1` is the match-held-out split with
26/9/9 matches (Sec. 5.3, Sec. 6, Table 4a, Appendix L). `labels=all_tasks` is the retained round
split audited in Appendix C, with 682/142/163 rounds, which defines the restricted subsets
(Sec. 5.4, Appendix G) and the teammate similarity set (Sec. 5.5, Appendix H). The original
Mirage split behind Tables 2-3 and Figs. 3-4 is not archived (Appendix C), so the round-split
scripts rerun their protocol on the retained split. The matched suite is one CSV,
`labels/matched_suite_matchheldout_v1.csv`, whose `matched_valid_*` columns mark the rows of each
horizon. Rows are keyed by `window_id`, the first 20 hex digits of the SHA-256 of
`match_id|round_num|pov_steamid|start_tick_norm|end_tick_norm`, so each window is encoded once
and joined to every task that uses it.

## Features

`scripts/extract.py` decodes every window of the task set once, passes it through every encoder
named in `checkpoints` and writes `<features>/shard<i>of<n>.npz`. A null checkpoint names the
unadapted `backbone`; any other value is a `model.pt` of `scripts/train.py`. Clips start at
`start_tick_norm / 64` seconds plus the per-video offset of `time_offset.json`, use the full HUD
mask and receive no augmentation. A shard holds

| Key | Content |
|---|---|
| `window_id` | `U20` window keys, sorted |
| `encoders` | encoder names |
| `h__<encoder>` | float16 encoder outputs `h`, frame-averaged for image encoders |

Encoders already present in a shard are skipped and new ones are added to it. `shard` and
`num_shards` split the windows for parallel jobs.

## Probes

`scripts/probe.py` fits each task of `tasks` on the features of one `encoder` and writes
`<out>/<task>.json` (metrics and solver status) and `<out>/<task>.npz` (`window_id`, `match_id`,
`partition`, `y`, and the validation and test logits of each probe). Finished tasks are skipped.
Two probe families share the rows:

* `historical`: the 20-epoch probe of the benchmark (Appendix D), an `nn.Linear` on raw features
  with AdamW at 4e-4, no weight decay, batch 16 with 2 accumulation steps and seed `seed`. It is
  read out at the epoch of minimum validation loss (`historical_best`, Tables 2-3 and Fig. 3-4)
  and after epoch 20 (`historical_last`, Appendix G).
* `converged`: features standardized with training statistics, then exact ridge regression with
  an unpenalized intercept for speed, or full-batch float64 L-BFGS logistic or softmax regression
  for classification. The L2 strength is selected on validation loss over `1e-6 ... 1e6` (ridge)
  or `1e-6 ... 1e2` (logistic), with up to two grid extensions at an edge optimum. Outputs absent
  from the training labels are pinned to a constant logit. Table 4a and Appendix L use this
  family.

## Metrics

`allocentric/metrics.py` computes the test metrics of Appendix E from the saved logits.

| Form | Metrics | Primary |
|---|---|---|
| Binary | `acc`, `f1_at_0.5`, `auroc`, `ap` | accuracy |
| Multiclass | `top1`, `macro_recall`, `macro_recall_top3`, `macro_f1`, `macro_ovr_auroc` | class-macro recall |
| Multi-label | `f1_macro_at_0.5_all_labels`, `exact_match`, `hamming_acc`, `macro_auroc`, `macro_ap` | macro-F1 at 0.5 |
| Regression | `r2`, `mse`, `mae` | R² |

Class-macro recall averages over the classes present in the evaluated rows. Multi-label macro-F1
averages over all region labels with an empty label scoring 0, and macro-AUROC and macro-AP
average over the labels with both outcomes among the test rows. AUROC uses midranks and AP the
precision at each distinct score, which equal the scikit-learn definitions with ties. The matched
suite reports one-vs-rest macro-AUROC (`macro_ovr_auroc`).

## Paired bootstrap

`python -m analysis.bootstrap pack` collects the converged test scores of the eight other-player
location tasks from the `<task>.npz` files of every arm, and `run` reports the contrasts of
Appendix L: 10,000 resamples of the 9 test matches and the shared encoder seeds, 95% percentile
intervals, per-seed, per-match and per-task differences, and a Wilcoxon signed-rank test over
matches. `analysis/README.md` gives both commands.

## Restricted evaluation

`reproduce/tables.py restrictions` rescores the saved test logits of the SigLIP2 and V-JEPA2
probes on Mirage on the subsets of Appendix G, read from
`<data_root>/mirage/splits/eval_subsets/mirage-<task>-<subset>.csv` and joined on `idx`:

| Subset | Tasks | Retained test rows | Metric |
|---|---|---|---|
| `bomb` | bomb planted | plant before the window, or no plant by the target time and none inside the window | accuracy |
| `alive` | teammate and enemy alive count | an earlier death and no death inside the window | macro recall over present classes |
| `moved` | enemy location at 5 and 10 s, teammate location at 10 s | occupied regions at the target time disjoint from those at the end of the window | macro-F1 over all labels |

Probe runs are averaged within an arm before the CECL-minus-baseline difference is taken.
