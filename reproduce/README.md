# Reproducing the paper

Each script reruns the experiment behind one result of the paper: training, feature extraction
and probes, followed by a summary of the probe outputs. Run them from the repository root with
`DATA` set to the data root of `docs/data.md` (default `data`). Training uses a GPU, feature
extraction uses one when available, and probes and summaries run on CPU. Every step skips
finished outputs, so an interrupted script can be restarted. `docs/evaluation.md` describes the
probes, metrics and file formats, and `analysis/README.md` the analyses beyond the probes.

| Experiment | Command | Compare with |
|---|---|---|
| Gain-cost profile across encoders (Sec. 5.1) | `bash reproduce/gain_cost.sh` | Table 2 (Mirage, four encoders), Table 3 |
| Location scores across horizons (Sec. 5.1) | `bash reproduce/horizons.sh` | Fig. 3 |
| Threshold robustness (Sec. 5.2) | `bash reproduce/ranking.sh` | Fig. 4, Table 22 |
| Held-out replication (Sec. 5.3), Ablation (1) (Sec. 6) | `bash reproduce/heldout_controls.sh` | Table 4a |
| Matched perspectives (Sec. 5.3) | `bash reproduce/matched_perspectives.sh` | Table 4a, matched rows |
| Shortcut tests (Sec. 5.4) | `bash reproduce/shortcut_tests.sh` | Table 4b, Appendix G |
| Ablation (2), large batches (Sec. 6) | `bash reproduce/regime_ablation.sh` | Table 4a, large-batch row |
| Encoder seeds and time-shifted teammates (Appendix L) | `bash reproduce/appendix_l_seeds_timeshift.sh` | Tables 30-31 |

`horizons.sh` and `ranking.sh` read the probes of `gain_cost.sh`. `matched_perspectives.sh`,
`regime_ablation.sh` and `appendix_l_seeds_timeshift.sh` reuse the unadapted features of
`heldout_controls.sh`. `shortcut_tests.sh` reads the SigLIP2 and V-JEPA2 probes of `gain_cost.sh`.
`python reproduce/tables.py <table>` prints each summary from the probe outputs in the units of
the paper table, and `appendix_l_seeds_timeshift.sh` ends with `python -m analysis.bootstrap`.

## Data coverage

The released labels cover Mirage (`docs/data.md`).

* The match-held-out split supports Table 4a, Sec. 6 and Appendix L as run in the paper.
* The round split is the retained Mirage manifest audited in Appendix C. It defines the
  restricted subsets of Table 4b and the clips of Sec. 5.5. The original Mirage split behind
  Tables 2-3 and Figs. 3-4 is not archived (Appendix C). `gain_cost.sh`, `horizons.sh` and
  `ranking.sh` therefore rerun their protocol on the retained split, so compare the direction
  and size of their effects with the paper.
* Dust2 and Inferno labels are not part of the current release, so the map replication of
  Sec. 5.1 (Table 2 per-map columns, Appendix I) and the Dust2 and Inferno pairs of Table 4b are
  outside these scripts.

## Notes

* The arms are `unadapted` (B), `synchronized` (C), `single_view` (S), `pseudo_team` (H),
  `time_shift` (T) and `size_matched` (C-size).
* Table 4a reports no H value for the matched teammate, matched enemy and self speed rows.
  `heldout_controls.sh` fits these tasks for every arm.
* The paper's location records have three or four probe seeds per comparison. A complete run of
  `gain_cost.sh` has four, which gives 128 same-seed pairs.
* The restrictions of Table 4b come from the supporting configuration of Table 13, which adds a
  trainable temporal block to the image encoder, and include a DINOv3 pair on Mirage.
  `shortcut_tests.sh` uses the frame-averaged SigLIP2 and V-JEPA2 encoders of the benchmark on the
  same tasks, subsets and probe seeds.
