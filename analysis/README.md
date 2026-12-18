# Paper analyses

This package holds the analyses of the paper that run on trained models and probe outputs beyond
the probe metrics themselves. Install the extra dependencies with `uv sync --extra analysis` and
run every command from the repository root. `prompts/` holds the method inputs of the language
probe: the 250 phrases (`semantic_vocabulary.csv`) and the 43 singleton templates
(`semantic_templates.csv`) of Appendix J.

## Paired bootstrap of Appendix L

`analysis.bootstrap` resamples the nine held-out test matches and the shared encoder seeds,
10,000 times, and reports the mean difference of two arms in other-player macro-AUROC and
macro-AP with its 95% percentile interval, per-seed, per-match and per-task differences, and a
Wilcoxon signed-rank test over matches.

`pack` builds a rank file from the probe outputs of `scripts/probe.py` (one `<task>.npz` per task
with the test scores of the converged probe). A `{seed}` placeholder in a directory is matched
against the existing directories, one per encoder seed. `run` computes the contrasts:

```bash
P=outputs/probes/mirage_all_tasks_matchheldout_v1
python -m analysis.bootstrap pack --out outputs/reports/heldout_location_ranks.npz \
    --arm unadapted=$P/unadapted --arm single_view=$P/single_view_s{seed} \
    --arm pseudo_team=$P/pseudo_team_s{seed} --arm synchronized=$P/synchronized_s{seed} \
    --arm time_shift=$P/time_shift_s{seed} --arm size_matched=$P/size_matched_s{seed}
python -m analysis.bootstrap run --scores outputs/reports/heldout_location_ranks.npz \
    --contrast pseudo_team:single_view --contrast synchronized:pseudo_team \
    --contrast time_shift:pseudo_team --contrast synchronized:time_shift \
    --contrast size_matched:time_shift --contrast synchronized:size_matched \
    --contrast size_matched:pseudo_team --out outputs/reports/appendix_l_all_seeds.json
python -m analysis.bootstrap run --scores outputs/reports/heldout_location_ranks.npz \
    --seeds 1 2 3 --contrast synchronized:pseudo_team \
    --out outputs/reports/appendix_l_seeds_1_3.json
```

The arms are `unadapted` (B), `single_view` (S), `pseudo_team` (H), `synchronized` (C),
`time_shift` (T) and `size_matched` (C-size). The random streams of each contrast are keyed by
the two arm names and the metric. Compare the reports with Tables 30-31 and the text of
Appendix L. Each contrast takes about two minutes with 16 workers.

## Teammate similarity (Sec. 5.5, Fig. 6, Appendix H)

`analysis.teammate_similarity` builds one clip per alive teammate of every test row of the round
split on Mirage (16,314 clips from 163 rounds of 44 matches), encodes the clips, and runs three
analyses on the frozen features. Each analysis writes one section of the output JSON.

```bash
python -m analysis.teammate_similarity clips --labels <data_root>/mirage/labels/contrastive.csv \
    --trajectories <trajectory_dir> --out ts/clips.csv
python -m analysis.teammate_similarity extract --clips ts/clips.csv --map-dir <data_root>/mirage \
    --encoder unadapted --encoder cecl=<model.pt> --out-dir ts/features
python -m analysis.teammate_similarity distance-time --clips ts/clips.csv --features ts/features \
    --encoders unadapted cecl --out ts/teammate_similarity.json
python -m analysis.teammate_similarity structure --clips ts/clips.csv --features ts/features \
    --encoders unadapted cecl --contrast cecl:unadapted --out ts/teammate_similarity.json
python -m analysis.teammate_similarity probes --clips ts/clips.csv --features ts/features \
    --encoders unadapted cecl --out ts/teammate_similarity.json
```

- `distance-time` corresponds to Fig. 6: pair AUROC by distance decile and, for teammates more
  than 1,500 units apart, by time offset (0 to 42 s).
- `structure` gives the per-query AUROC by distance stratum and the agreement among the ten
  nearest neighbors from other rounds (own region, teammate occupancy, side) of Appendix H.
- `probes` gives the grouped ridge probes of Appendix H (teammate occupancy, own region, own
  speed).

`clips` needs per-tick positions and callout places. They are the `trajectory/` tree of X-EGO-CS
v1, which remains available at dataset revision `4334ba2d6b69aaa2028d876d2bc27fb211cd2ec7`; the
`state_action` files of v2 carry positions without callout places.

```bash
hf download wangyz1999/X-EGO-CS --repo-type dataset \
    --revision 4334ba2d6b69aaa2028d876d2bc27fb211cd2ec7 --include "trajectory/*" --local-dir v1
```

and pass `--trajectories v1/trajectory`.

Fig. 6 uses the SigLIP2 Mirage encoder of the supporting setting (last three blocks and one
temporal block, round split) and its unadapted counterpart with a randomly initialized
frozen temporal block. The released encoders average frame
features, so `extract` gives the frame-averaged variant that Appendix H also reports. A SigLIP2
model trained with `configs/round_split/siglip2.yaml` never sees the 163 test rounds.

## Language probe (Sec. 5.6, Table 5, Fig. 7, Appendix J)

`analysis.language_probe rank` scores the 250 phrases under the 43 templates against 100 test
clips of one map, sampled with seed 42 from the test rows of the round split, for the pretrained
SigLIP2 vision encoder and for the vision encoder of a SigLIP2 CECL model. `residualize` removes
the change explained by each phrase's initial rank (a quadratic fit per map-template pair) and
tests each group against 2,000 draws within five baseline-rank strata.

```bash
python -m analysis.language_probe rank --map-dir <data_root>/mirage \
    --checkpoint runs/round_split/siglip2/model.pt --out lp/ranks_mirage.csv
python -m analysis.language_probe residualize --ranks lp/ranks_mirage.csv \
    --out lp/semantic_residuals.csv
```

The paper used the per-map SigLIP2 checkpoints of the supporting setting on Dust2, Inferno and
Mirage. The probe reads only the vision transformer, so a SigLIP2 model of the released code
trained on the round split takes their place. The released labels cover Mirage, which gives the
43 Mirage map-template pairs of Table 5 and Fig. 7.
