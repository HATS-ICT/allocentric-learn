#!/usr/bin/env bash
# Sec. 5.3 and Sec. 6 Ablation (1), Table 4a: SigLIP2 on the match-held-out split of Mirage
# (26/9/9 matches) with synchronized teammates (C), single-view adaptation (S) and pseudo-teams
# (H) at encoder seed 3, against the unadapted encoder (B). Converged and 20-epoch probes on the
# 33 tasks and the matched suite.
set -euo pipefail
DATA=${DATA:-data}
python scripts/train.py configs/cecl.yaml seed=3 data.root=$DATA
# pseudo-team groups, $DATA/mirage/labels/pseudo_team_s3.csv (configs/arms/pseudo_team.yaml)
python scripts/make_pairs.py $DATA/mirage/labels/contrastive_matchheldout_v1.csv --seeds 3
python scripts/train.py configs/cecl.yaml configs/arms/single_view.yaml seed=3 data.root=$DATA
python scripts/train.py configs/cecl.yaml configs/arms/pseudo_team.yaml seed=3 data.root=$DATA
python scripts/extract.py data_root=$DATA \
  checkpoints.synchronized_s3=runs/synchronized_s3/model.pt \
  checkpoints.single_view_s3=runs/single_view_s3/model.pt \
  checkpoints.pseudo_team_s3=runs/pseudo_team_s3/model.pt
for e in unadapted synchronized_s3 single_view_s3 pseudo_team_s3; do
  python scripts/probe.py data_root=$DATA encoder=$e
done
python reproduce/tables.py heldout
