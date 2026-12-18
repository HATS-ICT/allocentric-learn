#!/usr/bin/env bash
# Sec. 6 Ablation (2), Table 4a large-batch row: the three adaptation arms trained with
# 1,024-video batches and about seven times fewer updates, encoder seeds 1-3, read out by
# converged probes on the eight other-player location tasks. Uses the unadapted features of
# heldout_controls.sh.
set -euo pipefail
DATA=${DATA:-data}
ARMS=(synchronized single_view pseudo_team)
# pseudo-team groups, $DATA/mirage/labels/pseudo_team_s<seed>.csv (configs/arms/pseudo_team.yaml)
python scripts/make_pairs.py $DATA/mirage/labels/contrastive_matchheldout_v1.csv --seeds 1 2 3
ckpts=()
for s in 1 2 3; do
  for arm in "${ARMS[@]}"; do
    extra=(); [[ $arm != synchronized ]] && extra=(configs/arms/$arm.yaml)
    python scripts/train.py configs/cecl.yaml "${extra[@]}" configs/large_batch.yaml seed=$s \
      data.root=$DATA
    ckpts+=(checkpoints.large_batch_${arm}_s$s=runs/large_batch/${arm}_s$s/model.pt)
  done
done
python scripts/extract.py data_root=$DATA "${ckpts[@]}"
for s in 1 2 3; do
  for arm in "${ARMS[@]}"; do
    python scripts/probe.py data_root=$DATA encoder=large_batch_${arm}_s$s \
      'tasks=[other_location]' 'families=[converged]'
  done
done
columns=('columns.B=[unadapted]')
for c in C:synchronized S:single_view H:pseudo_team; do
  e=large_batch_${c#*:}
  columns+=("columns.${c%%:*}=[${e}_s1,${e}_s2,${e}_s3]")
done
python reproduce/tables.py heldout "${columns[@]}"
