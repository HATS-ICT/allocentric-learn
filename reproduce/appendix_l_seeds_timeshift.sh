#!/usr/bin/env bash
# Appendix L, Tables 30 and 31: five encoder seeds of synchronized teammates (C), single-view
# adaptation (S), pseudo-teams (H) and time-shifted teammates (T), three seeds of size-matched
# synchronized groups (C-size), converged probes on the eight other-player location tasks, and
# paired bootstrap intervals over encoder seeds and the 9 test matches (analysis/README.md).
# Uses the unadapted features of heldout_controls.sh.
set -euo pipefail
DATA=${DATA:-data}
P=outputs/probes/mirage_all_tasks_matchheldout_v1
ARMS=(synchronized single_view pseudo_team time_shift size_matched)
# group CSVs of the pairing controls read by configs/arms/<arm>.yaml:
# $DATA/mirage/labels/{pseudo_team,time_shift,size_matched}_s<seed>.csv
python scripts/make_pairs.py $DATA/mirage/labels/contrastive_matchheldout_v1.csv --seeds 1 2 3 4 5
encoders=()
for s in 1 2 3 4 5; do
  for arm in "${ARMS[@]}"; do
    [[ $arm == size_matched && $s -gt 3 ]] && continue
    extra=(); [[ $arm != synchronized ]] && extra=(configs/arms/$arm.yaml)
    python scripts/train.py configs/cecl.yaml "${extra[@]}" seed=$s data.root=$DATA
    encoders+=(${arm}_s$s)
  done
done
python scripts/extract.py data_root=$DATA \
  $(for e in "${encoders[@]}"; do echo checkpoints.$e=runs/$e/model.pt; done)
for e in "${encoders[@]}"; do
  python scripts/probe.py data_root=$DATA encoder=$e 'tasks=[other_location]' \
    'families=[converged]'
done

mkdir -p outputs/reports
python -m analysis.bootstrap pack --out outputs/reports/heldout_location_ranks.npz \
  --arm unadapted=$P/unadapted $(for a in "${ARMS[@]}"; do echo --arm $a=$P/${a}_s{seed}; done)
contrasts=()
for c in pseudo_team:single_view synchronized:pseudo_team time_shift:pseudo_team \
    synchronized:time_shift size_matched:time_shift synchronized:size_matched \
    size_matched:pseudo_team; do
  contrasts+=(--contrast $c)
done
python -m analysis.bootstrap run --scores outputs/reports/heldout_location_ranks.npz \
  "${contrasts[@]}" --out outputs/reports/appendix_l_all_seeds.json
python -m analysis.bootstrap run --scores outputs/reports/heldout_location_ranks.npz \
  --seeds 1 2 3 --contrast synchronized:pseudo_team --out outputs/reports/appendix_l_seeds_1_3.json
