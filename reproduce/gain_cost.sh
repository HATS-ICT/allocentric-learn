#!/usr/bin/env bash
# Sec. 5.1, Table 2 (Mirage, four encoders) and Table 3: CECL with synchronized teammates on the
# round split of Mirage for CLIP, SigLIP2, DINOv2 and V-JEPA2, read out by 20-epoch probes with
# probe seeds 1, 2, 3 and 42. The probes also feed horizons.sh, ranking.sh and shortcut_tests.sh.
set -euo pipefail
DATA=${DATA:-data}
for b in clip siglip2 dinov2 vjepa2; do
  python scripts/train.py configs/cecl.yaml configs/round_split/$b.yaml data.root=$DATA
  python scripts/extract.py data_root=$DATA labels=all_tasks 'tasks=[benchmark]' backbone=$b \
    features=outputs/features/mirage_all_tasks/$b \
    checkpoints.synchronized=runs/round_split/$b/model.pt
  for arm in unadapted synchronized; do
    for s in 1 2 3 42; do
      python scripts/probe.py data_root=$DATA labels=all_tasks 'tasks=[benchmark]' \
        features=outputs/features/mirage_all_tasks/$b encoder=$arm 'families=[historical]' \
        seed=$s out=outputs/probes/mirage_all_tasks/$b/$arm/seed$s
    done
  done
done
python reproduce/tables.py gain_cost
