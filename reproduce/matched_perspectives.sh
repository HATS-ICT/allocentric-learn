#!/usr/bin/env bash
# Sec. 5.3 (matched perspectives), Table 4a matched rows: the region of the observer, of one
# teammate and of one enemy on identical windows with one 23-way output, and self speed.
# Uses the features of heldout_controls.sh; finished tasks are skipped.
set -euo pipefail
DATA=${DATA:-data}
for e in unadapted synchronized_s3 single_view_s3 pseudo_team_s3; do
  python scripts/probe.py data_root=$DATA encoder=$e 'tasks=[matched]'
done
python reproduce/tables.py heldout
