#!/usr/bin/env bash
# Sec. 5.4, Table 4b and Appendix G: the CECL gain on test rows of the round split whose target
# the window cannot reveal (bomb planted outside the window, alive counts without an in-window
# death, forecasts into disjoint regions). Rescores the last-epoch 20-epoch probes of SigLIP2 and
# V-JEPA2 on Mirage from gain_cost.sh.
set -euo pipefail
DATA=${DATA:-data}
python reproduce/tables.py restrictions data_root=$DATA
