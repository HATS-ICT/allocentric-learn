#!/usr/bin/env bash
# Sec. 5.1, Fig. 3: location scores of both arms at 0, 5, 10 and 20 s, from the probes of
# gain_cost.sh.
set -euo pipefail
python reproduce/tables.py horizons
