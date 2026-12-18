#!/usr/bin/env bash
# Sec. 5.2, Fig. 4 and Appendix F.1: threshold-free macro-AUROC of the 32 other-player location
# comparisons and of every same-seed probe pair, from the probes of gain_cost.sh.
set -euo pipefail
python reproduce/tables.py ranking
