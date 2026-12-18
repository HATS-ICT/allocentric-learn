"""Fit linear probes on cached features.

    python scripts/probe.py encoder=synchronized_s3 [key=value ...]

Writes one ``<task>.json`` record (metrics and solver status) and one ``<task>.npz`` with the
validation and test scores of every probe, keyed by window and match, per task. Finished tasks
are skipped, so an interrupted run resumes. ``python -m analysis.bootstrap`` reads the ``npz``
files for the paired bootstrap of Appendix L.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from allocentric.features import load_features
from allocentric.probe import fit_task
from allocentric.tasks import expand, load_task

log = logging.getLogger("probe")
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def fit(cfg) -> None:
    torch.set_num_threads(cfg.threads)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    index, H = load_features(Path(cfg.features), cfg.encoder)
    log.info("%s: %d cached windows", cfg.encoder, len(index))
    for name in expand(list(cfg.tasks)):
        if (out / f"{name}.json").exists():
            continue
        task = load_task(Path(cfg.data_root), cfg.map, cfg.labels, name)
        rows = np.array([index.get(w, -1) for w in task.window_id])
        if (rows < 0).any():
            raise KeyError(f"{name}: {(rows < 0).sum()} rows have no cached features")
        record, exports = fit_task(task, H[rows].astype(np.float64), list(cfg.families), cfg.seed)
        record = {"encoder": cfg.encoder, **record}
        tmp = out / f"{name}.tmp.npz"
        np.savez_compressed(
            tmp, **{k: v.astype("U64") if v.dtype.kind in "OU" else v for k, v in exports.items()}
        )
        os.replace(tmp, out / f"{name}.npz")
        (out / f"{name}.json").write_text(json.dumps(record, indent=1))
        head = next(iter(record["probes"].values()))["test"]
        log.info("%-32s %s=%.4f (%.0fs)", name, *next(iter(head.items())), record["seconds"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = OmegaConf.merge(
        OmegaConf.load(CONFIGS / "probe.yaml"), OmegaConf.from_dotlist(sys.argv[1:])
    )
    fit(cfg)


if __name__ == "__main__":
    main()
