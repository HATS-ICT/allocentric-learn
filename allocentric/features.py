"""Feature cache: each observer window is encoded once per encoder and stored in npz shards.

A shard holds ``window_id`` and one ``h__<encoder>`` array of frame-averaged encoder outputs
(float16), the exact input of the linear probes. The projector output is never cached.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def save_shard(path: Path, window_ids: np.ndarray, features: dict[str, np.ndarray]) -> None:
    """Write one shard atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(
        tmp,
        window_id=window_ids.astype("U20"),
        encoders=np.array(sorted(features), dtype="U32"),
        **{f"h__{name}": h.astype(np.float16) for name, h in features.items()},
    )
    os.replace(tmp, path)


def load_shard(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with np.load(path) as z:
        return z["window_id"], {str(n): z[f"h__{n}"] for n in z["encoders"]}


def load_features(feature_dir: Path, encoder: str) -> tuple[dict[str, int], np.ndarray]:
    """Features of one encoder from all shards of ``feature_dir``, and a ``window_id`` index."""
    ids, blocks = [], []
    for shard in sorted(Path(feature_dir).glob("*shard*of*.npz")):
        with np.load(shard) as z:
            if f"h__{encoder}" in z.files:
                ids.append(z["window_id"])
                blocks.append(z[f"h__{encoder}"])
    if not ids:
        raise FileNotFoundError(f"no shard in {feature_dir} holds features of {encoder!r}")
    all_ids = np.concatenate(ids)
    index = {w: i for i, w in enumerate(all_ids.tolist())}
    if len(index) != len(all_ids):
        raise ValueError(f"duplicate window ids across shards of {feature_dir}")
    return index, np.concatenate(blocks)
