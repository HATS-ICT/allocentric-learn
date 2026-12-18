"""Task registry and label loading for the 33-task benchmark and the matched perspective suite.

Each task row is one observer window (five seconds at 4 fps) with a target about the observer
(Self), its allies (Teammate), its opponents (Enemy) or the game (Global). Rows are keyed by a
``window_id``, so a window is encoded once and joined back to every task that uses it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

# Callout vocabulary; location label ``label_j`` (or class ``j``) is place ``j``.
PLACES = {
    "mirage": """
    Apartments BackAlley BombsiteA BombsiteB CTSpawn Catwalk Connector House Jungle Ladder Middle
    PalaceAlley PalaceInterior Scaffolding Shop SideAlley SnipersNest Stairs TRamp TSpawn TopofMid
    Truck Underpass
""".split()
}
CLASSES = {"teammate_aliveCount": 5, "enemy_aliveCount": 6, "global_roundOutcome": 5}

# Appendix A: 12 Self, 7 Teammate, 5 Enemy and 9 Global tasks.
BENCHMARK = tuple(
    """
    self_location_0s self_location_5s self_location_10s self_location_20s
    self_kill_5s self_kill_10s self_kill_20s self_death_5s self_death_10s self_death_20s
    self_inCombat self_speed
    teammate_location_0s teammate_location_5s teammate_location_10s teammate_location_20s
    teammate_inCombat teammate_aliveCount teammate_speed
    enemy_location_0s enemy_location_5s enemy_location_10s enemy_location_20s enemy_aliveCount
    global_anyKill_5s global_anyKill_10s global_anyKill_20s global_bombPlanted global_bombSite
    global_willPlant global_postPlantOutcome global_roundWinner global_roundOutcome
""".split()
)
# Sec. 5.3: region of the observer, one teammate and one enemy, and speed, on identical windows.
MATCHED = (
    *(f"{p}_region_{h}s__matched" for p in ("self", "teammate", "enemy") for h in (0, 5, 10)),
    "self_speed_0s__matched",
    "teammate_speed_0s__matched",
)
OTHER_LOCATION = tuple(f"{w}_location_{h}s" for w in ("teammate", "enemy") for h in (0, 5, 10, 20))
GROUPS = {
    "benchmark": BENCHMARK,
    "matched": MATCHED,
    "other_location": OTHER_LOCATION,
}


@dataclass
class Task:
    name: str
    form: str  # binary_cls | multi_cls | multi_label_cls | regression
    k: int  # probe outputs
    window_id: np.ndarray
    match_id: np.ndarray
    partition: np.ndarray
    y: np.ndarray


def form_of(name: str) -> str:
    base = name.removesuffix("__matched")
    if base.endswith(("_speed", "_speed_0s")):
        return "regression"
    if base.startswith("self_location") or "_region_" in base or base in CLASSES:
        return "multi_cls"
    return "multi_label_cls" if "_location_" in base else "binary_cls"


def expand(names: list[str]) -> list[str]:
    """Resolve group names (``benchmark``, ``matched``, ...) into task names."""
    return [t for n in names for t in GROUPS.get(n, (n,))]


def window_id(match_id: str, round_num: int, observer: str, start_tick: int, end_tick: int) -> str:
    """Stable key of one observer clip, from round-relative ticks."""
    payload = f"{match_id}|{int(round_num)}|{observer}|{int(start_tick)}|{int(end_tick)}"
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _window_ids(df: pl.DataFrame) -> np.ndarray:
    rows = df.select("match_id", "round_num", "pov_steamid", "start_tick_norm", "end_tick_norm")
    return np.array([window_id(m, r, str(int(p)), s, e) for m, r, p, s, e in rows.iter_rows()])


def label_path(data_root: Path, map_name: str, labels: str, name: str) -> Path:
    """``<data_root>/<map>/labels/<labels>/<task>.csv``; the matched suite is one CSV per split."""
    root = Path(data_root) / map_name / "labels"
    if name.endswith("__matched"):
        return root / f"matched_suite_{labels.removeprefix('all_tasks_')}.csv"
    return root / labels / f"{name}.csv"


def load_task(data_root: Path, map_name: str, labels: str, name: str) -> Task:
    form = form_of(name)
    df = pl.read_csv(label_path(data_root, map_name, labels, name))
    if name.endswith("__matched"):
        column = name.removesuffix("__matched")
        valid = "matched_valid_" + ("speed" if form == "regression" else column.rsplit("_", 1)[1])
        df = df.filter(pl.col(valid) & pl.col(column).is_not_null())
        y, ids = df[column].to_numpy().astype(np.float64), df["window_id"].to_numpy()
    else:
        cols = [c for c in df.columns if c == "label" or c.startswith("label_")]
        y = df.select(sorted(cols, key=lambda c: int(c[6:] or 0))).to_numpy().astype(np.float64)
        y, ids = (y[:, 0] if y.shape[1] == 1 else y), _window_ids(df)
    k = {"binary_cls": 1, "multi_cls": CLASSES.get(name, len(PLACES[map_name]))}.get(
        form, y.shape[1] if y.ndim == 2 else 1
    )
    return Task(name, form, k, ids, df["match_id"].to_numpy(), df["partition"].to_numpy(), y)


def windows(data_root: Path, map_name: str, labels: str, names: list[str]) -> pl.DataFrame:
    """Union of the observer windows used by ``names``, one row per ``window_id``."""
    cols = ["match_id", "round_num", "pov_steamid", "start_tick_norm", "end_tick_norm"]
    paths = sorted({label_path(data_root, map_name, labels, n) for n in names})
    df = pl.concat(
        pl.read_csv(p, columns=cols, schema_overrides={"pov_steamid": pl.Int64}).with_columns(
            pl.col(cols[3:]).cast(pl.Int64)
        )
        for p in paths
    ).unique()
    return (
        df.with_columns(pl.Series("window_id", _window_ids(df)))
        .unique("window_id")
        .sort("window_id")
    )
