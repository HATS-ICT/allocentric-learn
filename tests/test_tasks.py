from collections import Counter

import numpy as np
import polars as pl

from allocentric.tasks import (
    BENCHMARK,
    MATCHED,
    OTHER_LOCATION,
    PLACES,
    expand,
    form_of,
    load_task,
    window_id,
    windows,
)


def test_catalog_matches_appendix_a():
    assert len(set(BENCHMARK)) == 33
    assert Counter(t.split("_")[0] for t in BENCHMARK) == {
        "self": 12,
        "teammate": 7,
        "enemy": 5,
        "global": 9,
    }
    assert Counter(form_of(t) for t in BENCHMARK) == {
        "binary_cls": 16,
        "multi_cls": 7,
        "multi_label_cls": 8,
        "regression": 2,
    }
    assert len(MATCHED) == 11 and len(PLACES["mirage"]) == 23
    assert expand(["other_location", "self_speed"]) == [*OTHER_LOCATION, "self_speed"]


def test_window_id_is_stable():
    assert window_id("m-1", 3, "76500000000000001", 128, 448) == "e6d5b8e1dbdde9a72d03"


def _write(root, rows, extra):
    labels = root / "mirage" / "labels" / "all_tasks_toy"
    labels.mkdir(parents=True)
    base = {
        "partition": ["train", "val", "test"],
        "match_id": ["a", "b", "c"],
        "round_num": [1, 2, 3],
        "pov_steamid": [11, 12, 13],
        "start_tick_norm": [0.0, 64.0, 128.0],
        "end_tick_norm": [320.0, 384.0, 448.0],
    }
    for name, cols in rows.items():
        pl.DataFrame({**base, **cols}).write_csv(labels / f"{name}.csv")
    ids = [
        window_id(m, r, str(p), s, e)
        for m, r, p, s, e in zip(
            base["match_id"],
            base["round_num"],
            base["pov_steamid"],
            base["start_tick_norm"],
            base["end_tick_norm"],
            strict=True,
        )
    ]
    pl.DataFrame({**base, "window_id": ids, **extra}).write_csv(
        root / "mirage" / "labels" / "matched_suite_toy.csv"
    )
    return ids


def test_load_task_reads_forms(tmp_path):
    ids = _write(
        tmp_path,
        {
            "teammate_location_5s": {f"label_{j}": [j % 2, 1, 0] for j in range(23)},
            # integer ticks in one file and float ticks in the others, as in the released CSVs
            "enemy_aliveCount": {
                "label": [0, 5, 2],
                "start_tick_norm": [0, 64, 128],
                "end_tick_norm": [320, 384, 448],
            },
            "teammate_speed": {f"label_{j}": [0.1, 0.2, 0.3] for j in range(4)},
        },
        {
            "self_region_5s": [3, None, 7],
            "matched_valid_5s": [True, False, True],
            "self_speed_0s": [1.0, 2.0, 3.0],
            "matched_valid_speed": [True, True, True],
        },
    )
    loc = load_task(tmp_path, "mirage", "all_tasks_toy", "teammate_location_5s")
    assert loc.form == "multi_label_cls" and loc.k == 23 and loc.y.shape == (3, 23)
    assert loc.window_id.tolist() == ids
    assert load_task(tmp_path, "mirage", "all_tasks_toy", "enemy_aliveCount").k == 6
    assert load_task(tmp_path, "mirage", "all_tasks_toy", "teammate_speed").k == 4
    region = load_task(tmp_path, "mirage", "all_tasks_toy", "self_region_5s__matched")
    assert (
        region.k == 23
        and region.y.tolist() == [3, 7]
        and region.partition.tolist() == ["train", "test"]
    )
    assert np.array_equal(
        load_task(tmp_path, "mirage", "all_tasks_toy", "self_speed_0s__matched").y, [1, 2, 3]
    )
    w = windows(
        tmp_path,
        "mirage",
        "all_tasks_toy",
        ["teammate_location_5s", "enemy_aliveCount", "self_speed_0s__matched"],
    )
    assert sorted(w["window_id"]) == sorted(ids)
