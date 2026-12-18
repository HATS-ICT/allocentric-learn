"""Paper tables from the per-task probe outputs of ``scripts/probe.py``.

    python reproduce/tables.py <table> [key=value ...]

Tables: ``gain_cost`` (Table 2, Mirage; Table 3), ``horizons`` (Fig. 3), ``ranking`` (Fig. 4,
Table 22), ``heldout`` (Table 4a) and ``restrictions`` (Table 4b, Appendix G). Each run averages
probe seeds within an arm before taking CECL minus baseline. Values are printed in the units of
the paper table.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from allocentric.metrics import score
from allocentric.tasks import BENCHMARK, OTHER_LOCATION, form_of

log = logging.getLogger("tables")
HORIZONS = (0, 5, 10, 20)
# Table 2: target rows and the metric of each output form.
ROWS = [
    ("self", "binary_cls"),
    ("self", "multi_cls"),
    ("self", "regression"),
    ("teammate", "binary_cls"),
    ("teammate", "multi_cls"),
    ("teammate", "multi_label_cls"),
    ("teammate", "regression"),
    ("enemy", "multi_cls"),
    ("enemy", "multi_label_cls"),
    ("global", "binary_cls"),
    ("global", "multi_cls"),
]
METRIC = {
    "binary_cls": "acc",
    "multi_cls": "macro_recall",
    "multi_label_cls": "f1_macro_at_0.5_all_labels",
    "regression": "r2",
}
DEFAULTS = {
    "gain_cost": {"root": "outputs/probes/mirage_all_tasks", "seeds": [1, 2, 3, 42]},
    "horizons": {"root": "outputs/probes/mirage_all_tasks", "seeds": [1, 2, 3, 42]},
    "ranking": {"root": "outputs/probes/mirage_all_tasks", "seeds": [1, 2, 3, 42]},
    "heldout": {
        "root": "outputs/probes/mirage_all_tasks_matchheldout_v1",
        "columns": {
            "B": ["unadapted"],
            "C": ["synchronized_s3"],
            "S": ["single_view_s3"],
            "H": ["pseudo_team_s3"],
        },
    },
    "restrictions": {
        "data_root": "data",
        "root": "outputs/probes/mirage_all_tasks",
        "encoders": ["siglip2", "vjepa2"],
        "seeds": [1, 2],
        "probe": "historical_last",
    },
}
BACKBONES = ["clip", "siglip2", "dinov2", "vjepa2"]
ARMS = ("unadapted", "synchronized")
PROBE = "historical_best"  # 20-epoch probe at its lowest validation loss


def test_metrics(run: Path, tasks) -> dict[str, dict]:
    """``{task: test metrics}`` of the 20-epoch probe in one probe run directory."""
    return {t: json.loads((run / f"{t}.json").read_text())["probes"][PROBE]["test"] for t in tasks}


def cell(runs: dict, task: str, metric: str | None = None) -> float:
    """Seed mean of one task metric; ``metric`` defaults to the Table 2 metric of the task."""
    return float(np.mean([r[task][metric or METRIC[form_of(task)]] for r in runs.values()]))


def arms(path: Path, seeds, tasks) -> tuple[dict, dict]:
    """``{seed: test metrics}`` of the runs ``<path>/{unadapted,synchronized}/seed<s>``."""
    out = []
    for a in ARMS:
        found = [s for s in seeds if (path / a / f"seed{s}").is_dir()]
        if len(found) < len(seeds):
            log.warning("%s: probe seeds %s only", path / a, found)
        out.append({s: test_metrics(path / a / f"seed{s}", tasks) for s in found})
    return tuple(out)


def profile(base: dict, cecl: dict, tasks) -> dict:
    """Table 2 rows: mean over tasks (and encoders) of baseline, CECL and their difference."""
    out = {}
    for target, form in ROWS:
        names = [t for t in tasks if t.startswith(target) and form_of(t) == form]
        b = np.array([base[k, t] for k in {k for k, _ in base} for t in names])
        c = np.array([cecl[k, t] for k in {k for k, _ in cecl} for t in names])
        out[target, form] = (100 * b.mean(), 100 * c.mean(), 100 * (c - b).mean())
    return out


def gain_cost(cfg) -> None:
    root, base, cecl, delta = Path(cfg.root), {}, {}, {}
    for k in BACKBONES:
        fr, ce = arms(root / k, cfg.seeds, BENCHMARK)
        for t in BENCHMARK:
            base[k, t], cecl[k, t] = cell(fr, t), cell(ce, t)
            delta[k, t] = cecl[k, t] - base[k, t]
    log.info("Table 2, Mirage, four encoders (x100): target, metric, baseline, CECL, delta")
    for (target, form), (b, c, d) in profile(base, cecl, BENCHMARK).items():
        log.info("%-9s %-28s %6.1f %6.1f %+6.1f", target, METRIC[form], b, c, d)
    log.info("Table 3 (x100): self location recall, team F1, enemy F1, self speed R2")
    for k in BACKBONES:
        cols = [
            [f"self_location_{h}s" for h in HORIZONS],
            [f"teammate_location_{h}s" for h in HORIZONS],
            [f"enemy_location_{h}s" for h in HORIZONS],
            ["self_speed"],
        ]
        log.info(
            "%-8s %s", k, " ".join(f"{100 * np.mean([delta[k, t] for t in c]):+6.1f}" for c in cols)
        )


def horizons(cfg) -> None:
    root = Path(cfg.root)
    log.info("Fig. 3 (x100): self macro recall, teammate and enemy macro-F1 per horizon")
    for target in ("self", "teammate", "enemy"):
        tasks = [f"{target}_location_{h}s" for h in HORIZONS]
        per = {k: arms(root / k, cfg.seeds, tasks) for k in BACKBONES}
        for i, t in enumerate(tasks):
            b = [cell(per[k][0], t) for k in BACKBONES]
            c = [cell(per[k][1], t) for k in BACKBONES]
            log.info(
                "%-9s +%2ds baseline %5.1f CECL %5.1f  per encoder %s",
                target,
                HORIZONS[i],
                100 * np.mean(b),
                100 * np.mean(c),
                " ".join(f"{100 * x:.1f}/{100 * y:.1f}" for x, y in zip(b, c, strict=True)),
            )


def ranking(cfg) -> None:
    root, gains, f1_gains, pairs, f1_sd = Path(cfg.root), [], [], [], []
    log.info("Fig. 4 (x100): CECL minus baseline macro-AUROC")
    for k in BACKBONES:
        fr, ce = arms(root / k, cfg.seeds, OTHER_LOCATION)
        row, auroc_sd = [], []
        for t in OTHER_LOCATION:
            gains.append(cell(ce, t, "macro_auroc") - cell(fr, t, "macro_auroc"))
            f1_gains.append(cell(ce, t) - cell(fr, t))
            pairs += [ce[s][t]["macro_auroc"] - fr[s][t]["macro_auroc"] for s in ce if s in fr]
            for arm in (fr, ce):
                auroc_sd.append(np.std([r[t]["macro_auroc"] for r in arm.values()], ddof=1))
                f1_sd.append(
                    np.std([r[t][METRIC["multi_label_cls"]] for r in arm.values()], ddof=1)
                )
            row.append(f"{t.replace('_location_', ' +')} {100 * gains[-1]:+.1f}")
        log.info("%-8s %s; median AUROC SD %.3f", k, ", ".join(row), np.median(auroc_sd))
    log.info(
        "improved: %d/%d comparisons, %d/%d same-seed pairs; AUROC gains %.3f to %.3f; "
        "F1 gains %.3f to %.3f, F1 SD at most %.3f",
        sum(g > 0 for g in gains),
        len(gains),
        sum(p > 0 for p in pairs),
        len(pairs),
        min(gains),
        max(gains),
        min(f1_gains),
        max(f1_gains),
        max(f1_sd),
    )


def heldout(cfg) -> None:
    root, names = Path(cfg.root), list(cfg.columns)
    matched = {
        p: [f"{p}_region_{h}s__matched" for h in (0, 5, 10)] for p in ("teammate", "enemy", "self")
    }
    rows = [
        ("Other-player location", "converged", OTHER_LOCATION, "macro_auroc"),
        ("  macro-AP", "converged", OTHER_LOCATION, "macro_ap"),
        ("  20-epoch probe", PROBE, OTHER_LOCATION, "macro_auroc"),
        *[(f"Matched {p}", "converged", t, "macro_ovr_auroc") for p, t in matched.items()],
        ("Self speed R2", "converged", ["self_speed_0s__matched"], "r2"),
    ]
    log.info("Table 4a: %s", " ".join(f"{n:>6}" for n in names))
    for label, probe, tasks, metric in rows:
        values = []
        for n in names:
            files = [root / r / f"{t}.json" for r in cfg.columns[n] for t in tasks]
            records = [json.loads(f.read_text())["probes"] if f.exists() else {} for f in files]
            if not all(probe in r for r in records):  # task or probe family not fitted
                values.append("   n/a")
                continue
            values.append(f"{np.mean([r[probe]['test'][metric] for r in records]):6.3f}")
        log.info("%-22s %s", label, " ".join(values))


# Appendix G: retained test rows of each restriction, and the metric in native units.
RESTRICTIONS = [
    ("global_bombPlanted", "bomb", "acc"),
    ("enemy_aliveCount", "alive", "macro_recall"),
    ("teammate_aliveCount", "alive", "macro_recall"),
    ("enemy_location_10s", "moved", "f1_macro_at_0.5_all_labels"),
    ("enemy_location_5s", "moved", "f1_macro_at_0.5_all_labels"),
    ("teammate_location_10s", "moved", "f1_macro_at_0.5_all_labels"),
]
KEEP = {
    "bomb": (pl.col("plant_before_window") == 1)
    | ((pl.col("planted_at_pred") == 0) & (pl.col("plant_inside_window") == 0)),
    "alive": pl.col("unobservable_count") == 1,
    "moved": pl.col("moved_disjoint") == 1,
}


def restrictions(cfg) -> None:
    map_dir = Path(cfg.data_root) / "mirage"
    log.info("Table 4b: task, full difference, subset difference, encoders positive, n")
    for task, kind, metric in RESTRICTIONS:
        labels = pl.read_csv(
            map_dir / "labels" / "all_tasks" / f"{task}.csv", columns=["idx", "partition"]
        ).filter(pl.col("partition") == "test")
        flags = pl.read_csv(map_dir / "splits" / "eval_subsets" / f"mirage-{task}-{kind}.csv")
        keep = labels["idx"].is_in(flags.filter(KEEP[kind])["idx"].implode()).to_numpy()
        full, sub = [], []
        for encoder in cfg.encoders:
            value = {}
            for arm in ARMS:
                path = Path(cfg.root) / encoder / arm
                runs = [np.load(path / f"seed{s}" / f"{task}.npz") for s in cfg.seeds]
                y = runs[0]["y"][runs[0]["partition"] == "test"]
                scores = [r[f"{cfg.probe}_test"] for r in runs]
                value[arm] = [
                    np.mean([score(form_of(task), y[m], s[m])[metric] for s in scores])
                    for m in (np.ones_like(keep), keep)
                ]
            full.append(value["synchronized"][0] - value["unadapted"][0])
            sub.append(value["synchronized"][1] - value["unadapted"][1])
        log.info(
            "%-22s %+.3f %+.3f %d/%d %d",
            task,
            np.mean(full),
            np.mean(sub),
            sum(d > 0 for d in sub),
            len(sub),
            keep.sum(),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table = sys.argv[1]
    overrides = OmegaConf.to_container(OmegaConf.from_dotlist(sys.argv[2:]))
    cfg = OmegaConf.create({**DEFAULTS[table], **overrides})  # a given key replaces its default
    globals()[table](cfg)


if __name__ == "__main__":
    main()
