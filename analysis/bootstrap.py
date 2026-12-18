"""Paired two-level bootstrap over encoder seeds and test matches (Appendix L).

The statistic D(A, B) is the converged-probe test macro-AUROC (or macro-AP) of arm A minus arm B,
averaged over the eight other-player location tasks and over the encoder seeds both arms share.
Each resample draws the held-out test matches with replacement (one draw for every task and arm,
keeping all rows of a drawn match) and the shared seeds with replacement (one draw for both arms),
then recomputes every task metric on the resampled rows. A region with no positive or no negative
row in a resample is dropped for both arms.

``pack`` stores the test scores of probe outputs as per-region dense ranks, which preserves every
rank-based metric exactly. ``run`` computes arm scores and contrasts from a packed file::

    python -m analysis.bootstrap pack --out scores.npz \
        --arm unadapted=<probes>/unadapted --arm synchronized=<probes>/synchronized_s{seed} ...
    python -m analysis.bootstrap run --scores scores.npz \
        --contrast synchronized:pseudo_team --out report.json

Each contrast and metric draws its resamples from 96 random streams keyed by the two arm names
and the metric.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import re
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

log = logging.getLogger(__name__)

TASKS = [f"{who}_location_{h}s" for who in ("teammate", "enemy") for h in (0, 5, 10, 20)]
METRICS = ("macro_auroc", "macro_ap")
CHUNKS = 96  # independent random streams per contrast and metric

_DATA: dict = {}


def _ranks(s: np.ndarray) -> np.ndarray:
    order = np.argsort(s, axis=0, kind="mergesort")
    r = np.empty(order.shape, dtype=np.float64)
    ranks = np.arange(1, s.shape[0] + 1, dtype=np.float64)[:, None]
    np.put_along_axis(r, order, np.broadcast_to(ranks, order.shape), axis=0)
    return r


def auroc_cols(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per-column AUROC, NaN for a column without both classes."""
    y = y.astype(bool)
    pos = y.sum(0).astype(np.float64)
    neg = y.shape[0] - pos
    denom = np.where(pos * neg > 0, pos * neg, np.nan)
    return ((_ranks(s) * y).sum(0) - pos * (pos + 1) / 2) / denom


def ap_cols(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Per-column average precision, NaN for a column without positives."""
    order = np.argsort(-s, axis=0, kind="mergesort")
    ys = np.take_along_axis(y.astype(np.float64), order, axis=0)
    prec = np.cumsum(ys, axis=0) / np.arange(1, ys.shape[0] + 1)[:, None]
    pos = ys.sum(0)
    return np.where(pos > 0, (prec * ys).sum(0) / np.where(pos > 0, pos, 1), np.nan)


def macro(y: np.ndarray, s: np.ndarray, metric: str) -> float:
    """Macro average over the regions that have both classes in these rows."""
    ok = ~np.isnan(auroc_cols(y, s))
    cols = auroc_cols(y, s) if metric == "macro_auroc" else ap_cols(y, s)
    return float(np.mean(cols[ok]))


def pack(arms: list[str], out: Path) -> None:
    """Write the shared test labels, match ids and per-region score ranks of every arm."""
    payload: dict[str, np.ndarray] = {}
    seeds_of: dict[str, list[int]] = {}
    for spec in arms:
        label, template = spec.split("=", 1)
        if "{seed}" in template:
            pattern = re.compile(re.escape(template).replace(re.escape("{seed}"), r"(\d+)") + "$")
            found = (pattern.match(d) for d in glob.glob(template.format(seed="*")))
            dirs = {int(m.group(1)): m.group(0) for m in found if m}
        else:
            dirs = {0: template}
        seeds_of[label] = sorted(dirs)
        for seed, path in sorted(dirs.items()):
            for task in TASKS:
                z = np.load(Path(path) / f"{task}.npz", allow_pickle=False)
                test = z["partition"] == "test"
                if f"{task}__window_id" not in payload:
                    payload[f"{task}__window_id"] = z["window_id"][test]
                    payload[f"{task}__y"] = z["y"][test].astype(np.uint8)
                    payload[f"{task}__match_id"] = z["match_id"][test]
                elif not np.array_equal(z["window_id"][test], payload[f"{task}__window_id"]):
                    raise ValueError(f"{task}: test rows of {label} seed {seed} differ")
                ranks = rankdata(z["converged_test"], method="dense", axis=0)
                payload[f"{task}__{label}__{seed}"] = ranks.astype(np.uint16)
        log.info("%s: seeds %s", label, seeds_of[label])
    for task in TASKS:
        del payload[f"{task}__window_id"]
    payload["seeds"] = np.array(json.dumps(seeds_of))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    log.info("wrote %s", out)


def load(path: Path, seeds: list[int] | None) -> tuple[dict, dict[str, list[int]]]:
    """Return data[task] = (y, match_id, {(arm, seed): ranks}) and the seeds of each arm."""
    z = np.load(path, allow_pickle=False)
    seeds_of = json.loads(str(z["seeds"]))
    if seeds:
        seeds_of = {a: [s for s in v if s in seeds] if v != [0] else v for a, v in seeds_of.items()}
    data = {}
    for task in TASKS:
        scores = {(a, s): z[f"{task}__{a}__{s}"] for a, v in seeds_of.items() for s in v}
        data[task] = (z[f"{task}__y"], z[f"{task}__match_id"], scores)
    return data, seeds_of


def _init(data: dict) -> None:
    _DATA.update(data)


def group_value(arm: str, seeds, idx_of: dict, metric: str) -> tuple[float, list[float]]:
    """Task-averaged metric of an arm, averaged over ``seeds`` within each task."""
    per_task = []
    for task in TASKS:
        y, _, scores = _DATA[task]
        idx = idx_of[task]
        per_task.append(np.mean([macro(y[idx], scores[(arm, s)][idx], metric) for s in seeds]))
    return float(np.mean(per_task)), per_task


def _boot_chunk(job: tuple) -> tuple[np.ndarray, np.ndarray]:
    a, b, common, metric, n, stream = job
    rng = np.random.default_rng(stream)
    matches = np.unique(_DATA[TASKS[0]][1])
    rows = {t: {m: np.flatnonzero(_DATA[t][1] == m) for m in matches} for t in TASKS}
    diffs, per_task = [], []
    for _ in range(n):
        draw = rng.choice(matches, size=len(matches), replace=True)
        idx_of = {t: np.concatenate([rows[t][m] for m in draw]) for t in TASKS}
        seeds = rng.choice(common, size=len(common), replace=True)
        va, ta = group_value(a, seeds, idx_of, metric)
        vb, tb = group_value(b, seeds, idx_of, metric)
        diffs.append(va - vb)
        per_task.append(np.subtract(ta, tb))
    return np.asarray(diffs), np.asarray(per_task)


def contrast(pool: Pool, a: str, b: str, seeds_of: dict, metric: str, resamples: int) -> dict:
    """Point estimate, percentile interval and per-seed, per-match and per-task differences."""
    common = sorted(set(seeds_of[a]) & set(seeds_of[b]))
    if not common:
        raise ValueError(f"{a} and {b} share no encoder seed")
    full = {t: np.arange(len(_DATA[t][0])) for t in TASKS}
    va, ta = group_value(a, common, full, metric)
    vb, tb = group_value(b, common, full, metric)
    jobs = [
        (
            a,
            b,
            common,
            metric,
            resamples // CHUNKS + (i < resamples % CHUNKS),
            zlib.crc32(f"{a}:{b}|{metric}|{i}".encode()),
        )
        for i in range(CHUNKS)
    ]
    results = pool.map(_boot_chunk, jobs)
    boots = np.concatenate([r[0] for r in results])
    boots_task = np.concatenate([r[1] for r in results])
    per_match = {}
    for m in np.unique(_DATA[TASKS[0]][1]):
        idx_of = {t: np.flatnonzero(_DATA[t][1] == m) for t in TASKS}
        per_match[str(m)] = (
            group_value(a, common, idx_of, metric)[0] - group_value(b, common, idx_of, metric)[0]
        )
    return {
        "contrast": f"{a}-{b}",
        "metric": metric,
        "seeds": common,
        "resamples": int(len(boots)),
        "diff": va - vb,
        "ci_lo": float(np.percentile(boots, 2.5)),
        "ci_hi": float(np.percentile(boots, 97.5)),
        "p_le_0": float((boots <= 0).mean()),
        "per_seed": {
            str(s): group_value(a, [s], full, metric)[0] - group_value(b, [s], full, metric)[0]
            for s in common
        },
        "per_match": per_match,
        "matches_positive": int(sum(v > 0 for v in per_match.values())),
        "wilcoxon_p": float(wilcoxon(list(per_match.values())).pvalue),
        "per_task": {
            t: {
                "diff": float(ta[i] - tb[i]),
                "ci_lo": float(np.percentile(boots_task[:, i], 2.5)),
                "ci_hi": float(np.percentile(boots_task[:, i], 97.5)),
            }
            for i, t in enumerate(TASKS)
        },
    }


def run(
    scores: Path,
    contrasts: list[str],
    seeds: list[int] | None,
    resamples: int,
    workers: int,
    out: Path,
) -> None:
    data, seeds_of = load(scores, seeds)
    _init(data)
    full = {t: np.arange(len(data[t][0])) for t in TASKS}
    report = {
        "tasks": TASKS,
        "resamples": resamples,
        "seeds": seeds_of,
        "arm_scores": {},
        "contrasts": [],
    }
    for metric in METRICS:
        for arm, arm_seeds in seeds_of.items():
            per_seed = [group_value(arm, [s], full, metric)[0] for s in arm_seeds]
            report["arm_scores"][f"{arm}/{metric}"] = {
                "mean": float(np.mean(per_seed)),
                "per_seed": per_seed,
                "seed_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
            }
    with Pool(workers, initializer=_init, initargs=(data,)) as pool:
        for spec in contrasts:
            a, b = spec.split(":")
            for metric in METRICS:
                row = contrast(pool, a, b, seeds_of, metric, resamples)
                report["contrasts"].append(row)
                log.info(
                    "%s %s: %+.2f [%+.2f, %+.2f]",
                    row["contrast"],
                    metric,
                    100 * row["diff"],
                    100 * row["ci_lo"],
                    100 * row["ci_hi"],
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    log.info("wrote %s", out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack", help="pack probe outputs into a rank file")
    p.add_argument(
        "--arm", action="append", required=True, help="LABEL=DIR, where DIR may contain {seed}"
    )
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="arm scores and paired contrasts")
    r.add_argument("--scores", type=Path, required=True)
    r.add_argument("--contrast", action="append", required=True, help="A:B for D = A - B")
    r.add_argument("--seeds", type=int, nargs="+", help="restrict every arm to these seeds")
    r.add_argument("--resamples", type=int, default=10_000)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.arm, args.out)
    else:
        run(args.scores, args.contrast, args.seeds, args.resamples, args.workers, args.out)


if __name__ == "__main__":
    main()
