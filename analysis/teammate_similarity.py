"""Teammate similarity in the frozen feature space (Sec. 5.5, Fig. 6, Appendix H).

Each synchronized teammate's cosine similarity to an observer clip is scored against distractor
clips of the same side from other rounds in the same 10-second round phase, as an AUROC where 0.5
is chance. Features are centered on the test-set mean and L2-normalized. Intervals are 95%
bootstrap intervals over matches (1,000 resamples).

    python -m analysis.teammate_similarity clips \
        --labels <data_root>/mirage/labels/contrastive.csv \
        --trajectories <trajectory_dir> --out clips.csv
    python -m analysis.teammate_similarity extract --clips clips.csv --map-dir <data_root>/mirage \
        --encoder unadapted --encoder cecl=<model.pt> --out-dir features
    python -m analysis.teammate_similarity distance-time --clips clips.csv --features features \
        --encoders unadapted cecl --out teammate_similarity.json
    python -m analysis.teammate_similarity structure --clips clips.csv --features features \
        --encoders unadapted cecl --contrast cecl:unadapted --out teammate_similarity.json
    python -m analysis.teammate_similarity probes --clips clips.csv --features features \
        --encoders unadapted cecl --out teammate_similarity.json

Each analysis writes its own section of the ``--out`` JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

log = logging.getLogger(__name__)

TICK_RATE = 64
MAX_DISTRACTORS = 400
FAR = 1500.0  # world units
DISTANCE_BINS = [
    (0, 600, "near (<600u)"),
    (600, 1500, "mid (600-1500u)"),
    (1500, 1e9, "far (>1500u)"),
]
OFFSETS = np.arange(0, 43, 3)  # seconds; windows lie on a 3-s grid
RESAMPLES = 1000


# ----------------------------------------------------------------------------- inputs


def build_clips(labels: Path, trajectories: Path, out: Path) -> None:
    """One row per alive teammate of every test row, with its trajectory state.

    Position and callout place are taken at the window midpoint, the observer's own place at the
    window end, and speed is the mean path speed over the window in world units per second.
    """
    from allocentric.tasks import window_id

    rows = []
    test = pl.read_csv(labels, infer_schema_length=0).filter(pl.col("partition") == "test")
    for r in test.iter_rows(named=True):
        for k in range(int(r["num_alive_teammates"])):
            agent, rnd = r[f"teammate_{k}_id"], int(r["round_num"])
            start, end = int(r["start_tick"]), int(r["end_tick"])
            rows.append(
                {
                    "team_row": int(r["idx"]),
                    "agent_id": agent,
                    "side": r["pov_team_side"],
                    "match_id": r["match_id"],
                    "round_num": rnd,
                    "start_seconds": float(r["start_seconds"]),
                    "start_tick": start,
                    "end_tick": end,
                    "window_id": window_id(r["match_id"], rnd, agent, start, end),
                }
            )
    clips = pl.DataFrame(rows)
    state = []
    for (match, agent, rnd), group in clips.group_by(["match_id", "agent_id", "round_num"]):
        t = pl.read_csv(
            trajectories / match / agent / f"round_{rnd}.csv",
            columns=["tick_norm", "X", "Y", "Z", "place"],
        )
        tick, place = t["tick_norm"].to_numpy(), t["place"].to_list()
        x, y, z = (t[c].to_numpy() for c in ("X", "Y", "Z"))
        for row in group.iter_rows(named=True):
            s, e = row["start_tick"], row["end_tick"]
            first, mid, last = (
                int(np.clip(np.searchsorted(tick, k), 0, len(tick) - 1))
                for k in (s, (s + e) // 2, e - 1)
            )
            span = slice(first, last + 1)
            step = np.sqrt(np.diff(x[span]) ** 2 + np.diff(y[span]) ** 2 + np.diff(z[span]) ** 2)
            ticks = np.diff(tick[span]).clip(min=1)
            speed = float(step.sum() / ticks.sum() * TICK_RATE) if len(step) else np.nan
            state.append(
                {
                    "window_id": row["window_id"],
                    "mid_X": x[mid],
                    "mid_Y": y[mid],
                    "mid_Z": z[mid],
                    "mid_place": place[mid],
                    "end_place": place[last],
                    "speed": speed,
                }
            )
    clips = (
        clips.with_row_index("row")
        .join(pl.DataFrame(state), on="window_id", how="left")
        .sort("row")
        .drop("row")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    clips.write_csv(out)
    log.info(
        "%d clips, %d team rows, %d rounds, %d matches",
        clips.height,
        clips["team_row"].n_unique(),
        clips.select("match_id", "round_num").n_unique(),
        clips["match_id"].n_unique(),
    )


def extract(
    clips: Path,
    map_dir: Path,
    backbone: str,
    encoders: list[str],
    out_dir: Path,
    batch_size: int,
    workers: int,
) -> None:
    """Frozen features ``h`` of every clip, in the feature-cache format of the probes."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    from allocentric.data import clip_path, load_clip, load_offsets
    from allocentric.encoders import Preprocessor, VideoEncoder
    from allocentric.features import save_shard
    from allocentric.model import CECLModel, encode

    rows = pl.read_csv(clips, schema_overrides={"agent_id": pl.Utf8}).to_dicts()

    class ClipDataset(Dataset):
        def __init__(self) -> None:
            self.offsets, self.preprocess = load_offsets(map_dir), Preprocessor(backbone)

        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
            r = rows[i]
            match, agent, rnd = r["match_id"], r["agent_id"], r["round_num"]
            start = r["start_seconds"] + self.offsets[match][agent][f"round_{rnd}"]["offset_sec"]
            return self.preprocess(load_clip(clip_path(map_dir, match, agent, rnd), start)), i

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for spec in encoders:
        name, _, checkpoint = spec.partition("=")
        model = CECLModel.load(checkpoint).encoder if checkpoint else VideoEncoder(backbone, 0)
        models[name] = model.to(device)
    h = {n: np.zeros((len(rows), m.dim), np.float32) for n, m in models.items()}
    loader = DataLoader(ClipDataset(), batch_size=batch_size, num_workers=workers)
    for b, (video, index) in enumerate(loader):
        video = video.to(device)
        for name, model in models.items():
            h[name][index.numpy()] = encode(model, video).cpu().numpy()
        if b % 50 == 0:
            log.info("%d/%d clips", min((b + 1) * batch_size, len(rows)), len(rows))
    ids = np.array([r["window_id"] for r in rows])
    save_shard(out_dir / "teammates_shard000of001.npz", ids, h)


class Clips:
    """Clip metadata, region labels and the features of the requested encoders."""

    def __init__(self, clips: Path, feature_dir: Path, encoders: list[str]) -> None:
        from allocentric.features import load_features

        t = pl.read_csv(clips, schema_overrides={"agent_id": pl.Utf8})
        self.n = t.height
        rounds = [f"{m}|{r}" for m, r in t.select("match_id", "round_num").iter_rows()]
        self.round = np.unique(rounds, return_inverse=True)[1]
        self.match = np.unique(t["match_id"].to_numpy(), return_inverse=True)[1]
        self.team = t["team_row"].to_numpy()
        self.agent = t["agent_id"].to_numpy()
        self.side = t["side"].to_numpy()
        self.start = t["start_seconds"].to_numpy()
        self.phase = (self.start // 10).astype(int)
        self.pos = t.select("mid_X", "mid_Y", "mid_Z").to_numpy()
        self.speed = t["speed"].to_numpy()
        places = sorted(set(t["end_place"].drop_nulls()) | set(t["mid_place"].drop_nulls()))
        index = {p: i for i, p in enumerate(places)}
        self.n_places = len(places)
        self.end_place = np.array([index.get(p, -1) for p in t["end_place"].fill_null("")])
        self.mid_place = np.array([index.get(p, -1) for p in t["mid_place"].fill_null("")])
        self.by_team: dict[int, list[int]] = {}
        for i, team in enumerate(self.team):
            self.by_team.setdefault(team, []).append(i)
        self.raw = {}
        for name in encoders:
            idx, h = load_features(feature_dir, name)
            self.raw[name] = h[[idx[w] for w in t["window_id"]]].astype(np.float64)

    def unit(self, name: str) -> np.ndarray:
        """Features centered on the test-set mean and L2-normalized."""
        x = self.raw[name] - self.raw[name].mean(0, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def distractors(self, rng: np.random.Generator, queries) -> dict[int, np.ndarray]:
        """Same-side clips of other rounds in the query's 10-s phase, at most 400 per query."""
        pools: dict = {}
        for i in range(self.n):
            pools.setdefault((self.side[i], self.phase[i]), []).append(i)
        out = {}
        for i in queries:
            pool = np.array(pools[(self.side[i], self.phase[i])])
            pool = pool[self.round[pool] != self.round[i]]
            if len(pool) > MAX_DISTRACTORS:
                pool = rng.choice(pool, MAX_DISTRACTORS, replace=False)
            out[i] = pool
        return out

    def occupancy(self) -> np.ndarray:
        """Regions of the other alive teammates of each clip at the window midpoint."""
        occ = np.zeros((self.n, self.n_places), bool)
        for ids in self.by_team.values():
            for i in ids:
                for j in ids:
                    if j != i and self.mid_place[j] >= 0:
                        occ[i, self.mid_place[j]] = True
        return occ

    def resamples(self, rng: np.random.Generator) -> list[np.ndarray]:
        matches = np.unique(self.match)
        return [rng.choice(matches, len(matches), replace=True) for _ in range(RESAMPLES)]


def save(path: Path, section: str, data: dict) -> None:
    """Write one section of the results JSON and keep the others."""
    results = json.loads(path.read_text()) if path.exists() else {}
    results[section] = data
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1) + "\n")


# ----------------------------------------------------------------------------- Fig. 6


def distance_time(c: Clips, out: Path) -> None:
    """Pair AUROC by teammate distance (deciles) and, beyond 1,500 units, by time offset.

    A pair scores the fraction of the query's distractors that the teammate outranks. Offset pairs
    are same-team players of the same round whose windows start ``dt`` seconds apart.
    """
    rng = np.random.default_rng(0)
    distractors = c.distractors(rng, range(c.n))
    by_round_side: dict = {}
    for i in range(c.n):
        by_round_side.setdefault((c.round[i], c.side[i]), []).append(i)
    sync, shifted = [], []
    for ids in by_round_side.values():
        ids = np.array(ids)
        for q in ids:
            others = ids[c.agent[ids] != c.agent[q]]
            offsets = np.abs(c.start[others] - c.start[q])
            dists = np.linalg.norm(c.pos[others] - c.pos[q], axis=1)
            for j, dt, d in zip(others, offsets, dists):
                if dt == 0 and c.team[j] == c.team[q]:
                    sync.append((q, j, d))
                if dt <= OFFSETS[-1] and dt % 3 == 0:
                    shifted.append((q, j, dt, d))
    sync, shifted = np.array(sync), np.array(shifted)
    sq, sj, sd = sync[:, 0].astype(int), sync[:, 1].astype(int), sync[:, 2]
    far = shifted[:, 3] > FAR
    tq, tj, t_offset = shifted[far, 0].astype(int), shifted[far, 1].astype(int), shifted[far, 2]
    edges = np.quantile(sd, np.linspace(0, 1, 11))
    edges[-1] += 1
    distance_bin = np.clip(np.searchsorted(edges, sd, side="right") - 1, 0, 9)
    boots = c.resamples(rng)

    def percentile(x: np.ndarray, ranked: list, q: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Rank of s(q, j) among the query's distractor similarities, ties counted one half."""
        out = np.empty(len(q))
        for n, (a, v) in enumerate(zip(q, np.einsum("ij,ij->i", x[q], x[j]))):
            lo, hi = np.searchsorted(ranked[a], v, "left"), np.searchsorted(ranked[a], v, "right")
            out[n] = (lo + 0.5 * (hi - lo)) / len(ranked[a])
        return out

    def grouped(vals: np.ndarray, query: np.ndarray, group: np.ndarray, n: int) -> list:
        """Mean per group, with its interval over resampled matches."""
        by_match = {m: np.flatnonzero(c.match[query] == m) for m in np.unique(c.match)}

        def means(v: np.ndarray, g: np.ndarray) -> list[float]:
            return [float(np.nanmean(v[g == k])) if (g == k).any() else np.nan for k in range(n)]

        boot = []
        for b in boots:
            ii = np.concatenate([by_match[m] for m in b])
            boot.append(means(vals[ii], group[ii]))
        lo, hi = np.nanpercentile(np.array(boot), [2.5, 97.5], axis=0)
        return [means(vals, group), lo.tolist(), hi.tolist()]

    res = {
        "distance_edges": edges.tolist(),
        "dt": OFFSETS.tolist(),
        "n_sync_pairs": len(sq),
        "n_dt_pairs_far": {str(t): int((t_offset == t).sum()) for t in OFFSETS},
    }
    for name in c.raw:
        x = c.unit(name)
        ranked = [np.sort(x[distractors[a]] @ x[a]) for a in range(c.n)]
        res[f"{name}_dist"] = grouped(percentile(x, ranked, sq, sj), sq, distance_bin, 10)
        res[f"{name}_dt_far"] = grouped(
            percentile(x, ranked, tq, tj), tq, (t_offset // 3).astype(int), len(OFFSETS)
        )
        log.info(
            "%s: by distance decile %s, far pairs by offset %s",
            name,
            np.round(res[f"{name}_dist"][0], 3).tolist(),
            np.round(res[f"{name}_dt_far"][0], 3).tolist(),
        )
    save(out, "distance_time", res)


# ----------------------------------------------------------------------------- Appendix H


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def structure(c: Clips, contrasts: list[str], out: Path) -> None:
    """Per-query teammate AUROC by distance stratum and agreement among ten nearest neighbors."""
    rng = np.random.default_rng(0)
    queries = [i for i in range(c.n) if len(c.by_team[c.team[i]]) > 1]
    distractors = c.distractors(rng, queries)
    teammates = {i: np.array([j for j in c.by_team[c.team[i]] if j != i]) for i in queries}
    dist = {i: np.linalg.norm(c.pos[teammates[i]] - c.pos[i], axis=1) for i in queries}
    occ = c.occupancy()
    boots = c.resamples(rng)
    q_match = c.match[queries]
    q_rows = {m: np.flatnonzero(q_match == m) for m in np.unique(c.match)}
    c_rows = {m: np.flatnonzero(c.match == m) for m in np.unique(c.match)}
    strata = ["phase"] + [f"phase|{name}" for _, _, name in DISTANCE_BINS]

    def pairs(x: np.ndarray) -> dict[str, np.ndarray]:
        res = {k: np.full(len(queries), np.nan) for k in strata}
        for q, i in enumerate(queries):
            s_tm, s_ph = x[teammates[i]] @ x[i], x[distractors[i]] @ x[i]
            res["phase"][q] = auc(s_tm, s_ph)
            for lo, hi, name in DISTANCE_BINS:
                m = (dist[i] >= lo) & (dist[i] < hi)
                if m.any():
                    res[f"phase|{name}"][q] = auc(s_tm[m], s_ph)
        return res

    def neighbors(x: np.ndarray, k: int = 10, block: int = 2048) -> dict[str, np.ndarray]:
        """Agreement of each clip with its ten nearest neighbors from other rounds."""
        res = {key: np.zeros(c.n) for key in ("self_place", "tm_occ_jacc", "side")}
        for s in range(0, c.n, block):
            sim = x[s : s + block] @ x.T
            sim[c.round[None, :] == c.round[s : s + block, None]] = -np.inf
            nn = np.argpartition(-sim, k, axis=1)[:, :k]
            for i, n in zip(range(s, min(s + block, c.n)), nn):
                res["self_place"][i] = np.mean(c.end_place[n] == c.end_place[i])
                inter, union = (occ[n] & occ[i]).sum(1), (occ[n] | occ[i]).sum(1)
                jaccard = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
                res["tm_occ_jacc"][i] = np.mean(jaccard)
                res["side"][i] = np.mean(c.side[n] == c.side[i])
        return res

    def mean_ci(vals: np.ndarray, rows: dict) -> list[float]:
        boot = [np.nanmean(vals[np.concatenate([rows[m] for m in b])]) for b in boots]
        return [float(np.nanmean(vals)), *np.percentile(boot, [2.5, 97.5]).tolist()]

    def summary(pair: dict, knn: dict) -> dict[str, list[float]]:
        return {
            **{f"auc_{k}": mean_ci(v, q_rows) for k, v in pair.items()},
            **{f"knn_{k}": mean_ci(v, c_rows) for k, v in knn.items()},
        }

    results = {
        "n_clips": c.n,
        "n_queries": len(queries),
        "n_matches": len(q_rows),
        "n_rounds": len(np.unique(c.round)),
        "pair_distance_counts": {
            name: int(sum(((d >= lo) & (d < hi)).sum() for d in dist.values()))
            for lo, hi, name in DISTANCE_BINS
        },
    }
    per = {}
    for name in c.raw:
        x = c.unit(name)
        per[name] = (pairs(x), neighbors(x))
        results[name] = summary(*per[name])
        log.info("%s: %s", name, {k: round(v[0], 3) for k, v in results[name].items()})
    for spec in contrasts:
        a, b = spec.split(":")
        diff = [{k: v[k] - w[k] for k in v} for v, w in zip(per[a], per[b])]
        results[f"diff_{a}_minus_{b}"] = summary(*diff)
    save(out, "structure", results)


def probes(c: Clips, out: Path) -> None:
    """Grouped ridge probes for teammate occupancy, own region and own speed.

    Features are standardized within five folds grouped by match; the ridge penalty is chosen on
    a grouped inner split of the training folds.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import GroupKFold

    occupancy = c.occupancy().astype(float)
    own_region = np.eye(c.n_places)[c.end_place]

    def macro_auc(y: np.ndarray, s: np.ndarray) -> float:
        cols = [k for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
        return float(np.mean([roc_auc_score(y[:, k], s[:, k]) for k in cols]))

    def predict(x: np.ndarray, y: np.ndarray, alphas=(1, 10, 100, 1000, 1e4)) -> np.ndarray:
        pred = np.zeros_like(y, dtype=float)
        for tr, te in GroupKFold(5).split(x, groups=c.match):
            mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
            xtr, xte, ytr = (x[tr] - mu) / sd, (x[te] - mu) / sd, y[tr]
            itr, iva = next(GroupKFold(4).split(xtr, groups=c.match[tr]))

            def score(alpha: float) -> float:
                return Ridge(alpha=alpha).fit(xtr[itr], ytr[itr]).score(xtr[iva], ytr[iva])

            best = max(alphas, key=score)
            pred[te] = Ridge(alpha=best).fit(xtr, ytr).predict(xte).reshape(len(te), -1)
        return pred

    res = {}
    for name, x in c.raw.items():
        res[name] = {
            "teammate_occ_auroc": macro_auc(occupancy, predict(x, occupancy)),
            "self_place_auroc": macro_auc(own_region, predict(x, own_region)),
            "self_speed_r2": float(r2_score(c.speed, predict(x, c.speed[:, None])[:, 0])),
        }
        log.info("%s: %s", name, res[name])
    save(out, "probe_sanity", res)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("clips", help="test clips of every alive teammate, with trajectory state")
    p.add_argument("--labels", type=Path, required=True, help="contrastive CSV of the round split")
    p.add_argument(
        "--trajectories", type=Path, required=True, help="tree of <match>/<steamid>/round_<n>.csv"
    )
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("extract", help="encode every clip")
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--map-dir", type=Path, required=True)
    p.add_argument("--backbone", default="siglip2")
    p.add_argument(
        "--encoder",
        action="append",
        required=True,
        help="NAME for the unadapted backbone or NAME=CHECKPOINT for a CECL model",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", type=Path, required=True)
    for name in ("distance-time", "structure", "probes"):
        p = sub.add_parser(name)
        p.add_argument("--clips", type=Path, required=True)
        p.add_argument("--features", type=Path, required=True, help="feature-cache directory")
        p.add_argument("--encoders", nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True, help="results JSON")
        if name == "structure":
            p.add_argument("--contrast", action="append", default=[], help="A:B for A minus B")
    args = parser.parse_args()
    if args.command == "clips":
        build_clips(args.labels, args.trajectories, args.out)
    elif args.command == "extract":
        extract(
            args.clips,
            args.map_dir,
            args.backbone,
            args.encoder,
            args.out_dir,
            args.batch_size,
            args.workers,
        )
    else:
        clips = Clips(args.clips, args.features, args.encoders)
        if args.command == "distance-time":
            distance_time(clips, args.out)
        elif args.command == "structure":
            structure(clips, args.contrast, args.out)
        else:
            probes(clips, args.out)


if __name__ == "__main__":
    main()
