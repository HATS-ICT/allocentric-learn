"""Concept-ranking language probe (Sec. 5.6, Table 5, Fig. 7, Appendix J).

SigLIP2's frozen text encoder embeds 250 phrases (50 per group) under each of 43 singleton
templates. For 100 test clips per map, every frame's visual embedding is compared with every
phrase, frame similarities are averaged, and the phrases are ranked (1 = most similar). Ranks are
averaged over clips for the unadapted and the CECL vision encoder, and a phrase's change is its
unadapted minus its CECL mean rank, so a positive change means the phrase rose.

    python -m analysis.language_probe rank --map-dir <data_root>/mirage \
        --checkpoint <model.pt> --out ranks_mirage.csv
    python -m analysis.language_probe residualize --ranks ranks_mirage.csv \
        --out semantic_residuals.csv

``residualize`` writes the rank-controlled group change of every map-template pair (Table 5,
Fig. 7). The phrases and templates of Appendix J are read from ``analysis/prompts/``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
from pathlib import Path

import numpy as np
import polars as pl

log = logging.getLogger(__name__)

BACKBONE = "google/siglip2-base-patch16-224"
CLIPS, CLIP_SEED = 100, 42
GROUPS = ["self", "teammate", "enemy", "global", "spatial"]
PROMPTS = Path(__file__).resolve().parent / "prompts"


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def text_embeddings(model, processor, texts: list[str]):
    """Normalized pooled text embeddings of lowercased phrases, padded to 64 tokens."""
    import torch
    import torch.nn.functional as F

    lower = [t.lower() for t in texts]
    inputs = processor(text=lower, padding="max_length", max_length=64, return_tensors="pt")
    with torch.no_grad():
        return F.normalize(model.text_model(**inputs).pooler_output, dim=-1)


def sample_clips(map_dir: Path) -> list[dict]:
    """The 100 sampled test rows of the round split; each clip is the first teammate's view."""
    with open(map_dir / "labels" / "contrastive.csv", newline="", encoding="utf-8") as f:
        test = [r for r in csv.DictReader(f) if r["partition"] == "test"]
    random.seed(CLIP_SEED)
    return [test[i] for i in sorted(random.sample(range(len(test)), min(CLIPS, len(test))))]


def mean_ranks(map_dir: Path, processor, visions: dict, texts: dict) -> dict:
    """Mean rank of every phrase over the sampled clips, per (template, vision encoder)."""
    import torch
    import torch.nn.functional as F

    from allocentric.data import clip_path, load_clip

    ranks = {(key, name): [] for key in texts for name in visions}
    for row in sample_clips(map_dir):
        # As in the paper, a clip starts at the window's start_seconds in the round video.
        path = clip_path(map_dir, row["match_id"], row["teammate_0_id"], int(row["round_num"]))
        frames = load_clip(path, float(row["start_seconds"]))
        frames = [f.permute(1, 2, 0).numpy().astype(np.uint8) for f in frames]
        pixels = processor(images=frames, return_tensors="pt").pixel_values
        for name, vision in visions.items():
            with torch.no_grad():
                image = F.normalize(vision(pixel_values=pixels).last_hidden_state.mean(1), dim=-1)
            for key, text in texts.items():
                similarity = (image @ text.T).numpy().mean(0)
                r = np.empty(len(similarity), dtype=int)
                r[np.argsort(-similarity)] = np.arange(1, len(similarity) + 1)
                ranks[key, name].append(r)
    return {k: np.stack(v).mean(0) for k, v in ranks.items()}


def rank(map_dir: Path, checkpoint: Path, vocabulary: Path, templates: Path, out: Path) -> None:
    """Mean phrase ranks of one map under every template, for the unadapted and CECL encoder."""
    from transformers import AutoModel, AutoProcessor

    from allocentric.model import CECLModel

    concepts = read_csv(vocabulary)
    model = AutoModel.from_pretrained(BACKBONE).eval()
    processor = AutoProcessor.from_pretrained(BACKBONE)
    cecl = CECLModel.load(checkpoint)
    if cecl.config["backbone"] != "siglip2":
        raise ValueError(f"{checkpoint} holds {cecl.config['backbone']}, expected siglip2")
    texts = {
        t["key"]: text_embeddings(
            model, processor, [t["template"].format(concept=c["concept"]) for c in concepts]
        )
        for t in read_csv(templates)
    }
    visions = {"baseline": model.vision_model, "final": cecl.encoder.model.eval()}
    ranks = mean_ranks(map_dir, processor, visions, texts)
    rows = []
    for key in texts:
        baseline, final = ranks[key, "baseline"], ranks[key, "final"]
        rows += [
            {
                "map": map_dir.name,
                "template": key,
                "concept": c["concept"],
                "group": c["group"],
                "baseline_rank": float(b),
                "final_rank": float(f),
                "change": float(b - f),
            }
            for c, b, f in zip(concepts, baseline, final)
        ]
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out)
    log.info("wrote %s: %d templates x %d phrases", out, len(texts), len(concepts))


def stratify(baseline: np.ndarray, n: int) -> np.ndarray:
    """Equal-count strata of baseline rank."""
    strata = np.empty(len(baseline), dtype=int)
    for s, chunk in enumerate(np.array_split(np.argsort(baseline, kind="stable"), n)):
        strata[chunk] = s
    return strata


def residualize_cell(
    baseline: np.ndarray,
    change: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    degree: int = 2,
    n_strata: int = 5,
    permutations: int = 2000,
) -> list[dict]:
    """Group means of the change left after a quadratic fit on baseline rank, with a p value.

    The null redraws each group's members within baseline-rank strata, keeping its count per
    stratum. The p value is two-sided around the null mean, with a plus-one correction.
    """
    residual = change - np.polyval(np.polyfit(baseline, change, degree), baseline)
    r2 = 1.0 - residual.var() / change.var() if change.var() > 0 else float("nan")
    strata = stratify(baseline, n_strata)
    pools = {s: np.flatnonzero(strata == s) for s in range(n_strata)}
    rows = []
    for group in GROUPS:
        mask = groups == group
        counts = [(s, int((strata[mask] == s).sum())) for s in range(n_strata)]
        draws = np.empty(permutations)
        for b in range(permutations):
            picks = [rng.choice(pools[s], size=k, replace=False) for s, k in counts if k > 0]
            draws[b] = residual[np.concatenate(picks)].mean()
        observed, centre = float(residual[mask].mean()), draws.mean()
        extreme = np.abs(draws - centre) >= abs(observed - centre)
        rows.append(
            {
                "group": group,
                "raw_change": float(change[mask].mean()),
                "baseline_mean": float(baseline[mask].mean()),
                "residual_change": observed,
                "strat_p": float((extreme.sum() + 1) / (permutations + 1)),
                "null_sd": float(draws.std(ddof=1)),
                "baseline_r2": float(r2),
            }
        )
    return rows


def residualize(ranks: list[Path], templates: Path, out: Path, seed: int = 0) -> None:
    """Rank-controlled group changes of every map-template pair, in map and bank order."""
    order = {t["key"]: i for i, t in enumerate(read_csv(templates))}
    df = pl.concat([pl.read_csv(p) for p in ranks]).filter(pl.col("template").is_in(list(order)))
    cells = sorted(
        df.partition_by("map", "template", as_dict=True).items(),
        key=lambda kv: (kv[0][0], order[kv[0][1]]),
    )
    rng = np.random.default_rng(seed)
    rows = []
    for (map_name, template), cell in cells:
        cell = cell.sort("concept")
        for row in residualize_cell(
            cell["baseline_rank"].to_numpy().astype(float),
            cell["change"].to_numpy().astype(float),
            cell["group"].to_numpy(),
            rng,
        ):
            rows.append({"map": map_name, "template": template, **row})
    result = pl.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(out)
    for group in GROUPS:
        g = result.filter(pl.col("group") == group)
        log.info(
            "%s: residual change %+.2f, fell in %d and rose in %d of %d pairs, p < 0.05 in %d",
            group,
            g["residual_change"].mean(),
            (g["residual_change"] < 0).sum(),
            (g["residual_change"] > 0).sum(),
            g.height,
            (g["strat_p"] < 0.05).sum(),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rank", help="mean phrase ranks of one map")
    p.add_argument("--map-dir", type=Path, required=True, help="<data_root>/<map>")
    p.add_argument("--checkpoint", type=Path, required=True, help="SigLIP2 CECL model")
    p.add_argument("--vocabulary", type=Path, default=PROMPTS / "semantic_vocabulary.csv")
    p.add_argument("--templates", type=Path, default=PROMPTS / "semantic_templates.csv")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("residualize", help="rank-controlled group changes")
    p.add_argument("--ranks", type=Path, nargs="+", required=True, help="outputs of rank")
    p.add_argument("--templates", type=Path, default=PROMPTS / "semantic_templates.csv")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "rank":
        rank(args.map_dir, args.checkpoint, args.vocabulary, args.templates, args.out)
    else:
        residualize(args.ranks, args.templates, args.out)


if __name__ == "__main__":
    main()
