"""MovieLens tag genome (ml-20m): 1,128 tags x ~10k films, each cell = how strongly the tag applies (0..1).

Mapped onto the TMDB catalog through links.csv. The 324 MB CSV is parsed once and cached as data/movielens/genome.npz.
"""
from pathlib import Path

import numpy as np
import pandas as pd


class Genome:
    def __init__(self, data_dir: Path, pos: dict[int, int], n_catalog: int):
        d = Path(data_dir)
        cache = d / "genome.npz"
        if not cache.exists():
            raw_ml = Path(__file__).resolve().parents[2] / "data" / "movielens"
            src = raw_ml if (raw_ml / "genome-scores.csv").exists() else (d / "movielens")
            self._build(src, pos, cache)
        z = np.load(cache, allow_pickle=False)
        self.row = z["row"]  # catalog position -> genome row, -1 if the film has no genome
        self.rel = z["rel"]  # keep float16 in memory (~12 MB instead of 24.5 MB)
        self.tags = z["tags"].tolist()
        assert len(self.row) == n_catalog, "genome cache was built for a different catalog; delete genome.npz"
        self.films = np.flatnonzero(self.row >= 0)  # catalog positions that have a genome, in genome-row order
        assert (self.row[self.films] == np.arange(len(self.films))).all()

    @staticmethod
    def _build(d: Path, pos: dict[int, int], cache: Path):
        links = pd.read_csv(d / "links.csv", usecols=["movieId", "tmdbId"]).dropna()
        to_cat = {int(m): pos[int(t)] for m, t in zip(links.movieId, links.tmdbId) if int(t) in pos}
        tags = pd.read_csv(d / "genome-tags.csv").sort_values("tagId")
        s = pd.read_csv(d / "genome-scores.csv", dtype={"movieId": np.int32, "tagId": np.int16, "relevance": np.float32})
        s = s.sort_values(["movieId", "tagId"])
        n_tags = len(tags)
        movies = s.movieId.to_numpy()[::n_tags]
        assert len(s) == len(movies) * n_tags, "every genome film must have a score for every tag"
        rel = s.relevance.to_numpy().reshape(-1, n_tags)
        keep = [(i, to_cat[m]) for i, m in enumerate(movies) if m in to_cat]
        keep = sorted({c: i for i, c in keep}.items())  # one genome row per catalog film, ordered by catalog position
        row = np.full(len(pos), -1, np.int32)
        row[[c for c, _ in keep]] = np.arange(len(keep))
        np.savez_compressed(cache, row=row, rel=rel[[i for _, i in keep]].astype(np.float16), tags=tags.tag.to_numpy(str))

    def has(self, i: int) -> bool:
        return self.row[i] >= 0

    def top_tags(self, i: int, n: int) -> list[tuple[int, float]]:
        r = self.rel[self.row[i]].astype(np.float32)
        top = np.argsort(-r)[:n]
        return [(int(t), float(r[t])) for t in top]

    def tag_column(self, t: int) -> np.ndarray:
        """Relevance of one tag for every catalog film, -1 where the film has no genome."""
        out = np.full(len(self.row), -1.0, np.float32)
        out[self.films] = self.rel[:, t].astype(np.float32)
        return out
