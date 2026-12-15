"""Name resolution and the embedding map, ported from recommender_system/scripts/03_interactive.py.

Same behaviour as the CLI: normalize the title, score every catalog title (exact 1.0, substring 0.9, else
SequenceMatcher ratio), pick above 0.85, suggest above 0.5.
"""
import os
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

EXACT, SUGGEST = 0.85, 0.5
DATA_DIR = Path(os.environ.get("CINESCORE_DATA_DIR", Path(__file__).parent / "data"))


def normalize_title(title: str) -> str:
    title = re.sub(r"\s+", " ", title.lower()).strip()
    return title.replace("-", " ")


def title_score(query_norm: str, title_norm: str) -> tuple[float, str]:
    if query_norm == title_norm:
        return 1.0, "exact"
    # CLI also accepts any title inside the query, so 1-letter films ("X", "Z") matched every query with that letter;
    # here a title inside the query must cover at least half of it.
    if query_norm in title_norm or (title_norm in query_norm and 2 * len(title_norm) >= len(query_norm)):
        return 0.9, "substring"
    return SequenceMatcher(None, query_norm, title_norm).ratio(), "fuzzy"


class Engine:
    def __init__(self, ids: np.ndarray, titles: list[str], years: np.ndarray, emb: np.ndarray):
        self.ids, self.titles, self.years = ids, titles, years
        self.norm_titles = [normalize_title(t) for t in titles]
        self.emb = emb
        self.points = self._project_2d()

    def movie(self, i: int) -> dict:
        return {"index": i, "id": int(self.ids[i]), "title": self.titles[i], "year": int(self.years[i])}

    def candidates(self, query: str, n: int = 5) -> list[dict]:
        """Same top-n as scoring every title (checked in test_api.py), but skips titles whose cheap upper bound
        (SequenceMatcher.quick_ratio) can't reach the current n-th best: ~10x faster."""
        q = normalize_title(query)
        key = lambda s: (s[0], self.ids[s[2]])  # noqa: E731  CLI sorts (score, id) descending: ties go to the higher id
        top: list[tuple[float, str, int]] = []
        fuzzy = []
        for i, t in enumerate(self.norm_titles):
            if q == t or q in t or (t in q and 2 * len(t) >= len(q)):
                top.append((*title_score(q, t), i))
            else:
                fuzzy.append((2 * min(len(q), len(t)) / max(len(q) + len(t), 1), i))  # real_quick_ratio bound
        top.sort(key=key, reverse=True)
        top = top[:n]
        fuzzy.sort(reverse=True)
        sm = SequenceMatcher(None, q)
        for bound, i in fuzzy:
            floor = top[-1][0] if len(top) >= n else -1.0
            if bound < floor:
                break
            sm.set_seq2(self.norm_titles[i])
            if sm.quick_ratio() < floor:
                continue
            r = sm.ratio()
            if r >= floor:
                top.append((r, "fuzzy", i))
                top.sort(key=key, reverse=True)
                top = top[:n]
        return [{**self.movie(i), "score": round(s, 4), "kind": kind} for s, kind, i in top]

    def _project_2d(self) -> np.ndarray:
        # PCA to 2-D for the map; a projection, so on-screen distance only roughly follows cosine.
        centered = self.emb - self.emb.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        xy = centered @ vt[:2].T
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        return np.round((xy - lo) / np.maximum(hi - lo, 1e-8), 4)  # 0..1 in both axes
