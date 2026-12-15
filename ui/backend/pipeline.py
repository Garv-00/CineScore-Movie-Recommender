"""CineScore pipeline — debiased item-to-item retrievers + pairwise feature builder.

4 item-to-item retrievers (no global popularity injection):
  • semantic      semantic_pairs.parquet                 sentence-embedding cosine (top-100)
  • tfidf         tfidf_pairs.parquet                    TF-IDF keyword/overview cosine (top-100)
  • bm25          bm25_pairs.parquet                     BM25 full-text similarity (top-100)
  • collaborative kion_ / movielens_collaborative_pairs  co-watch similarity (top-100)

Features (20): strictly pairwise item-to-item similarity, aligned MovieLens Genome
tag cosine, franchise/title, studio, IDF-weighted genre, cast/keyword Jaccard,
director/language/decade match, and temporal/runtime proximity.
NO candidate-only popularity/vote features (prevents item-ID fingerprinting).
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

RETRIEVERS = {
    "semantic": ["semantic_pairs.parquet"],
    "tfidf":    ["tfidf_pairs.parquet"],
    "bm25":     ["bm25_pairs.parquet"],
    "cf_kion":  ["kion_collaborative_pairs.parquet"],
    "cf_ml":    ["movielens_collaborative_pairs.parquet"],
    "cf_ease":  ["ease_collaborative_pairs.parquet"],
    "entity":   ["entity_pairs.parquet"],
}

SOURCES = {
    "semantic":      ["semantic"],
    "tfidf":         ["tfidf", "entity"],
    "bm25":          ["bm25"],
    "collaborative": ["cf_kion", "cf_ml", "cf_ease"],
}

FEATURES = [
    # retriever scores
    "semantic", "tfidf", "bm25", "cf_kion", "cf_ml", "cf_ease", "entity",
    # retriever coverage — split into content vs CF so the ranker
    # can tell "found by 3 CF databases" from "found by 3 content signals"
    "n_sources",          # total unique retrievers that returned this candidate
    "n_content_sources",  # content-only: semantic + tfidf + bm25 + entity (0–4)
    "n_cf_sources",       # CF-only: cf_kion + cf_ml + cf_ease (0–3)
    "cf_only",            # 1 if candidate came EXCLUSIVELY from CF retrievers, else 0
    # dense story & aligned MovieLens Genome tag similarity
    "cosine", "tag_cosine",
    # franchise / title & studio similarity
    "title_sim", "company_overlap",
    # genre similarity (Jaccard + IDF-weighted cosine)
    "genre_jaccard", "genre_idf_cos",
    # cast & keyword similarity
    "keyword_overlap", "keyword_jaccard",
    "cast_overlap", "cast_jaccard",
    # director, language, temporal & runtime proximity
    "same_director", "same_language", "decade_match",
    "year_gap", "runtime_ratio",
    # reciprocal rank fusion across all retrievers
    "rrf",
    # content-signal RRF (semantic + tfidf + bm25 only, no CF contribution)
    "content_rrf",
]

_STOP = {"the", "a", "an", "of", "and", "in", "to", "for", "part", "chapter", "vol", "ii", "iii", "iv", "2", "3", "4"}


def _title_tokens(t: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", str(t).lower())
    core = [w for w in words if w not in _STOP and len(w) > 1]
    return core[:6] if core else words[:6]


def _codes(lists: list[list[str]], width: int) -> tuple[np.ndarray, np.ndarray]:
    vocab: dict[str, int] = {}
    out = np.full((len(lists), width), -1, dtype=np.int32)
    lens = np.zeros(len(lists), dtype=np.float32)
    for i, items in enumerate(lists):
        uniq = list(dict.fromkeys(items))[:width]
        lens[i] = float(len(uniq))
        for j, s in enumerate(uniq):
            out[i, j] = vocab.setdefault(s, len(vocab))
    return out, np.maximum(lens, 1.0)


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).sum(axis=(1, 2)).astype(np.float32)


def _split(s, sep="|"):
    return [x.strip() for x in str(s).split(sep) if x.strip()] if isinstance(s, str) else []


class Pipeline:
    def __init__(self, data_dir: Path):
        d = Path(data_dir)
        cat = pd.read_csv(d / "tmdb_catalog.csv")
        self.catalog = cat
        self.ids = cat["tmdb_id"].to_numpy()
        self.pos = {int(t): i for i, t in enumerate(self.ids)}
        self.titles = cat["title"].astype(str).tolist()
        self.years = cat["release_year"].fillna(0).astype(int).to_numpy()
        self.decades = cat["decade"].fillna(0).astype(int).to_numpy()

        emb = np.load(d / "tmdb_embeddings.npy").astype(np.float32)
        assert len(emb) == len(cat)
        self.emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

        genres = [ast.literal_eval(g) if isinstance(g, str) and g.startswith("[") else [] for g in cat["genres"]]
        self.genres = [list(g) for g in genres]
        vocab = sorted({x for g in genres for x in g})
        g_idx = {x: i for i, x in enumerate(vocab)}
        self.genre_mask = np.array([sum(1 << g_idx[x] for x in g) for g in genres], dtype=np.int64)

        # IDF-weighted genre vectors (rare genres carry higher weight than common Drama)
        g_mat = np.zeros((len(cat), len(vocab)), dtype=np.float32)
        for i, g in enumerate(genres):
            for x in g:
                g_mat[i, g_idx[x]] = 1.0
        df = np.maximum(g_mat.sum(axis=0), 1.0)
        idf = np.log((len(cat) + 1.0) / df) + 1.0
        g_idf = g_mat * idf
        g_norm = np.maximum(np.linalg.norm(g_idf, axis=1, keepdims=True), 1e-8)
        self.genre_idf = g_idf / g_norm

        self.keywords, self.kw_len = _codes([_split(k) for k in cat["tmdb_keywords"]], 10)
        self.cast, self.cast_len = _codes([_split(c) for c in cat["tmdb_cast"]], 8)
        self.companies, _ = _codes([_split(c) for c in cat.get("tmdb_production_companies", pd.Series([""] * len(cat)))], 4)
        self.title_tok, self.title_len = _codes([_title_tokens(t) for t in self.titles], 6)
        self.director, _ = _codes([[str(x)] if isinstance(x, str) else [] for x in cat["tmdb_director"]], 1)
        self.director = self.director[:, 0]
        self.language, _ = _codes([[str(x)] for x in cat["tmdb_original_language"]], 1)
        self.language = self.language[:, 0]
        self.runtime = cat["tmdb_runtime"].fillna(0).to_numpy(np.float32)

        self._data_dir = d
        self._kion_raw_pop: np.ndarray | None = None

        # Aligned 1128-dim MovieLens Genome tag vectors (normalized per movie)
        genome_path = d / "genome.npz"
        if not genome_path.exists():
            genome_path = d / "movielens" / "genome.npz"
        if genome_path.exists():
            z = np.load(genome_path, allow_pickle=False)
            self.tag_row = z["row"].astype(np.int32)
            rel = z["rel"].astype(np.float32)
            norms = np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-8)
            self.tag_rel = (rel / norms).astype(np.float16)
        else:
            self.tag_row = None
            self.tag_rel = None

        self._retriever_names = list(RETRIEVERS.keys())
        self._cand, self._pair_scores, self._src_start, self._src_end = self._load_pairs(d, len(cat))

    @property
    def kion_raw_pop(self) -> np.ndarray:
        """Lazy-loaded raw KION watch counts (used only by train_ranker.py)."""
        if self._kion_raw_pop is None:
            hist = pd.read_csv(self._data_dir / "kion_user_history.csv", usecols=["tmdb_id"])
            counts = hist["tmdb_id"].map(self.pos).dropna().astype(int).value_counts()
            pop = np.zeros(len(self.titles), np.float32)
            pop[counts.index.to_numpy()] = counts.to_numpy(np.float32)
            self._kion_raw_pop = pop
        return self._kion_raw_pop

    @property
    def pairs(self) -> pd.DataFrame:
        """Reconstruct full pairs DataFrame on demand (used only by train_ranker.py)."""
        counts = self._src_end - self._src_start
        src = np.repeat(np.arange(len(self.titles), dtype=np.int32), counts)
        data: dict[str, np.ndarray] = {"src": src, "cand": self._cand}
        for j, name in enumerate(self._retriever_names):
            col = self._pair_scores[:, j].astype(np.float32)
            data[name] = col
            data[f"in_{name}"] = (col > 0).astype(np.int8)
        return pd.DataFrame(data)

    def _load_pairs(self, d: Path, n_cat: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cache = d / "pairs_cache.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            return z["cand"], z["scores"], z["starts"], z["ends"]

        keys_list, ridx_list, vals_list = [], [], []
        for r_idx, (name, files) in enumerate(RETRIEVERS.items()):
            for f in files:
                p_path = d / f
                if not p_path.exists():
                    continue
                p = pd.read_parquet(p_path)
                src = p["source_tmdb_id"].map(self.pos)
                cand = p["candidate_tmdb_id"].map(self.pos)
                mask = src.notna() & cand.notna()
                s_arr = src[mask].to_numpy(np.int64)
                c_arr = cand[mask].to_numpy(np.int64)
                v_arr = p.loc[mask, "score"].to_numpy(np.float32)
                keep = s_arr != c_arr
                keys_list.append((s_arr[keep].astype(np.uint64) << 32) | c_arr[keep].astype(np.uint64))
                ridx_list.append(np.full(int(keep.sum()), r_idx, dtype=np.uint8))
                vals_list.append(v_arr[keep])

        all_keys = np.concatenate(keys_list)
        all_ridx = np.concatenate(ridx_list)
        all_vals = np.concatenate(vals_list)
        del keys_list, ridx_list, vals_list

        uniq_keys, inv = np.unique(all_keys, return_inverse=True)
        del all_keys

        scores = np.zeros((len(uniq_keys), len(self._retriever_names)), dtype=np.float32)
        np.maximum.at(scores, (inv, all_ridx), all_vals)
        del inv, all_ridx, all_vals

        src_arr = (uniq_keys >> 32).astype(np.int32)
        cand_arr = (uniq_keys & 0xFFFFFFFF).astype(np.int32)
        del uniq_keys

        counts = np.bincount(src_arr, minlength=n_cat)
        ends = np.cumsum(counts, dtype=np.int32)
        starts = ends - counts.astype(np.int32)
        np.savez(cache, cand=cand_arr, scores=scores, starts=starts, ends=ends)
        return cand_arr, scores, starts, ends

    def pool(self, seed_pos: int) -> pd.DataFrame:
        s, e = int(self._src_start[seed_pos]), int(self._src_end[seed_pos])
        n = e - s
        data: dict[str, np.ndarray] = {
            "src": np.full(n, seed_pos, dtype=np.int32),
            "cand": self._cand[s:e],
        }
        sc = self._pair_scores[s:e]
        for j, name in enumerate(self._retriever_names):
            col = sc[:, j]
            data[name] = col
            data[f"in_{name}"] = (col > 0).astype(np.int8)
        return pd.DataFrame(data)

    def features(self, src: np.ndarray, cand: np.ndarray, pool: pd.DataFrame) -> np.ndarray:
        n = len(src)
        out = np.empty((n, len(FEATURES)), np.float32)
        feat_idx = {f: i for i, f in enumerate(FEATURES)}

        for name in RETRIEVERS:
            raw_col = pool[name].to_numpy(np.float32) if name in pool.columns else np.zeros(n, np.float32)
            # Per-group max normalization puts cf_kion, cf_ml, cf_ease, semantic, tfidf, bm25, entity
            # on the exact same [0, 1] scale so no single database's raw score magnitude dominates.
            if n > 0:
                if "gid" in pool.columns:
                    gmax = pool.groupby("gid", sort=False)[name].transform("max").to_numpy(np.float32) if name in pool.columns else np.ones(n, np.float32)
                else:
                    gmax = np.full(n, float(raw_col.max()) if raw_col.max() > 0 else 1.0, dtype=np.float32)
                out[:, feat_idx[name]] = np.where(gmax > 0, raw_col / np.maximum(gmax, 1e-8), 0.0)
            else:
                out[:, feat_idx[name]] = raw_col

        out[:, feat_idx["n_sources"]] = pool[[f"in_{r}" for r in RETRIEVERS]].sum(axis=1).to_numpy(np.float32)

        # Decompose n_sources into content vs CF so the ranker can distinguish
        # "seen by 3 CF databases" (pure noise) from "seen by 3 content signals"
        content_retrievers = ["semantic", "tfidf", "bm25", "entity"]
        cf_retrievers      = ["cf_kion", "cf_ml", "cf_ease"]
        n_content = pool[[f"in_{r}" for r in content_retrievers]].sum(axis=1).to_numpy(np.float32)
        n_cf      = pool[[f"in_{r}" for r in cf_retrievers]].sum(axis=1).to_numpy(np.float32)
        out[:, feat_idx["n_content_sources"]] = n_content
        out[:, feat_idx["n_cf_sources"]]      = n_cf
        # cf_only = 1 when candidate has zero content-retriever hits (pure CF noise)
        out[:, feat_idx["cf_only"]] = (n_content == 0).astype(np.float32)

        for s in range(0, n, 100_000):
            e = slice(s, s + 100_000)
            se, ce = src[e], cand[e]
            out[e, feat_idx["cosine"]] = np.einsum("ij,ij->i", self.emb[se], self.emb[ce])
            out[e, feat_idx["genre_idf_cos"]] = np.einsum("ij,ij->i", self.genre_idf[se], self.genre_idf[ce])

            kw_ov = _overlap(self.keywords[se], self.keywords[ce])
            kw_un = np.maximum(self.kw_len[se] + self.kw_len[ce] - kw_ov, 1.0)
            out[e, feat_idx["keyword_overlap"]] = kw_ov
            out[e, feat_idx["keyword_jaccard"]] = kw_ov / kw_un

            ca_ov = _overlap(self.cast[se], self.cast[ce])
            ca_un = np.maximum(self.cast_len[se] + self.cast_len[ce] - ca_ov, 1.0)
            out[e, feat_idx["cast_overlap"]] = ca_ov
            out[e, feat_idx["cast_jaccard"]] = ca_ov / ca_un

            out[e, feat_idx["company_overlap"]] = _overlap(self.companies[se], self.companies[ce])

            t_ov = _overlap(self.title_tok[se], self.title_tok[ce])
            t_un = np.maximum(self.title_len[se] + self.title_len[ce] - t_ov, 1.0)
            out[e, feat_idx["title_sim"]] = t_ov / t_un

            if self.tag_rel is not None:
                rs = self.tag_row[se]
                rc = self.tag_row[ce]
                valid = (rs >= 0) & (rc >= 0)
                tc = np.zeros(len(se), dtype=np.float32)
                if valid.any():
                    a_tag = self.tag_rel[rs[valid]].astype(np.float32)
                    b_tag = self.tag_rel[rc[valid]].astype(np.float32)
                    tc[valid] = np.einsum("ij,ij->i", a_tag, b_tag)
                out[e, feat_idx["tag_cosine"]] = tc
            else:
                out[e, feat_idx["tag_cosine"]] = 0.0

        a, b = self.genre_mask[src], self.genre_mask[cand]
        union = np.bitwise_count(a | b)
        out[:, feat_idx["genre_jaccard"]] = np.where(union > 0, np.bitwise_count(a & b) / np.maximum(union, 1), 0)
        out[:, feat_idx["same_director"]] = (self.director[src] == self.director[cand]) & (self.director[src] >= 0)
        out[:, feat_idx["same_language"]] = self.language[src] == self.language[cand]
        out[:, feat_idx["decade_match"]] = (self.decades[src] == self.decades[cand]) & (self.decades[src] > 0)
        ys, yc = self.years[src], self.years[cand]
        raw_yg = np.where((ys > 0) & (yc > 0), np.abs(ys - yc), 40)
        # Coarse 5-year era buckets prevent trees from overfitting exact release-year windows (e.g. year_gap <= 1)
        out[:, feat_idx["year_gap"]] = (np.minimum(raw_yg, 40) // 5).astype(np.float32)
        rs_rt = np.maximum(self.runtime[src], 1.0)
        rc_rt = np.maximum(self.runtime[cand], 1.0)
        out[:, feat_idx["runtime_ratio"]] = np.where(
            (self.runtime[src] > 0) & (self.runtime[cand] > 0),
            np.abs(np.log(rc_rt / rs_rt)),
            1.0,
        )

        # RRF: Reciprocal Rank Fusion across all retrievers (group-aware for batch training)
        rrf = np.zeros(n, dtype=np.float32)
        content_rrf = np.zeros(n, dtype=np.float32)
        if n > 0:
            multi_group = "gid" in pool.columns
            if multi_group:
                grp_sizes = pool.groupby("gid", sort=False).size().to_numpy()
                grp_n = np.repeat(grp_sizes + 1.0, grp_sizes).astype(np.float32)
            for name in RETRIEVERS:
                col_scores = pool[name].to_numpy(np.float32) if name in pool.columns else np.zeros(n, np.float32)
                if multi_group:
                    ranks_r = pool.groupby("gid", sort=False)[name].rank(ascending=False, method="first").to_numpy(np.float32)
                    ranks_r[col_scores == 0.0] = grp_n[col_scores == 0.0]
                else:
                    order_r = np.argsort(-col_scores)
                    ranks_r = np.empty(n, dtype=np.float32)
                    ranks_r[order_r] = np.arange(1, n + 1, dtype=np.float32)
                    ranks_r[col_scores == 0.0] = float(n + 1)
                contrib = 1.0 / (60.0 + ranks_r)
                rrf += contrib
                # content_rrf accumulates only the 3 content retrievers (no CF)
                if name in ("semantic", "tfidf", "bm25"):
                    content_rrf += contrib
        rrf_max = len(RETRIEVERS) / 61.0
        content_rrf_max = 3.0 / 61.0
        out[:, feat_idx["rrf"]] = (rrf / rrf_max).astype(np.float32)
        out[:, feat_idx["content_rrf"]] = (content_rrf / content_rrf_max).astype(np.float32)
        return out
