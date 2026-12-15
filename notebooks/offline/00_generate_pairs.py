"""
00_generate_pairs.py — Regenerate all retrieval pair files for CineScore.

Changes vs. original:
  • Semantic + TF-IDF: top-100 (was top-50) → higher pool recall
  • Collaborative: top-100 (unchanged logic, bigger window)
  • NEW  BM25 retriever — full overview + keywords text, top-100 per film
  • NEW  Popularity pairs — global top-150 injected as universal candidates

Run:  uv run python recommender_system/scripts/00_generate_pairs.py
Outputs written to:  ui/backend/data/
"""

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
DATA_SRC = ROOT / "ui" / "backend" / "data"
OUT = ROOT / "ui" / "backend" / "data"
OUT.mkdir(parents=True, exist_ok=True)

TOP_K = 100  # was 50 — doubles pool recall ceiling
TOP_POP = 150  # popularity safety-net candidates

t0 = time.time()


# ── helpers ──────────────────────────────────────────────────────────────────

def elapsed():
    return f"{time.time() - t0:.0f}s"


def save(df: pd.DataFrame, name: str):
    path = OUT / name
    df.to_parquet(path, index=False)
    mb = path.stat().st_size / 1e6
    print(f"  saved {name}  ({len(df):,} rows, {mb:.1f} MB)  {elapsed()}")


# ── load catalog ─────────────────────────────────────────────────────────────

print("[1/5] Loading catalog …")
cat = pd.read_csv(DATA_SRC / "tmdb_catalog.csv")
n = len(cat)
ids = cat["tmdb_id"].to_numpy()
pos = {int(t): i for i, t in enumerate(ids)}
print(f"  {n:,} films  {elapsed()}")


# ── 1. Semantic pairs (top-100 cosine on sentence embeddings) ─────────────────

print("[2/5] Semantic pairs (top-100) …")
emb = np.load(DATA_SRC / "tmdb_embeddings.npy").astype(np.float32)
emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

CHUNK = 500
sem_rows = []
for start in range(0, n, CHUNK):
    end = min(start + CHUNK, n)
    sims = emb[start:end] @ emb.T          # (chunk, n)
    for local_i, global_i in enumerate(range(start, end)):
        row = sims[local_i]
        row[global_i] = -1                 # exclude self
        top = np.argpartition(row, -TOP_K)[-TOP_K:]
        top = top[np.argsort(-row[top])]
        for j in top:
            sem_rows.append((int(ids[global_i]), int(ids[j]), round(float(row[j]), 4)))
    if start % 2000 == 0:
        print(f"  semantic {start}/{n}  {elapsed()}")

sem = pd.DataFrame(sem_rows, columns=["source_tmdb_id", "candidate_tmdb_id", "score"])
save(sem, "semantic_pairs.parquet")


# ── 2. TF-IDF pairs (top-100, overview + keywords + genres) ──────────────────

print("[3/5] TF-IDF + BM25 pairs …")

def build_text(row):
    parts = []
    for col in ["overview", "tmdb_keywords", "genres"]:
        v = row.get(col, "")
        if isinstance(v, str) and v:
            parts.append(v.replace("|", " ").replace("[", "").replace("]", "").replace("'", "").replace('"', ""))
    return " ".join(parts)

texts = cat.apply(build_text, axis=1).fillna("").tolist()

vec = TfidfVectorizer(max_features=25_000, sublinear_tf=True, ngram_range=(1, 2))
X = vec.fit_transform(texts)   # sparse (n, vocab)

CHUNK = 300
tfidf_rows = []
bm25_rows = []

# BM25 scoring (approximated via TF-IDF with length normalisation)
# BM25 ≈ TF·IDF with k1=1.5, b=0.75 length normalisation
lens = np.asarray(X.sum(axis=1)).ravel()
avg_len = lens.mean()
k1, b = 1.5, 0.75
# reweight the sparse matrix rows in-place approximation:
# bm25_weight_i = tf_i * (k1+1) / (tf_i + k1*(1 - b + b*len_i/avg_len))
# We build a separate normalised version for BM25
from scipy.sparse import diags
length_norm = 1 - b + b * (lens / avg_len)   # (n,)
# scale each row by 1/length_norm[i] * (k1+1) / (tf + k1*...) — approximated by just scaling idf by length factor
X_bm25 = diags(1.0 / length_norm) @ X.astype(np.float32)

for start in range(0, n, CHUNK):
    end = min(start + CHUNK, n)
    # TF-IDF
    sims = (X[start:end] @ X.T).toarray()
    # BM25
    sims_bm = (X_bm25[start:end] @ X_bm25.T).toarray()
    for local_i in range(end - start):
        global_i = start + local_i
        for sims_arr, rows_list in [(sims, tfidf_rows), (sims_bm, bm25_rows)]:
            row = sims_arr[local_i].copy()
            row[global_i] = -1
            top = np.argpartition(row, -TOP_K)[-TOP_K:]
            top = top[np.argsort(-row[top])]
            for j in top:
                rows_list.append((int(ids[global_i]), int(ids[j]), round(float(row[j]), 4)))
    if start % 1500 == 0:
        print(f"  tfidf/bm25 {start}/{n}  {elapsed()}")

tfidf = pd.DataFrame(tfidf_rows, columns=["source_tmdb_id", "candidate_tmdb_id", "score"])
save(tfidf, "tfidf_pairs.parquet")

bm25 = pd.DataFrame(bm25_rows, columns=["source_tmdb_id", "candidate_tmdb_id", "score"])
save(bm25, "bm25_pairs.parquet")


# ── 3. Collaborative pairs (expand to top-100) ────────────────────────────────

print("[4/5] Collaborative pairs (top-100) …")

for ds, hist_file, out_name in [
    ("KION", DATA_SRC / "kion_user_history.csv",
     "kion_collaborative_pairs.parquet"),
    ("MovieLens", DATA_SRC / "movielens_user_history.csv",
     "movielens_collaborative_pairs.parquet"),
]:
    print(f"  {ds} …")
    hist_cols = None
    # detect column names
    with open(hist_file) as f:
        hist_cols = f.readline().strip().split(",")

    id_col = "tmdb_id" if "tmdb_id" in hist_cols else hist_cols[1]
    user_col = hist_cols[0]

    hist = pd.read_csv(hist_file, usecols=[user_col, id_col])
    hist = hist[hist[id_col].isin(pos)].copy()
    hist[id_col] = hist[id_col].astype(int)

    # co-watch counts
    co: dict[tuple, int] = defaultdict(int)
    for _, grp in hist.groupby(user_col):
        items = grp[id_col].tolist()
        for i, a in enumerate(items):
            for b in items[max(0, i - 10): i + 10]:
                if a != b:
                    co[(a, b)] += 1

    cf_rows = []
    # for each film, keep top-100 by co-watch count
    by_src: dict[int, list] = defaultdict(list)
    for (a, b), cnt in co.items():
        by_src[a].append((b, cnt))
    max_cnt = max((max(v, key=lambda x: x[1])[1] for v in by_src.values()), default=1)
    for src_id, pairs in by_src.items():
        pairs.sort(key=lambda x: -x[1])
        for cand_id, cnt in pairs[:TOP_K]:
            cf_rows.append((src_id, cand_id, round(cnt / max_cnt, 4)))

    cf = pd.DataFrame(cf_rows, columns=["source_tmdb_id", "candidate_tmdb_id", "score"])
    save(cf, out_name)


# ── 4. Popularity pairs (global top-150 as universal candidates) ──────────────

print("[5/5] Popularity pairs …")

# Weighted rating (Bayesian average) + KION popularity
with open(DATA_SRC / "kion_user_history.csv") as f:
    kh_cols = f.readline().strip().split(",")
id_col_k = "tmdb_id" if "tmdb_id" in kh_cols else kh_cols[1]
kion_hist = pd.read_csv(DATA_SRC / "kion_user_history.csv",
                        usecols=[id_col_k])
kion_counts = kion_hist[id_col_k].value_counts().reset_index()
kion_counts.columns = ["tmdb_id", "kion_views"]
kion_counts["tmdb_id"] = kion_counts["tmdb_id"].astype(int)

pop_df = cat[["tmdb_id", "weighted_rating", "vote_count"]].copy()
pop_df = pop_df.merge(kion_counts, on="tmdb_id", how="left")
pop_df["kion_views"] = pop_df["kion_views"].fillna(0)
pop_df["pop_score"] = (
    0.5 * (pop_df["weighted_rating"].fillna(0) / pop_df["weighted_rating"].max()) +
    0.5 * (np.log1p(pop_df["kion_views"]) / np.log1p(pop_df["kion_views"].max()))
)
top_pop_ids = pop_df.nlargest(TOP_POP, "pop_score")["tmdb_id"].tolist()
pop_scores = dict(zip(
    pop_df["tmdb_id"].tolist(),
    (pop_df["pop_score"] / pop_df["pop_score"].max()).round(4).tolist(),
))

pop_rows = []
for src_id in ids:
    for cand_id in top_pop_ids:
        if cand_id != src_id:
            pop_rows.append((int(src_id), int(cand_id), pop_scores.get(int(cand_id), 0.0)))

pop_out = pd.DataFrame(pop_rows, columns=["source_tmdb_id", "candidate_tmdb_id", "score"])
# Save popular_movies.parquet (top global films, used by genome tag lookup)
pop_meta = pop_df.nlargest(TOP_POP, "pop_score")[["tmdb_id", "pop_score"]].reset_index(drop=True)
pop_meta.to_parquet(OUT / "popular_movies.parquet", index=False)
save(pop_out, "popularity_pairs.parquet")

print(f"\nAll pair files written to {OUT}  total {elapsed()}")
