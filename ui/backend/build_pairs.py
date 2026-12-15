"""
Build two new retrieval pair files for CineScore:
  1. ease_collaborative_pairs.parquet  — EASE closed-form item-to-item CF
  2. entity_pairs.parquet              — cast / director / keyword / franchise similarity
"""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[3]  # CineScore/
DATA_DIR = ROOT / "ui" / "backend" / "data"
ML_PATH = ROOT / "recommender_system" / "data" / "processed" / "movielens_user_history.csv"

# ---------------------------------------------------------------------------
# 0.  Shared helpers
# ---------------------------------------------------------------------------

def _split(s, sep="|"):
    return [x.strip() for x in str(s).split(sep) if x.strip()] if isinstance(s, str) else []


def _codes(lists: list[list[str]], width: int):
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
    """Vectorised pairwise overlap: a is (N, W), b is (N, W) → (N,) counts."""
    return ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).sum(axis=(1, 2)).astype(np.float32)


# ---------------------------------------------------------------------------
# 1.  Load catalog
# ---------------------------------------------------------------------------
print("Loading catalog...")
cat = pd.read_csv(DATA_DIR / "tmdb_catalog.csv")
N = len(cat)
print(f"  Catalog: {N} movies")
tmdb_ids = cat["tmdb_id"].to_numpy()
pos = {int(t): i for i, t in enumerate(tmdb_ids)}  # tmdb_id -> 0..N-1

# ---------------------------------------------------------------------------
# 2.  Build user-item matrix
# ---------------------------------------------------------------------------
print("\nBuilding user-item matrix...")

rows_all = []  # row (user) indices
cols_all = []  # col (item) indices
vals_all = []  # rating values

# --- KION ----------------------------------------------------------------
print("  Loading KION history...")
kion = pd.read_csv(DATA_DIR / "kion_user_history.csv",
                   usecols=["user_id", "tmdb_id", "preference_score"])
# Map tmdb_id -> item pos (drop unknowns)
kion["item_pos"] = kion["tmdb_id"].map(pos)
kion = kion.dropna(subset=["item_pos"])
kion["item_pos"] = kion["item_pos"].astype(np.int32)
# Encode users: use user_id directly (they are integers)
kion_user_ids = kion["user_id"].astype(int)
# build a compact user map for KION
kion_umap = {u: i for i, u in enumerate(kion_user_ids.unique())}
kion_user_rows = kion_user_ids.map(kion_umap).to_numpy(np.int32)
n_kion_users = len(kion_umap)

rows_all.append(kion_user_rows)
cols_all.append(kion["item_pos"].to_numpy(np.int32))
vals_all.append(kion["preference_score"].fillna(0.0).to_numpy(np.float32))
print(f"  KION: {len(kion):,} interactions, {n_kion_users:,} users")
del kion

# --- MovieLens -----------------------------------------------------------
print("  Loading MovieLens history (chunked)...")
ml_umap: dict[str, int] = {}
ml_rows_list = []
ml_cols_list = []
ml_vals_list = []
chunk_size = 1_000_000
n_ml_rows = 0
for chunk in pd.read_csv(ML_PATH, usecols=["user_id", "tmdb_id", "rating"],
                          chunksize=chunk_size):
    chunk["item_pos"] = chunk["tmdb_id"].map(pos)
    chunk = chunk.dropna(subset=["item_pos"])
    chunk["item_pos"] = chunk["item_pos"].astype(np.int32)
    # encode ML users
    for u in chunk["user_id"].unique():
        if u not in ml_umap:
            ml_umap[u] = len(ml_umap)
    ml_ur = chunk["user_id"].map(ml_umap).to_numpy(np.int32)
    ml_rows_list.append(ml_ur)
    ml_cols_list.append(chunk["item_pos"].to_numpy(np.int32))
    ml_vals_list.append((chunk["rating"].fillna(0.0) / 5.0).to_numpy(np.float32))
    n_ml_rows += len(chunk)
    print(f"    chunk processed: {n_ml_rows:,} rows so far", end="\r", flush=True)

n_ml_users = len(ml_umap)
print(f"\n  MovieLens: {n_ml_rows:,} interactions, {n_ml_users:,} users")

# Offset ML user rows by n_kion_users so namespaces don't overlap
ml_rows_arr = np.concatenate(ml_rows_list) + n_kion_users
ml_cols_arr = np.concatenate(ml_cols_list)
ml_vals_arr = np.concatenate(ml_vals_list)
del ml_rows_list, ml_cols_list, ml_vals_list

rows_all.append(ml_rows_arr)
cols_all.append(ml_cols_arr)
vals_all.append(ml_vals_arr)

rows_cat = np.concatenate(rows_all)
cols_cat = np.concatenate(cols_all)
vals_cat = np.concatenate(vals_all)
n_total_users = n_kion_users + n_ml_users

print(f"\nBuilding sparse CSR matrix ({n_total_users:,} users x {N} items)...")
X = sp.csr_matrix(
    (vals_cat, (rows_cat, cols_cat)),
    shape=(n_total_users, N),
    dtype=np.float32,
)
# aggregate duplicates by keeping max (csr_matrix sums by default; we build coo first to max-reduce)
X = X.maximum(sp.csr_matrix(X.shape, dtype=np.float32))  # deduplicate via tocsr (already done)
print(f"  X shape: {X.shape}, nnz: {X.nnz:,}")

# ---------------------------------------------------------------------------
# 3.  EASE closed-form
# ---------------------------------------------------------------------------
print("\nComputing EASE (G = X^T X)...")
# X^T @ X → (N x N) dense; N=9964 → ~800 MB float64 — fits in RAM
G = (X.T @ X).toarray().astype(np.float64)
print(f"  G shape: {G.shape}")

lambda_ = 250.0
G += lambda_ * np.eye(N, dtype=np.float64)

print("  Inverting G (may take a minute)...")
P = np.linalg.inv(G)

diag_P = np.diag(P)  # shape (N,)
B = P / (-diag_P[np.newaxis, :])      # B[j, i] = P[j,i] / (-P[i,i])
np.fill_diagonal(B, 0.0)

print(f"  B shape: {B.shape}, max: {B.max():.4f}, min: {B.min():.4f}")

# ---------------------------------------------------------------------------
# 4.  Build EASE pairs: top-100 neighbors per item
# ---------------------------------------------------------------------------
print("\nBuilding EASE pairs (top-100 per item)...")
TOP_K = 100

src_ids = []
cand_ids = []
scores = []

for i in range(N):
    col = B[:, i].copy()
    col[i] = -np.inf  # exclude self
    top_idx = np.argpartition(col, -TOP_K)[-TOP_K:]
    top_idx = top_idx[np.argsort(col[top_idx])[::-1]]
    # Keep only positive scores
    top_idx = top_idx[col[top_idx] > 0]
    if len(top_idx) == 0:
        continue
    top_scores = col[top_idx].astype(np.float32)
    # Clip to [0, 1]; normalize by column max if max > 1
    col_max = top_scores.max()
    if col_max > 1.0:
        top_scores = top_scores / col_max
    top_scores = np.clip(top_scores, 0.0, 1.0)

    src_ids.append(np.full(len(top_idx), tmdb_ids[i], dtype=np.int64))
    cand_ids.append(tmdb_ids[top_idx].astype(np.int64))
    scores.append(top_scores)

ease_df = pd.DataFrame({
    "source_tmdb_id": np.concatenate(src_ids).astype(np.int32),
    "candidate_tmdb_id": np.concatenate(cand_ids).astype(np.int32),
    "score": np.concatenate(scores).astype(np.float32),
})
out_ease = DATA_DIR / "ease_collaborative_pairs.parquet"
ease_df.to_parquet(out_ease, index=False)
print(f"  Saved {len(ease_df):,} rows → {out_ease}")

# ---------------------------------------------------------------------------
# 5.  Verify: top-5 neighbors for Iron Man and The Nun
# ---------------------------------------------------------------------------
print("\n--- Top-5 EASE neighbors ---")
for target_title in ["Iron Man", "The Nun"]:
    match = cat[cat["title"] == target_title]
    if match.empty:
        print(f"  {target_title!r} not found in catalog")
        continue
    tid = int(match.iloc[0]["tmdb_id"])
    if tid not in pos:
        print(f"  {target_title!r} not in pos map")
        continue
    idx = pos[tid]
    sub = ease_df[ease_df["source_tmdb_id"] == tid].sort_values("score", ascending=False).head(5)
    print(f"\n  {target_title} (tmdb_id={tid}):")
    for _, row in sub.iterrows():
        cname = cat.loc[cat["tmdb_id"] == row["candidate_tmdb_id"], "title"]
        cname = cname.iloc[0] if not cname.empty else "?"
        print(f"    {cname} (tmdb_id={int(row['candidate_tmdb_id'])}) score={row['score']:.4f}")

# ---------------------------------------------------------------------------
# 6.  Entity pairs
# ---------------------------------------------------------------------------
print("\n\nBuilding entity pairs...")

_STOP = {"the", "a", "an", "of", "and", "in", "to", "for",
         "part", "chapter", "vol", "ii", "iii", "iv", "2", "3", "4"}

def _title_tokens(t: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", str(t).lower())
    core = [w for w in words if w not in _STOP and len(w) > 1]
    return core if core else words

# Precompute arrays
print("  Building code arrays for cast, director, keywords, title tokens...")
cast_codes, cast_len = _codes([_split(c) for c in cat["tmdb_cast"]], 8)
kw_codes, kw_len = _codes([_split(k) for k in cat["tmdb_keywords"]], 10)
director_codes, _ = _codes([[str(x)] if isinstance(x, str) and str(x).strip() else []
                              for x in cat["tmdb_director"]], 1)
director_arr = director_codes[:, 0]  # shape (N,)
title_tok_codes, title_tok_len = _codes([_title_tokens(t) for t in cat["title"].astype(str)], 8)

# Collect results
e_src = []
e_cand = []
e_score = []

CHUNK = 200  # process CHUNK seed movies at a time (vectorised over all candidates)
print(f"  Scoring {N} x {N} pairs in chunks of {CHUNK} seeds...")

for start in range(0, N, CHUNK):
    end = min(start + CHUNK, N)
    batch = np.arange(start, end)  # shape (B,)
    B_size = len(batch)

    # Expand: (B, N) pair indices
    # src: (B,), cand: (N,)
    # We'll compute over all (B * N) pairs vectorised

    # Cast overlap normalised by max(len_i, len_j, 1)
    # cast_codes[batch]: (B, 8), cast_codes: (N, 8)
    # We need overlap for each (b, n) pair
    # Trick: for each seed b, compare its 8 slots against all N movies' 8 slots
    # cast_codes[batch]: (B, 8) → expand to (B, 1, 8) == (1, N, 8) → (B, N, 8, 8) is too large
    # Use the _overlap pattern: iterate over seeds
    # Better: build (B*N, 8) arrays then call _overlap row-wise
    b_idx = np.repeat(batch, N)       # (B*N,) seed indices
    n_idx = np.tile(np.arange(N), B_size)  # (B*N,) candidate indices

    # Cast
    ca_ov = _overlap(cast_codes[b_idx], cast_codes[n_idx])  # (B*N,)
    ca_denom = np.maximum(np.maximum(cast_len[b_idx], cast_len[n_idx]), 1.0)
    cast_norm = ca_ov / ca_denom  # (B*N,)

    # Director match (both non-empty: director_arr[i] >= 0)
    dir_match = ((director_arr[b_idx] == director_arr[n_idx]) &
                 (director_arr[b_idx] >= 0)).astype(np.float32)  # (B*N,)

    # Keyword overlap
    kw_ov = _overlap(kw_codes[b_idx], kw_codes[n_idx])  # (B*N,)
    kw_denom = np.maximum(np.maximum(kw_len[b_idx], kw_len[n_idx]), 1.0)
    kw_norm = kw_ov / kw_denom  # (B*N,)

    # Franchise boost: title Jaccard >= 0.4
    t_ov = _overlap(title_tok_codes[b_idx], title_tok_codes[n_idx])  # (B*N,)
    t_un = np.maximum(title_tok_len[b_idx] + title_tok_len[n_idx] - t_ov, 1.0)
    t_jaccard = t_ov / t_un
    franchise = (t_jaccard >= 0.4).astype(np.float32) * 0.5  # (B*N,)

    # Combined score
    score_flat = cast_norm + 1.5 * dir_match + 0.5 * kw_norm + franchise  # (B*N,)

    # Reshape to (B, N)
    score_mat = score_flat.reshape(B_size, N)
    # Zero out self-pairs
    for bi, si in enumerate(batch):
        score_mat[bi, si] = 0.0

    # For each seed: keep score > 0.1, top-100, normalise by max per seed
    for bi, si in enumerate(batch):
        row = score_mat[bi]
        mask = row > 0.1
        if not mask.any():
            continue
        cand_idx = np.where(mask)[0]
        cand_scores = row[cand_idx]
        # Top-100
        if len(cand_scores) > TOP_K:
            top_local = np.argpartition(cand_scores, -TOP_K)[-TOP_K:]
            cand_idx = cand_idx[top_local]
            cand_scores = cand_scores[top_local]
        # Normalise by max per seed
        mx = cand_scores.max()
        if mx > 0:
            cand_scores = cand_scores / mx
        e_src.append(np.full(len(cand_idx), tmdb_ids[si], dtype=np.int64))
        e_cand.append(tmdb_ids[cand_idx].astype(np.int64))
        e_score.append(cand_scores.astype(np.float32))

    if (start // CHUNK) % 10 == 0:
        pct = end / N * 100
        print(f"    {end}/{N} seeds done ({pct:.1f}%)", end="\r", flush=True)

print(f"\n  Done scoring all seeds.")

entity_df = pd.DataFrame({
    "source_tmdb_id": np.concatenate(e_src).astype(np.int32),
    "candidate_tmdb_id": np.concatenate(e_cand).astype(np.int32),
    "score": np.concatenate(e_score).astype(np.float32),
})
out_entity = DATA_DIR / "entity_pairs.parquet"
entity_df.to_parquet(out_entity, index=False)
print(f"  Saved {len(entity_df):,} rows → {out_entity}")

print("\n=== DONE ===")
print(f"ease_collaborative_pairs.parquet : {len(ease_df):,} rows")
print(f"entity_pairs.parquet             : {len(entity_df):,} rows")
