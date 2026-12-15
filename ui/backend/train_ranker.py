"""
train_ranker.py — Cross-database debiased LambdaMART ranker + real-world validation.

Fixes all three sources of bias:
  1. Balanced dual-database training (50% KION next-watch + 50% MovieLens next-watch)
     so neither database hijacks the ranker.
  2. True raw-count Inverse Propensity Scoring (IPS = 1 / count^0.75) per database,
     replacing the broken 1/sqrt(log1p(count)) that failed to downweight homepage hits.
  3. Zero candidate-only popularity/vote features in pipeline.py, preventing trees
     from fingerprinting specific hit movies by their exact vote_count / vote_average.

Real-world validation suite:
  • Cross-database held-out accuracy: KION Test, MovieLens Test, Combined Balanced Test
  • Baselines comparison: semantic, TF-IDF, BM25, collaborative
  • Beyond-accuracy debiasing metrics (500 random seeds):
      Catalog Coverage@10, Aggregate Diversity, Gini Index@10,
      Max Item Share@10, Shannon Entropy@10, Genre Consistency@10, Tag Cosine@10
  • Franchise / Semantic sanity checks

Run:  python ui/backend/train_ranker.py
"""

import json
import time
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pipeline import FEATURES, Pipeline

DATA_DIR = Path(__file__).parent / "data"
ML_HIST_PATH = DATA_DIR / "movielens_user_history.csv"
MODEL_DIR = DATA_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PER_DB = 25_000   # 25k KION + 25k MovieLens = 50k balanced train groups
EVAL_PER_DB  =  5_000   #  5k KION +  5k MovieLens = 10k balanced valid/test groups


def build_kion_groups(p: Pipeline) -> pd.DataFrame:
    test = pd.read_csv(DATA_DIR / "kion_test.csv", usecols=["user_id", "tmdb_id", "preference_score"])
    hist = pd.read_csv(DATA_DIR / "kion_user_history.csv", usecols=["user_id", "tmdb_id", "last_watch_dt"])
    hist = hist[hist.tmdb_id.isin(p.pos)].sort_values(["user_id", "last_watch_dt"])
    test = test[test.tmdb_id.isin(p.pos)].drop_duplicates("user_id")
    hist = hist.merge(test[["user_id", "tmdb_id"]], on="user_id", suffixes=("", "_t"))
    hist = hist[hist.tmdb_id != hist.tmdb_id_t]
    seed = hist.groupby("user_id").tail(1)[["user_id", "tmdb_id"]].rename(columns={"tmdb_id": "seed_id"})
    g = seed.merge(test, on="user_id")
    g["src"]    = g.seed_id.map(p.pos).astype(np.int32)
    g["target"] = g.tmdb_id.map(p.pos).astype(np.int32)
    g["grade"] = np.select(
        [g.preference_score >= 0.8, g.preference_score >= 0.5],
        [3, 2],
        default=1,
    ).astype(np.int32)
    g["db"] = "kion"
    g["uid_num"] = pd.factorize(g["user_id"])[0]
    g["split"] = np.select(
        [g.uid_num % 10 < 8, g.uid_num % 10 == 8],
        ["train", "valid"],
        "test",
    )
    return g[["src", "target", "grade", "db", "split"]]


def build_movielens_groups(p: Pipeline, max_users: int = 60_000) -> pd.DataFrame:
    test = pd.read_csv(DATA_DIR / "movielens_test.csv", usecols=["user_id", "tmdb_id", "rating"])
    test = test[test.tmdb_id.isin(p.pos) & (test.rating >= 3.5)].drop_duplicates("user_id")
    rng = np.random.default_rng(42)
    if len(test) > max_users:
        test = test.iloc[rng.permutation(len(test))[:max_users]]
    keep_users = set(test["user_id"])

    # Stream movielens_user_history.csv in chunks to keep memory & load time low
    chunks = []
    for chunk in pd.read_csv(
        ML_HIST_PATH,
        usecols=["user_id", "tmdb_id", "rating", "timestamp"],
        chunksize=1_000_000,
    ):
        sub = chunk[chunk["user_id"].isin(keep_users) & chunk["tmdb_id"].isin(p.pos) & (chunk["rating"] >= 3.5)]
        if len(sub):
            chunks.append(sub)
    hist = pd.concat(chunks, ignore_index=True)
    hist = hist.merge(test[["user_id", "tmdb_id"]], on="user_id", suffixes=("", "_t"))
    hist = hist[hist.tmdb_id != hist.tmdb_id_t]
    hist = hist.sort_values(["user_id", "rating", "timestamp"])
    seed = hist.groupby("user_id").tail(1)[["user_id", "tmdb_id"]].rename(columns={"tmdb_id": "seed_id"})
    g = seed.merge(test, on="user_id")
    g["src"]    = g.seed_id.map(p.pos).astype(np.int32)
    g["target"] = g.tmdb_id.map(p.pos).astype(np.int32)
    g["grade"] = np.select(
        [g.rating >= 4.5, g.rating >= 4.0],
        [3, 2],
        default=1,
    ).astype(np.int32)
    g["db"] = "movielens"
    g["uid_num"] = pd.factorize(g["user_id"])[0]
    g["split"] = np.select(
        [g.uid_num % 10 < 8, g.uid_num % 10 == 8],
        ["train", "valid"],
        "test",
    )
    return g[["src", "target", "grade", "db", "split"]]


def rows_for(p: Pipeline, groups: pd.DataFrame):
    r = groups.reset_index(drop=True).rename_axis("gid").reset_index().merge(p.pairs, on="src")
    r = r.sort_values("gid", kind="stable").reset_index(drop=True)
    X = p.features(r.src.to_numpy(), r.cand.to_numpy(), r)
    y = np.where(r.cand == r.target, r.grade, 0).astype(np.int32)
    return r, X, y


def evaluate(r: pd.DataFrame, n_groups: int, scores: np.ndarray, k: int = 10, weights: np.ndarray | None = None) -> dict:
    if n_groups == 0 or len(r) == 0:
        return {"ndcg@10": 0.0, "recall@10": 0.0, "mrr": 0.0}
    df = pd.DataFrame({"gid": r.gid.to_numpy(), "s": scores, "hit": (r.cand == r.target).to_numpy()})
    df["rank"] = df.groupby("gid")["s"].rank(ascending=False, method="first")
    hits = df[df.hit]
    ranks = hits["rank"].to_numpy()
    if weights is not None:
        w = weights[hits["gid"].to_numpy()]
        w_sum = float(w.sum()) if len(w) else 1.0
        ndcg = float((w * np.where(ranks <= k, 1 / np.log2(ranks + 1), 0)).sum() / max(w_sum, 1e-8))
        rec  = float((w * (ranks <= k)).sum() / max(w_sum, 1e-8))
        mrr  = float((w * (1 / ranks)).sum() / max(w_sum, 1e-8))
    else:
        ndcg = float(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0).sum() / n_groups)
        rec  = float((ranks <= k).sum() / n_groups)
        mrr  = float((1 / ranks).sum() / n_groups)
    return {
        "ndcg@10":   round(ndcg, 4),
        "recall@10": round(rec, 4),
        "mrr":       round(mrr, 4),
    }


def gini_index(counts: np.ndarray) -> float:
    if counts.sum() == 0:
        return 0.0
    s = np.sort(counts.astype(np.float64))
    n = len(s)
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)


def beyond_accuracy_eval(p: Pipeline, model: lgb.Booster, n_seeds: int = 500, k: int = 10) -> dict:
    """Real-world debiasing & diversity validation across diverse seed movies."""
    rng = np.random.default_rng(123)
    seeds = rng.choice(len(p.titles), size=min(n_seeds, len(p.titles)), replace=False)
    item_counts = np.zeros(len(p.titles), dtype=np.int64)
    genre_sims = []
    tag_sims = []
    f_idx = {f: i for i, f in enumerate(FEATURES)}

    used_seeds = 0
    for s in seeds:
        pool = p.pool(int(s))
        if len(pool) < k:
            continue
        used_seeds += 1
        X = p.features(np.full(len(pool), s), pool.cand.to_numpy(), pool)
        scores = model.predict(X, num_iteration=model.best_iteration)
        top = np.argsort(-scores)[:k]
        cands = pool.cand.to_numpy()[top]
        for c in cands:
            item_counts[int(c)] += 1
        genre_sims.append(float(X[top, f_idx["genre_jaccard"]].mean()))
        tag_sims.append(float(X[top, f_idx["tag_cosine"]].mean()))

    total_recs = int(item_counts.sum())
    probs = item_counts[item_counts > 0] / max(total_recs, 1)
    entropy = float(-np.sum(probs * np.log2(probs))) if len(probs) else 0.0
    top_idx = int(np.argmax(item_counts))
    return {
        "seeds_evaluated":     used_seeds,
        "unique_items@10":     int((item_counts > 0).sum()),
        "catalog_coverage@10": round(float((item_counts > 0).sum() / len(p.titles)), 4),
        "gini_index@10":       round(gini_index(item_counts), 4),
        "shannon_entropy@10":  round(entropy, 3),
        "max_item_share@10":   round(float(item_counts[top_idx] / max(used_seeds, 1)), 4),
        "most_frequent_item":  p.titles[top_idx],
        "mean_genre_jaccard":  round(float(np.mean(genre_sims)), 4),
        "mean_tag_cosine":     round(float(np.mean(tag_sims)), 4),
    }


def franchise_sanity_check(p: Pipeline, model: lgb.Booster) -> dict:
    """Verify franchise & semantic consistency on canonical queries."""
    checks = {
        "The Nun":         ["The Nun II", "The Conjuring", "Annabelle"],
        "Iron Man":        ["Iron Man 2", "Iron Man 3", "The Avengers"],
        "Toy Story":       ["Toy Story 2", "Toy Story 3", "Toy Story 4"],
        "The Dark Knight": ["Batman Begins", "The Dark Knight Rises"],
    }
    out = {}
    for q, expected in checks.items():
        if q not in p.titles:
            continue
        s = p.titles.index(q)
        pool = p.pool(s)
        X = p.features(np.full(len(pool), s), pool.cand.to_numpy(), pool)
        scores = model.predict(X, num_iteration=model.best_iteration)
        top10 = [p.titles[int(pool.cand.iat[j])] for j in np.argsort(-scores)[:10]]
        hits = [e for e in expected if any(e in t for t in top10)]
        out[q] = {
            "top5": top10[:5],
            "expected_hits_in_top10": f"{len(hits)}/{len(expected)}",
        }
    return out


def main():
    t0 = time.time()
    print("=" * 72)
    print("CineScore Ranker — Cross-Database Debiased Training & Validation")
    print(f"Features ({len(FEATURES)}): {FEATURES}")
    print("=" * 72)

    p = Pipeline(DATA_DIR)
    g_kion = build_kion_groups(p)
    g_ml = build_movielens_groups(p)
    print(f"Groups built: KION={len(g_kion):,}  MovieLens={len(g_ml):,}  ({time.time() - t0:.1f}s)")

    rng = np.random.default_rng(42)
    parts = {}
    for split, cap in [("train", TRAIN_PER_DB), ("valid", EVAL_PER_DB), ("test", EVAL_PER_DB)]:
        sk = g_kion[g_kion.split == split]
        sm = g_ml[g_ml.split == split]
        sk = sk.iloc[rng.permutation(len(sk))[:cap]]
        sm = sm.iloc[rng.permutation(len(sm))[:cap]]
        parts[split] = pd.concat([sk, sm], ignore_index=True)

    print({s: len(g) for s, g in parts.items()}, f"balanced groups  {time.time() - t0:.1f}s")

    # Compute raw target counts per database for TRUE IPS debiasing
    kion_target_counts = np.bincount(g_kion["target"].to_numpy(), minlength=len(p.titles)).astype(np.float32)
    ml_target_counts   = np.bincount(g_ml["target"].to_numpy(), minlength=len(p.titles)).astype(np.float32)

    data = {s: rows_for(p, g) for s, g in parts.items()}
    pool_recall = {
        s: round(float((d[0]["cand"] == d[0]["target"]).sum() / len(parts[s])), 4)
        for s, d in data.items() if len(d[0]) > 0
    }
    print("pool recall", pool_recall, f"{time.time() - t0:.1f}s")

    def dataset(split, ref=None, ips_weight=False):
        r, X, y = data[split]
        keep = r.gid.isin(r.gid[y > 0])
        rk = r[keep]
        sizes = rk.groupby("gid", sort=False).size().to_numpy()
        w = None
        if ips_weight:
            grp_meta = rk.groupby("gid", sort=False)[["target", "db"]].first()
            tgt = grp_meta["target"].to_numpy()
            is_kion = (grp_meta["db"] == "kion").to_numpy()
            raw_cnt = np.where(is_kion, kion_target_counts[tgt], ml_target_counts[tgt])
            # True IPS on raw counts (power 0.75, floored at 5)
            row_w = 1.0 / (np.maximum(raw_cnt, 5.0) ** 0.75)
            row_w = row_w / row_w.mean()
            w = np.repeat(row_w, sizes).astype(np.float32)
        return lgb.Dataset(X[keep], y[keep], group=sizes, weight=w,
                           feature_name=FEATURES, reference=ref, free_raw_data=False)

    train_ds = dataset("train", ips_weight=True)
    valid_ds = dataset("valid", train_ds, ips_weight=False)

    params = {
        "objective":                   "lambdarank",
        "metric":                      "ndcg",
        "ndcg_eval_at":                [10],
        "learning_rate":               0.05,
        "num_leaves":                  31,
        "max_depth":                   6,
        "min_data_in_leaf":            200,
        "feature_fraction":            0.75,
        "bagging_fraction":            0.8,
        "bagging_freq":                1,
        "lambda_l2":                   8.0,
        "lambdarank_truncation_level": 20,
        "verbose":                     -1,
        "seed":                        42,
        "num_threads":                 -1,
    }
    model = lgb.train(
        params, train_ds,
        num_boost_round=600,
        valid_sets=[valid_ds],
        callbacks=[lgb.early_stopping(40), lgb.log_evaluation(50)],
    )

    r_test, X_test, _ = data["test"]
    scores_test = model.predict(X_test, num_iteration=model.best_iteration)
    col = {f: X_test[:, i] for i, f in enumerate(FEATURES)}

    # Split test evaluation by database + combined + IPS-debiased test
    kion_mask = (r_test["db"] == "kion").to_numpy()
    ml_mask   = (r_test["db"] == "movielens").to_numpy()
    n_kion = int((parts["test"]["db"] == "kion").sum())
    n_ml   = int((parts["test"]["db"] == "movielens").sum())

    test_raw_cnt = np.where(
        (parts["test"]["db"] == "kion").to_numpy(),
        kion_target_counts[parts["test"]["target"].to_numpy()],
        ml_target_counts[parts["test"]["target"].to_numpy()],
    )
    ips_test_w = 1.0 / np.sqrt(np.maximum(test_raw_cnt, 5.0))

    cf_max = np.maximum.reduce([col["cf_kion"], col["cf_ml"], col["cf_ease"]])
    results = {
        "combined_balanced": {
            "LambdaMART":       evaluate(r_test, len(parts["test"]), scores_test),
            "semantic_only":    evaluate(r_test, len(parts["test"]), col["semantic"]),
            "tfidf_only":       evaluate(r_test, len(parts["test"]), col["tfidf"]),
            "bm25_only":        evaluate(r_test, len(parts["test"]), col["bm25"]),
            "ease_only":        evaluate(r_test, len(parts["test"]), col["cf_ease"]),
            "collab_only":      evaluate(r_test, len(parts["test"]), cf_max),
        },
        "ips_debiased_test": {
            "LambdaMART":       evaluate(r_test, len(parts["test"]), scores_test, weights=ips_test_w),
            "ease_only":        evaluate(r_test, len(parts["test"]), col["cf_ease"], weights=ips_test_w),
            "collab_only":      evaluate(r_test, len(parts["test"]), cf_max, weights=ips_test_w),
            "semantic_only":    evaluate(r_test, len(parts["test"]), col["semantic"], weights=ips_test_w),
        },
        "kion_test":      evaluate(r_test[kion_mask], n_kion, scores_test[kion_mask]),
        "movielens_test": evaluate(r_test[ml_mask], n_ml, scores_test[ml_mask]),
    }

    print("\n--- Offline Ranking Accuracy (Unweighted) ---")
    for name, m in results["combined_balanced"].items():
        print(f"  {name:18s} {m}")
    print(f"  {'kion_test':18s} {results['kion_test']}")
    print(f"  {'movielens_test':18s} {results['movielens_test']}")
    print("\n--- IPS-Debiased Test Accuracy (Real-World Unbiased Eval) ---")
    for name, m in results["ips_debiased_test"].items():
        print(f"  {name:18s} {m}")

    debias_metrics = beyond_accuracy_eval(p, model, n_seeds=500, k=10)
    print("\n--- Beyond-Accuracy / Debiasing Validation (500 seeds) ---")
    for k_m, v_m in debias_metrics.items():
        print(f"  {k_m:22s}: {v_m}")

    sanity = franchise_sanity_check(p, model)
    print("\n--- Franchise & Semantic Sanity Check ---")
    for q, info in sanity.items():
        print(f"  {q:16s} ({info['expected_hits_in_top10']}): {info['top5']}")

    model.save_model(str(MODEL_DIR / "ranker.txt"), num_iteration=model.best_iteration)
    gain = model.feature_importance("gain")
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "task":            "Cross-database debiased item-to-item ranking",
        "users":           {s: len(g) for s, g in parts.items()},
        "pool_recall":     pool_recall,
        "test":            results,
        "beyond_accuracy": debias_metrics,
        "sanity_checks":   sanity,
        "best_iteration":  model.best_iteration,
        "trees":           model.num_trees(),
        "importance_gain": {
            f: round(float(v), 1)
            for f, v in sorted(zip(FEATURES, gain), key=lambda x: -x[1])
        },
    }, indent=2))
    print(f"\nSaved to {MODEL_DIR}  ({time.time() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
