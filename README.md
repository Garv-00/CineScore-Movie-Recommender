# CineScore

**Live App:** [cinescore-mu.vercel.app](https://cinescore-mu.vercel.app)

CineScore is a learning-to-rank movie recommender built on **~18M viewing interactions** and **9,964 TMDB-enriched movies**. Type any movie (with instant 0 ms autocomplete and typo tolerance) to get top-k recommendations scored by **7 item-to-item retrievers**, a **28-feature IPS-debiased LightGBM LambdaMART ranker**, and **MMR diversity re-ranking** — complete with plain-language reason badges, an interactive pipeline view, and a 2D PCA Candidate Web.

---

## Architecture & Recommender Pipeline

```mermaid
flowchart LR
    Q["Search Input<br/>(0ms Local + Fuzzy API)"] --> R1["Semantic<br/>(Sentence Embeddings)"]
    Q --> R2["TF-IDF + Entity<br/>(Keywords & Cast/Crew)"]
    Q --> R3["BM25<br/>(Full Plot Text)"]
    Q --> R4["Collaborative<br/>(KION + MovieLens + EASE)"]
    R1 & R2 & R3 & R4 --> P["Merged Candidate Pool<br/>(No Popularity Injection)"]
    P --> L["Debiased LambdaMART<br/>(28 Pairwise Features + CF Damping)"]
    L --> M["MMR Re-Ranking<br/>(lambda = 0.85)"]
    M --> O["Top-K Picks + Reason Badges<br/>& Candidate Web"]
```

### What's Inside
- **7 Retrievers across 4 UI Sources:** `semantic` (sentence-embedding cosine), `tfidf` + `entity` (keyword/metadata overlap), `bm25` (length-normalized plot match), and `collaborative` (`cf_kion`, `cf_ml`, `cf_ease`). No global popularity list is injected.
- **28 Pairwise Features:** Retriever scores, content-vs-CF source counts (`n_content_sources`, `n_cf_sources`, `cf_only`), Reciprocal Rank Fusion (`rrf`, `content_rrf`), dense story `cosine`, MovieLens Genome `tag_cosine`, franchise `title_sim`, studio/cast/director/keyword/genre overlap, and temporal/runtime proximity.
- **Triple Debiasing:**
  1. Balanced dual-database training (**50,000** train / **10,000** valid / **10,000** test groups split 50/50 between KION and MovieLens).
  2. Raw-count Inverse Propensity Scoring (`IPS = 1 / count^0.75`) per database.
  3. Zero candidate-only popularity/vote features (prevents item-ID fingerprinting) + pure-CF content-grounding damping.
- **Interactive UI:** Instant client-side search over all 9,964 titles, random seed movie on load, React Flow pipeline inspector, and a 2D PCA embedding map with MovieLens Genome tag heatmaps.

---

## Data Sources

| Dataset | Role | Size | Source |
|---|---|---:|---|
| **MovieLens** | User ratings & tag genome (`genome-scores`) | ~17.5M interactions | [grouplens.org/datasets/movielens](https://grouplens.org/datasets/movielens/) |
| **KION** | Streaming viewing history | ~480K interactions | [github.com/irsafilo/KION_DATASET](https://github.com/irsafilo/KION_DATASET) ([arXiv:2209.00325](https://arxiv.org/abs/2209.00325)) |
| **TMDB** | Base catalog enriched via API (cast, crew, budget, revenue) | 9,964 movies | [Kaggle TMDB 10000](https://www.kaggle.com/datasets/gazu468/tmdb-10000-movies-dataset) + [TMDB API](https://developer.themoviedb.org/) |

---

## Validation & Debiasing Benchmarks

Evaluated on **10,000** held-out balanced user groups (`52.94%` pool recall@100) and **500** random seeds for beyond-accuracy diversity:

```mermaid
xychart-beta
    title "Catalog Coverage @10 (%) vs Genre Alignment (x100) across 500 Seeds"
    x-axis ["LambdaMART (46 trees)", "EASE Only", "Collab Only"]
    y-axis "Score (%)" 0 --> 50
    bar [36.78, 31.29, 29.36]
    bar [42.59, 38.70, 37.91]
```

| Model | IPS NDCG@10 | IPS Recall@10 | Catalog Coverage@10 | Max Item Share@10 | Genre Jaccard@10 |
|---|---:|---:|---:|---:|---:|
| **LambdaMART (28 features)** | `0.0868` | `0.1500` | **36.78%** (3,665 movies) | **0.0018** | **0.4259** |
| **EASE only** (`cf_ease`) | **0.0893** | **0.1565** | 31.29% (3,118 movies) | 0.0026 | 0.3870 |
| **Collab only** | 0.0806 | 0.1524 | 29.36% (2,925 movies) | 0.0106 | 0.3791 |
| **Semantic only** | 0.0347 | 0.0538 | — | — | — |

- **What LambdaMART buys:** **+17.5% to +25.3%** broader catalog coverage than pure CF, **5.9× lower** single-item concentration than `collab_only`, higher genre coherence, and graceful fallback for sparse-CF titles.
- **Franchise sanity checks (top-10 hits):** *Iron Man* (`3/3`), *Toy Story* (`3/3`), *The Dark Knight* (`2/2`), *The Nun* (`2/3`).

---

## Run & Train Locally

### 1. Prerequisites & Install
- **Python 3.13+** (`uv` or `pip`) and **Node.js 20.19+**

```bash
git clone https://github.com/Garv-00/-CineScore-TMDB_Based_Movie_Recommender.git
cd -CineScore-TMDB_Based_Movie_Recommender

# Python dependencies (uv or pip)
uv sync
# or: pip install -r ui/backend/requirements.txt

# Frontend dependencies
cd ui/frontend && npm install
```

### 2. Place Data & Optional Training
Large datasets and trained artifacts are excluded from Git. Place your processed catalog, embeddings, pair parquets, and `ranker.txt` under `ui/backend/data/` (or set `CINESCORE_DATA_DIR`).

To rebuild retriever pairs or retrain the ranker from processed data:

```bash
cd ui/backend
python build_pairs.py      # Builds semantic, TF-IDF, BM25, EASE & entity parquets
python train_ranker.py     # Trains 28-feature LambdaMART & writes model/metrics.json
```

### 3. Start Locally

```bash
# Terminal 1 — Backend API
cd ui/backend
uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend UI (proxies /api -> localhost:8000)
cd ui/frontend
npm run dev
```

---

## Cloud Deployment (Vercel + AWS EC2)

To keep the recommender online 24/7 with zero cold-start sleep:

- **Backend (AWS EC2 `t3.micro`, Ubuntu + Elastic IP):**
  - Compacted pair lookup tables into pre-baked NumPy arrays (`pairs_cache.npz`) and kept Genome tags in `float16`, reducing runtime memory to **~393–402 MiB RSS** (down from ~663 MiB peak).
  - Packaged as an API-only Python 3.13 Docker container (with `libgomp1` for LightGBM), backed by a 1 GB swapfile and `--restart unless-stopped` on port `8001`.
- **Frontend (Vercel):**
  - React + Vite SPA deployed at **[cinescore-mu.vercel.app](https://cinescore-mu.vercel.app)** with Vercel rewrites proxying `/api/*` directly to the EC2 Elastic IP.

---

## Bonus: Power BI Report

The repository also includes a 6-page stakeholder dashboard (`CineScore_Report.pbix`) built on a star schema (`dim_movies`, `fact_movie_metrics`, crew/genre bridges, KION streaming, and MovieLens genome tables) across **43,414 titles**:
- **$677.9B** total box office on **$224.1B** budget (**$453.7B** net profit; Family & Animation lead ROI at `1.93` and `1.86`).
- **567.6K** active streamers (`56.75%` series vs. `43.25%` films; **109-minute** average watch duration).
- **21-year** overall viewership half-life (exceeding **100 years** for Family titles).
