"""
STEP 5: PERSONALIZED NEWS RECOMMENDATION
News Analytics & Personalized Recommendation System (MIND-small dataset)

What this script does:
  1. Trains the Hybrid Recommender (recommender.py):
       Content-based (TF-IDF + cosine) + Collaborative (SVD) + Popularity
  2. Evaluates on REAL unseen sessions from the dev set:
       for each session, the user was shown ~37 articles and clicked a few.
       A good recommender should rank the clicked ones at the top.
  3. Compares 5 methods: Random, Popularity, Content-based, Collaborative, Hybrid
     using AUC, MRR, nDCG@5, nDCG@10, Hit Rate@5
  4. Tunes the hybrid weights (grid search) on a separate tuning set
  5. Measures personalization quality: category alignment, coverage, diversity
  6. Shows example recommendations for real users
  7. Saves the trained recommender for the web app

Run:  python 5_recommendation.py      (takes ~5 minutes)
NOTE: recommender.py must be in the same folder.
"""

import os
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import rankdata

from recommender import HybridRecommender, minmax

sns.set_theme(style="whitegrid")
OUT = "outputs/recommendation"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
print("Loading data...")
news = pd.read_pickle("processed/news_enriched.pkl")
user_history = pd.read_pickle("processed/user_history.pkl")
interactions = pd.read_pickle("processed/interactions.pkl")
train_clicks = interactions[(interactions["split"] == "train") & (interactions["clicked"] == 1)]
del interactions

# ------------------------------------------------------------------
# 2. Train the hybrid recommender (on TRAIN data only)
# ------------------------------------------------------------------
print("\nTraining Hybrid Recommender...")
rec = HybridRecommender(n_factors=64)
rec.fit(news, user_history, train_clicks)
print(f"  SVD explained variance: {rec.explained_variance:.2%}")

# ------------------------------------------------------------------
# 3. Prepare evaluation sessions from DEV set (unseen data)
# ------------------------------------------------------------------
print("\nPreparing evaluation sessions from dev set...")
dev = pd.read_csv("data/dev/behaviors.tsv", sep="\t", header=None,
                  names=["impression_id", "user_id", "time", "history", "impressions"])
dev["history"] = dev["history"].fillna("")
dev = dev.sample(7000, random_state=42).reset_index(drop=True)

rng = np.random.RandomState(42)
sessions = []
for _, row in dev.iterrows():
    history = row["history"].split()
    pairs = [x.split("-") for x in row["impressions"].split()]
    cand_ids = [p[0] for p in pairs if p[0] in rec.idx_map]
    labels = np.array([int(p[1]) for p in pairs if p[0] in rec.idx_map])
    if labels.sum() == 0 or labels.sum() == len(labels):
        continue                                   # need both clicks and non-clicks
    cand_idx = np.array([rec.idx_map[c] for c in cand_ids])
    content, cf, pop = rec.component_scores(history, cand_idx)
    sessions.append({
        "labels": labels,
        "content": minmax(content),
        "cf": minmax(cf),
        "pop": minmax(pop),
        "random": rng.rand(len(labels)),
        "has_history": len(history) > 0,
    })

tune_set, test_set = sessions[:2000], sessions[2000:]
print(f"  Tuning sessions: {len(tune_set):,}   Test sessions: {len(test_set):,}")
print(f"  Avg candidates per session: {np.mean([len(s['labels']) for s in sessions]):.1f}")


# ------------------------------------------------------------------
# 4. Ranking metrics
# ------------------------------------------------------------------
def auc(y, s):
    pos = y == 1
    n1, n0 = pos.sum(), len(y) - pos.sum()
    r = rankdata(s)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def mrr(y, s):
    order = np.argsort(-s)
    y_sorted = y[order]
    rr = y_sorted / (np.arange(len(y)) + 1)
    return rr.sum() / y.sum()


def ndcg(y, s, k):
    order = np.argsort(-s)
    gains = (2 ** y[order][:k] - 1) / np.log2(np.arange(2, min(k, len(y)) + 2))
    ideal = (2 ** np.sort(y)[::-1][:k] - 1) / np.log2(np.arange(2, min(k, len(y)) + 2))
    return gains.sum() / ideal.sum()


def hit_rate(y, s, k):
    return float(y[np.argsort(-s)[:k]].sum() > 0)


def evaluate(session_list, score_fn):
    m = {"AUC": [], "MRR": [], "nDCG@5": [], "nDCG@10": [], "HitRate@5": []}
    for s in session_list:
        y = s["labels"]
        sc = score_fn(s) + rng.rand(len(y)) * 1e-9      # tiny noise breaks ties
        m["AUC"].append(auc(y, sc))
        m["MRR"].append(mrr(y, sc))
        m["nDCG@5"].append(ndcg(y, sc, 5))
        m["nDCG@10"].append(ndcg(y, sc, 10))
        m["HitRate@5"].append(hit_rate(y, sc, 5))
    return {k: np.mean(v) for k, v in m.items()}


# ------------------------------------------------------------------
# 5. Tune hybrid weights (grid search on TUNING set)
# ------------------------------------------------------------------
print("\nTuning hybrid weights (grid search)...")
grid = []
steps = np.round(np.arange(0, 1.01, 0.1), 1)
for wc, wf in itertools.product(steps, steps):
    wp = round(1 - wc - wf, 1)
    if wp < 0:
        continue
    res = evaluate(tune_set, lambda s: wc * s["content"] + wf * s["cf"] + wp * s["pop"])
    grid.append({"content": wc, "collab": wf, "popularity": wp, **res})
grid_df = pd.DataFrame(grid).sort_values("AUC", ascending=False)
best = grid_df.iloc[0]
best_w = (best["content"], best["collab"], best["popularity"])
print(f"  Best weights -> content={best_w[0]}, collaborative={best_w[1]}, "
      f"popularity={best_w[2]}  (tuning AUC={best['AUC']:.4f})")
grid_df.to_csv(f"{OUT}/weight_grid_search.csv", index=False)

# Heatmap of grid search
pivot = grid_df.pivot_table(index="content", columns="collab", values="AUC")
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax)
ax.set_title("Hybrid Weight Tuning - AUC (popularity weight = 1 - content - collab)")
ax.set_xlabel("Collaborative filtering weight")
ax.set_ylabel("Content-based weight")
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(f"{OUT}/01_weight_tuning_heatmap.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 6. Final comparison on TEST set
# ------------------------------------------------------------------
print("\nEvaluating all methods on test sessions...")
methods = {
    "Random": lambda s: s["random"],
    "Popularity": lambda s: s["pop"],
    "Content-based (TF-IDF)": lambda s: s["content"],
    "Collaborative (SVD)": lambda s: s["cf"],
    "Hybrid": lambda s: best_w[0] * s["content"] + best_w[1] * s["cf"] + best_w[2] * s["pop"],
}
results = pd.DataFrame([{"Method": name, **evaluate(test_set, fn)}
                        for name, fn in methods.items()])
results.to_csv(f"{OUT}/method_comparison.csv", index=False)

print("\n" + "=" * 75)
print("RECOMMENDATION PERFORMANCE (dev set, unseen sessions)")
print("=" * 75)
print(results.round(4).to_string(index=False))

plot_df = results.melt(id_vars="Method", var_name="Metric", value_name="Score")
fig, ax = plt.subplots(figsize=(13, 6))
sns.barplot(data=plot_df, x="Metric", y="Score", hue="Method", ax=ax)
ax.set_title("Recommendation Methods Comparison")
ax.set_ylim(0, 1)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=7)
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/02_method_comparison.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 7. Personalization quality (on 300 random users)
# ------------------------------------------------------------------
print("\nMeasuring personalization quality on 300 users...")
rec.weights = best_w
eligible = [u for u, h in rec.user_hist.items() if len(h) >= 5]
sample_users = list(np.random.RandomState(0).choice(eligible, 300, replace=False))

alignments, rec_lists = [], []
for u in sample_users:
    recs = rec.recommend(user_id=u, n=10, explain=False)
    hist = rec.history_df(u)
    top_cats = hist["category"].value_counts().head(3).index
    alignments.append(recs["category"].isin(top_cats).mean())
    rec_lists.append(set(recs["news_id"]))

coverage = len(set.union(*rec_lists)) / len(rec.news)
pairs = np.random.RandomState(1).choice(len(rec_lists), (500, 2))
overlap = np.mean([len(rec_lists[a] & rec_lists[b]) / 10 for a, b in pairs if a != b])
personal = {
    "Category alignment": np.mean(alignments),
    "Personalization (1 - overlap)": 1 - overlap,
    "Unique articles recommended": len(set.union(*rec_lists)),
    "Catalog coverage": coverage,
}
for k, v in personal.items():
    print(f"  {k:32s}: {v:.4f}" if isinstance(v, float) else f"  {k:32s}: {v:,}")

# ------------------------------------------------------------------
# 8. Example recommendations for 3 real users
# ------------------------------------------------------------------
print("\nGenerating example recommendations...")
examples = []
for u in sample_users[:3]:
    hist = rec.history_df(u).tail(5)
    recs = rec.recommend(user_id=u, n=10)
    block = [f"\nUSER {u}", "-" * 70, "Recently read:"]
    block += [f"  [{r.category:10s}] {r.title}" for r in hist.itertuples()]
    block.append("\nTop 10 recommendations:")
    for i, r in enumerate(recs.itertuples(), 1):
        block.append(f"  {i:2d}. [{r.category:10s}] {r.title}")
        block.append(f"      -> because you read: {r.because_you_read[:70]}")
    examples.append("\n".join(block))
print(examples[0])

# ------------------------------------------------------------------
# 9. Save everything
# ------------------------------------------------------------------
with open(f"{OUT}/summary.txt", "w", encoding="utf-8") as f:
    f.write("HYBRID RECOMMENDER - RESULTS\n" + "=" * 60 + "\n")
    f.write(f"Best weights: content={best_w[0]}, collaborative={best_w[1]}, "
            f"popularity={best_w[2]}\n")
    f.write(f"SVD factors: {rec.n_factors}, explained variance: {rec.explained_variance:.2%}\n")
    f.write(f"Test sessions: {len(test_set):,}\n\n")
    f.write(results.round(4).to_string(index=False))
    f.write("\n\nPERSONALIZATION QUALITY (300 users)\n")
    for k, v in personal.items():
        f.write(f"  {k}: {v:.4f}\n" if isinstance(v, float) else f"  {k}: {v:,}\n")
    f.write("\n\nEXAMPLE RECOMMENDATIONS\n" + "\n".join(examples))

print("\nSaving recommender for the web app...")
rec.save()
print(f"\nDone! Results in '{OUT}/', model in 'models/recommender/'")
