"""
STEP 4: SENTIMENT ANALYSIS + TOPIC MODELLING
News Analytics & Personalized Recommendation System (MIND-small dataset)

What this script does:
  PART A - Sentiment Analysis (VADER)
    1. Scores every article as Positive / Neutral / Negative
    2. Sentiment distribution, sentiment by category
    3. Do users click positive or negative news more? (CTR by sentiment)

  PART B - Topic Discovery (unsupervised ML)
    4. K-Means clustering on TF-IDF (with Elbow method to choose K)
    5. Top words per cluster + cluster vs category heatmap
    6. 2D visualization of clusters (TruncatedSVD)
    7. LDA (Latent Dirichlet Allocation) topic modelling

  Saves news enriched with sentiment + cluster -> used by the web app.

Run:  python 4_sentiment_topics.py      (takes ~5 minutes)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation
from sklearn.metrics import silhouette_score

sns.set_theme(style="whitegrid")
OUT = "outputs/sentiment_topics"
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=150)
    plt.close(fig)
    print(f"  saved {name}")


print("Loading data...")
news = pd.read_pickle("processed/news_clean.pkl")
print(f"  Articles: {len(news):,}")

# ==================================================================
# PART A: SENTIMENT ANALYSIS
# ==================================================================
print("\n--- PART A: SENTIMENT ANALYSIS ---")
print("Scoring sentiment with VADER (~1 minute)...")

# VADER works on RAW text (it uses capitals, punctuation like "!!!", etc.)
analyzer = SentimentIntensityAnalyzer()
news["sentiment_score"] = news["text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])


def label(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"


news["sentiment"] = news["sentiment_score"].apply(label)
sent_order = ["Positive", "Neutral", "Negative"]
sent_colors = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}

# 1. Overall sentiment distribution
dist = news["sentiment"].value_counts().reindex(sent_order)
fig, ax = plt.subplots(figsize=(7, 7))
ax.pie(dist, labels=dist.index, autopct="%1.1f%%", startangle=90,
       colors=[sent_colors[s] for s in dist.index])
ax.set_title("Overall Sentiment of News Articles")
save(fig, "01_sentiment_distribution.png")

# 2. Sentiment by category (% stacked bar)
by_cat = pd.crosstab(news["category"], news["sentiment"], normalize="index")[sent_order] * 100
by_cat = by_cat.sort_values("Positive")
fig, ax = plt.subplots(figsize=(11, 7))
by_cat.plot(kind="barh", stacked=True, ax=ax,
            color=[sent_colors[s] for s in sent_order])
ax.set_title("Sentiment Breakdown by Category")
ax.set_xlabel("% of articles")
ax.set_ylabel("Category")
ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
save(fig, "02_sentiment_by_category.png")

# 3. Sentiment score distribution
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(news["sentiment_score"], bins=50, ax=ax, color="steelblue")
ax.axvline(0.05, color="green", linestyle="--", label="Positive threshold")
ax.axvline(-0.05, color="red", linestyle="--", label="Negative threshold")
ax.set_title("Distribution of VADER Compound Sentiment Scores")
ax.set_xlabel("Compound score (-1 = very negative, +1 = very positive)")
ax.legend()
save(fig, "03_sentiment_score_hist.png")

# 4. CTR by sentiment - do users click positive or negative news more?
print("Calculating click-through rate by sentiment...")
interactions = pd.read_pickle("processed/interactions.pkl")[["news_id", "clicked"]]
interactions["sentiment"] = interactions["news_id"].map(news.set_index("news_id")["sentiment"])
ctr_sent = interactions.groupby("sentiment")["clicked"].mean().reindex(sent_order) * 100
del interactions

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(x=ctr_sent.index, y=ctr_sent.values, ax=ax,
            palette=[sent_colors[s] for s in sent_order], hue=ctr_sent.index, legend=False)
ax.set_title("Click-Through Rate by News Sentiment")
ax.set_ylabel("CTR (%)")
ax.set_xlabel("")
for i, v in enumerate(ctr_sent.values):
    ax.text(i, v + 0.05, f"{v:.2f}%", ha="center")
save(fig, "04_ctr_by_sentiment.png")

# Most positive / negative headlines
most_pos = news.nlargest(5, "sentiment_score")[["title", "sentiment_score"]]
most_neg = news.nsmallest(5, "sentiment_score")[["title", "sentiment_score"]]

# ==================================================================
# PART B: TOPIC DISCOVERY
# ==================================================================
print("\n--- PART B: TOPIC DISCOVERY ---")
print("Building TF-IDF matrix...")
tfidf = TfidfVectorizer(max_features=10000, min_df=5, max_df=0.5, sublinear_tf=True)
X = tfidf.fit_transform(news["clean_text"])
terms = tfidf.get_feature_names_out()

# 5. Elbow method + silhouette score to choose K
print("Running Elbow method (K = 5 to 25)...")
k_values = list(range(5, 26, 2))
inertias, silhouettes = [], []
rng = np.random.RandomState(42)
sample_idx = rng.choice(X.shape[0], 5000, replace=False)
for k in k_values:
    km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=2048, n_init=3)
    km.fit(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X[sample_idx], km.labels_[sample_idx]))
    print(f"  K={k:2d}  inertia={km.inertia_:,.0f}  silhouette={silhouettes[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(k_values, inertias, marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters (K)")
axes[0].set_ylabel("Inertia (within-cluster distance)")
axes[1].plot(k_values, silhouettes, marker="o", color="darkorange")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Number of clusters (K)")
axes[1].set_ylabel("Silhouette score (higher = better)")
save(fig, "05_elbow_silhouette.png")

# Final K-Means model
K = 15
print(f"\nTraining final K-Means with K={K}...")
kmeans = MiniBatchKMeans(n_clusters=K, random_state=42, batch_size=2048, n_init=5)
news["cluster"] = kmeans.fit_predict(X)

# 6. Top words per cluster -> give each cluster a readable name
order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
cluster_names = {}
cluster_lines = []
for c in range(K):
    top_words = [terms[i] for i in order_centroids[c, :10]]
    main_cat = news.loc[news["cluster"] == c, "category"].mode()[0]
    size = (news["cluster"] == c).sum()
    cluster_names[c] = f"C{c}: {' / '.join(top_words[:3])}"
    cluster_lines.append(f"Cluster {c:2d} ({size:5,} articles, mostly '{main_cat}'): "
                         f"{', '.join(top_words)}")
news["cluster_name"] = news["cluster"].map(cluster_names)

# Cluster sizes
sizes = news["cluster_name"].value_counts()
fig, ax = plt.subplots(figsize=(11, 7))
sns.barplot(x=sizes.values, y=sizes.index, ax=ax, color="teal")
ax.set_title(f"K-Means Topic Clusters (K={K}) - Top 3 Words per Cluster")
ax.set_xlabel("Number of articles")
ax.set_ylabel("")
save(fig, "06_cluster_sizes.png")

# 7. Cluster vs category heatmap
ct = pd.crosstab(news["cluster"], news["category"], normalize="index") * 100
fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(ct, cmap="YlGnBu", annot=True, fmt=".0f", cbar_kws={"label": "% of cluster"}, ax=ax)
ax.set_title("Clusters vs Actual Categories (% of each cluster)")
ax.set_xlabel("Category")
ax.set_ylabel("Cluster")
save(fig, "07_cluster_vs_category.png")

# 8. 2D visualization of clusters
print("Creating 2D cluster plot...")
svd = TruncatedSVD(n_components=2, random_state=42)
coords = svd.fit_transform(X[sample_idx])
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(coords[:, 0], coords[:, 1], c=news["cluster"].values[sample_idx],
                     cmap="tab20", s=8, alpha=0.6)
ax.set_title("News Clusters in 2D (TruncatedSVD projection, 5,000 sample articles)")
ax.set_xlabel("Component 1")
ax.set_ylabel("Component 2")
fig.colorbar(scatter, ax=ax, label="Cluster")
save(fig, "08_clusters_2d.png")

# 9. LDA topic modelling
print("\nTraining LDA topic model (~2 minutes)...")
lda_sample = news.sample(20000, random_state=42)
count_vec = CountVectorizer(max_features=5000, min_df=5, max_df=0.5)
X_counts = count_vec.fit_transform(lda_sample["clean_text"])
lda = LatentDirichletAllocation(n_components=10, random_state=42,
                                learning_method="online", max_iter=10)
lda.fit(X_counts)
lda_terms = count_vec.get_feature_names_out()

lda_lines = []
fig, axes = plt.subplots(2, 5, figsize=(22, 10))
for t, (ax, topic) in enumerate(zip(axes.flat, lda.components_)):
    top_idx = topic.argsort()[-10:]
    words = [lda_terms[i] for i in top_idx]
    lda_lines.append(f"Topic {t + 1:2d}: {', '.join(reversed(words))}")
    ax.barh(words, topic[top_idx], color=sns.color_palette("tab10")[t])
    ax.set_title(f"Topic {t + 1}")
    ax.tick_params(axis="x", labelbottom=False)
fig.suptitle("LDA - Top 10 Words in Each Discovered Topic", fontsize=16)
save(fig, "09_lda_topics.png")

# ==================================================================
# Save results
# ==================================================================
news.to_pickle("processed/news_enriched.pkl")

with open(f"{OUT}/summary.txt", "w", encoding="utf-8") as f:
    f.write("SENTIMENT ANALYSIS (VADER)\n" + "=" * 40 + "\n")
    for s in sent_order:
        f.write(f"{s:9s}: {dist[s]:6,} articles ({dist[s] / len(news):.1%})   "
                f"CTR = {ctr_sent[s]:.2f}%\n")
    f.write("\nMost positive headlines:\n")
    for _, r in most_pos.iterrows():
        f.write(f"  {r.sentiment_score:+.3f}  {r.title}\n")
    f.write("\nMost negative headlines:\n")
    for _, r in most_neg.iterrows():
        f.write(f"  {r.sentiment_score:+.3f}  {r.title}\n")
    f.write(f"\n\nK-MEANS CLUSTERS (K={K})\n" + "=" * 40 + "\n")
    f.write("\n".join(cluster_lines))
    f.write("\n\n\nLDA TOPICS\n" + "=" * 40 + "\n")
    f.write("\n".join(lda_lines))

with open(f"{OUT}/summary.txt", encoding="utf-8") as f:
    print("\n" + f.read())

print(f"\nDone! Charts in '{OUT}/', enriched data in 'processed/news_enriched.pkl'")
