"""
recommender.py - Hybrid News Recommender (used by step 5 AND the Streamlit app)

Combines three signals into one score:
  1. CONTENT-BASED  : TF-IDF + cosine similarity between a user's reading
                      profile and each article ("more like what you read")
  2. COLLABORATIVE  : Matrix Factorization (Truncated SVD) on the user-article
                      matrix ("users like you also read")
  3. POPULARITY     : how many clicks an article got (helps new users)

  final_score = w1 * content + w2 * collaborative + w3 * popularity
  (each signal is min-max normalized to 0-1 first)
"""

import os
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

MODEL_DIR = "models/recommender"


def minmax(x):
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


class HybridRecommender:
    def __init__(self, n_factors=64, weights=(0.6, 0.3, 0.1)):
        self.n_factors = n_factors
        self.weights = weights

    # --------------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------------
    def fit(self, news, user_history, train_clicks):
        self.news = news.reset_index(drop=True)
        self.news_ids = self.news["news_id"].values
        self.idx_map = {nid: i for i, nid in enumerate(self.news_ids)}
        n_news = len(self.news)

        # 1. Content-based: TF-IDF vector for every article
        print("  [1/3] TF-IDF article vectors...")
        self.tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                                     min_df=3, max_df=0.5, sublinear_tf=True)
        self.X = self.tfidf.fit_transform(self.news["clean_text"]).tocsr()

        # 2. Collaborative filtering: user x article matrix -> SVD
        print("  [2/3] Matrix factorization (SVD) on user-article matrix...")
        uh = user_history[user_history["news_id"].isin(self.idx_map)]
        users = uh["user_id"].astype("category")
        rows = users.cat.codes.values
        cols = uh["news_id"].map(self.idx_map).values
        M = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                              shape=(len(users.cat.categories), n_news))
        M.data[:] = 1.0
        self.svd = TruncatedSVD(n_components=self.n_factors, random_state=42)
        self.svd.fit(M)
        # each article gets a 64-number "taste vector"
        self.item_factors = self.svd.components_.T.astype(np.float32)
        self.explained_variance = self.svd.explained_variance_ratio_.sum()

        # 3. Popularity: log of click count in training data
        print("  [3/3] Popularity scores...")
        counts = train_clicks["news_id"].value_counts()
        pop = np.zeros(n_news, dtype=np.float32)
        for nid, c in counts.items():
            if nid in self.idx_map:
                pop[self.idx_map[nid]] = c
        self.popularity = np.log1p(pop)

        # store each user's reading history
        self.user_hist = user_history.groupby("user_id")["news_id"].apply(list).to_dict()
        return self

    # --------------------------------------------------------------
    # SCORING
    # --------------------------------------------------------------
    def _hist_idx(self, history):
        return np.array([self.idx_map[n] for n in history if n in self.idx_map], dtype=int)

    def component_scores(self, history, cand_idx):
        """Return raw (content, collaborative, popularity) scores for candidates."""
        h = self._hist_idx(history)
        if len(h) == 0:                       # cold-start user -> only popularity
            zeros = np.zeros(len(cand_idx))
            return zeros, zeros.copy(), self.popularity[cand_idx]

        # content: cosine similarity with the user's average TF-IDF profile
        profile = np.asarray(self.X[h].mean(axis=0)).ravel()
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile /= norm
        content = self.X[cand_idx] @ profile

        # collaborative: user taste vector = average of read articles' factors
        user_vec = self.item_factors[h].mean(axis=0)
        cf = self.item_factors[cand_idx] @ user_vec

        return content, cf, self.popularity[cand_idx]

    def combine(self, content, cf, pop, weights=None):
        w = weights if weights is not None else self.weights
        return w[0] * minmax(content) + w[1] * minmax(cf) + w[2] * minmax(pop)

    # --------------------------------------------------------------
    # RECOMMEND
    # --------------------------------------------------------------
    def recommend(self, user_id=None, history=None, n=10, category=None,
                  exclude_read=True, explain=True, weights=None):
        if history is None:
            history = self.user_hist.get(user_id, [])

        cand = np.arange(len(self.news))
        if category:
            cand = cand[self.news["category"].values == category]

        content, cf, pop = self.component_scores(history, cand)
        score = self.combine(content, cf, pop, weights)

        h = self._hist_idx(history)
        titles = self.news["title"].values
        read_titles = set(titles[h]) if exclude_read else set()
        read_idx = set(h.tolist()) if exclude_read else set()

        # Pick top-n, skipping already-read articles and duplicate headlines
        # (MIND sometimes stores the same story under different news IDs)
        top, seen = [], set()
        for i in np.argsort(-score):
            t = titles[cand[i]]
            if t in read_titles or t in seen:
                continue
            if cand[i] in read_idx:
                continue
            seen.add(t)
            top.append(i)
            if len(top) == n:
                break
        top = np.array(top, dtype=int)
        cols = [c for c in ["news_id", "category", "subcategory", "title", "abstract",
                            "sentiment"] if c in self.news.columns]
        recs = self.news.iloc[cand[top]][cols].copy()
        recs["score"] = score[top]
        recs["content_sim"] = content[top]

        # explanation: which past article is most similar to each recommendation
        if explain and len(h):
            sims = (self.X[cand[top]] @ self.X[h].T).toarray()
            best = sims.argmax(axis=1)
            recs["because_you_read"] = self.news["title"].values[h[best]]
        return recs.reset_index(drop=True)

    def history_df(self, user_id):
        h = self._hist_idx(self.user_hist.get(user_id, []))
        return self.news.iloc[h].reset_index(drop=True)

    # --------------------------------------------------------------
    # SAVE / LOAD
    # --------------------------------------------------------------
    def save(self, path=MODEL_DIR):
        os.makedirs(path, exist_ok=True)
        sparse.save_npz(f"{path}/tfidf_matrix.npz", self.X)
        joblib.dump({
            "n_factors": self.n_factors, "weights": self.weights,
            "news": self.news, "tfidf": self.tfidf,
            "item_factors": self.item_factors, "popularity": self.popularity,
            "user_hist": self.user_hist, "explained_variance": self.explained_variance,
        }, f"{path}/model.pkl")

    @classmethod
    def load(cls, path=MODEL_DIR):
        d = joblib.load(f"{path}/model.pkl")
        r = cls(d["n_factors"], d["weights"])
        r.news = d["news"]
        r.news_ids = r.news["news_id"].values
        r.idx_map = {nid: i for i, nid in enumerate(r.news_ids)}
        r.tfidf = d["tfidf"]
        r.item_factors = d["item_factors"]
        r.popularity = d["popularity"]
        r.user_hist = d["user_hist"]
        r.explained_variance = d["explained_variance"]
        r.X = sparse.load_npz(f"{path}/tfidf_matrix.npz").tocsr()
        return r
