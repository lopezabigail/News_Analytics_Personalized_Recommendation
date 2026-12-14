"""
STEP 6: STREAMLIT WEB APP
News Analytics & Personalized Recommendation System (MIND-small dataset)

Pages:
  1. Overview          - key numbers + dataset charts
  2. For You           - personalized recommendations for an existing user
  3. New User          - pick your interests -> instant recommendations (cold start)
  4. Analyze Headline  - predict category + sentiment + find similar news
  5. Explore News      - search & filter all articles
  6. Model Results     - all ML evaluation charts and tables

Run:  streamlit run app.py
NOTE: run steps 1-5 first. recommender.py must be in the same folder.
"""

import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from recommender import HybridRecommender

st.set_page_config(page_title="News Recommender", page_icon="📰", layout="wide")

SENT_ICON = {"Positive": "🟢", "Neutral": "⚪", "Negative": "🔴"}


# ------------------------------------------------------------------
# Load models (cached so they load only once)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading recommender model...")
def load_recommender():
    return HybridRecommender.load()


@st.cache_resource(show_spinner="Loading classifier...")
def load_classifier():
    path = "models/category_classifier.pkl"
    if not os.path.exists(path):
        return None, None
    return joblib.load(path), joblib.load("models/classifier_tfidf.pkl")


@st.cache_resource
def load_text_tools():
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return set(stopwords.words("english")), WordNetLemmatizer(), SentimentIntensityAnalyzer()


@st.cache_data
def sample_users(_rec, k=500):
    users = [u for u, h in _rec.user_hist.items() if len(h) >= 5]
    return sorted(np.random.RandomState(7).choice(users, min(k, len(users)), replace=False))


def clean_text(text):
    stop_words, lemmatizer, _ = load_text_tools()
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(lemmatizer.lemmatize(w) for w in text.split()
                    if w not in stop_words and len(w) > 2)


def sentiment_of(text):
    _, _, vader = load_text_tools()
    s = vader.polarity_scores(text)["compound"]
    return s, ("Positive" if s >= 0.05 else "Negative" if s <= -0.05 else "Neutral")


def show_image(path, caption=None):
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"Chart not found: `{path}` - run the matching step script first.")


def news_card(r, rank=None, show_reason=True):
    """Display one article as a card."""
    with st.container(border=True):
        head = f"**{rank}. {r['title']}**" if rank else f"**{r['title']}**"
        st.markdown(head)
        sent = r.get("sentiment", "")
        meta = f"`{r['category']}` · {r.get('subcategory', '')}"
        if sent:
            meta += f" · {SENT_ICON.get(sent, '')} {sent}"
        if "score" in r:
            meta += f" · match score **{r['score']:.2f}**"
        st.caption(meta)
        if isinstance(r.get("abstract"), str) and r["abstract"]:
            st.write(r["abstract"][:250] + ("..." if len(r["abstract"]) > 250 else ""))
        if show_reason and isinstance(r.get("because_you_read"), str):
            st.caption(f"💡 Because you read: *{r['because_you_read']}*")


# ------------------------------------------------------------------
# Check that models exist
# ------------------------------------------------------------------
if not os.path.exists("models/recommender/model.pkl"):
    st.error("Recommender model not found. Please run `python 5_recommendation.py` first.")
    st.stop()

rec = load_recommender()
clf, clf_tfidf = load_classifier()
news = rec.news

# ------------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------------
st.sidebar.title("📰 News Analytics")
st.sidebar.caption("Personalized News Recommendation System")
page = st.sidebar.radio("Go to", ["🏠 Overview", "⭐ For You", "🆕 New User",
                                  "🔍 Analyze Headline", "🗂️ Explore News", "📊 Model Results"])

st.sidebar.divider()
st.sidebar.subheader("Hybrid weights")
st.sidebar.caption("How much each method counts in the final score")
w_default = rec.weights
wc = st.sidebar.slider("Content-based", 0.0, 1.0, float(w_default[0]), 0.1)
wf = st.sidebar.slider("Collaborative", 0.0, 1.0, float(w_default[1]), 0.1)
wp = st.sidebar.slider("Popularity", 0.0, 1.0, float(w_default[2]), 0.1)
total = wc + wf + wp or 1.0
weights = (wc / total, wf / total, wp / total)
st.sidebar.caption(f"Normalized: {weights[0]:.2f} / {weights[1]:.2f} / {weights[2]:.2f}")
st.sidebar.divider()
st.sidebar.caption("Dataset: Microsoft MIND-small")

categories = sorted(news["category"].unique())

# ==================================================================
# PAGE 1: OVERVIEW
# ==================================================================
if page == "🏠 Overview":
    st.title("📰 News Analytics & Personalized Recommendation")
    st.write("A machine-learning system that analyzes news articles and recommends "
             "personalized news to each user, built on the Microsoft MIND dataset.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("News articles", f"{len(news):,}")
    c2.metric("Users", f"{len(rec.user_hist):,}")
    c3.metric("Categories", news["category"].nunique())
    c4.metric("Avg articles read / user",
              f"{np.mean([len(h) for h in rec.user_hist.values()]):.1f}")

    st.subheader("How it works")
    a, b, c = st.columns(3)
    a.info("**1. Analyze**\n\nText cleaning, TF-IDF features, category classification "
           "(Naive Bayes / Logistic Regression / SVM), VADER sentiment, K-Means & LDA topics.")
    b.info("**2. Learn users**\n\nEach user's reading history becomes a taste profile "
           "(content-based) and a latent factor vector (SVD collaborative filtering).")
    c.info("**3. Recommend**\n\nA hybrid score combines content similarity, "
           "collaborative filtering and popularity, then explains each pick.")

    st.subheader("Dataset at a glance")
    col1, col2 = st.columns(2)
    with col1:
        show_image("outputs/eda/01_articles_per_category.png")
        show_image("outputs/eda/06_ctr_by_category.png")
    with col2:
        show_image("outputs/eda/04_wordcloud_all.png")
        show_image("outputs/sentiment_topics/01_sentiment_distribution.png")

# ==================================================================
# PAGE 2: FOR YOU (existing user)
# ==================================================================
elif page == "⭐ For You":
    st.title("⭐ Personalized Recommendations")
    users = sample_users(rec)

    c1, c2, c3 = st.columns([2, 2, 1])
    user = c1.selectbox("Select a user", users)
    cat_filter = c2.selectbox("Only recommend from category", ["All"] + categories)
    n = c3.number_input("How many", 5, 30, 10)

    hist = rec.history_df(user)
    left, right = st.columns([1, 2])

    with left:
        st.subheader(f"📖 Reading history ({len(hist)} articles)")
        top_cats = hist["category"].value_counts().head(5)
        st.bar_chart(top_cats)
        st.caption("Most recent reads:")
        for _, r in hist.tail(8).iloc[::-1].iterrows():
            st.markdown(f"- `{r['category']}` {r['title']}")

    with right:
        st.subheader("🎯 Recommended for this user")
        recs = rec.recommend(user_id=user, n=int(n),
                             category=None if cat_filter == "All" else cat_filter,
                             weights=weights)
        match = recs["category"].isin(top_cats.index[:3]).mean()
        st.caption(f"{match:.0%} of recommendations are from this user's top-3 favourite categories")
        for i, r in recs.iterrows():
            news_card(r, rank=i + 1)

# ==================================================================
# PAGE 3: NEW USER (cold start)
# ==================================================================
elif page == "🆕 New User":
    st.title("🆕 New User - Pick Your Interests")
    st.write("No reading history? Choose topics you like, then pick a few headlines. "
             "The system builds your profile instantly.")

    picked_cats = st.multiselect("1. Choose topics you like", categories,
                                 default=[c for c in ["sports", "health"] if c in categories])
    if picked_cats:
        pool = news[news["category"].isin(picked_cats)].copy()
        pool["pop"] = rec.popularity[pool.index]
        pool = pool.sort_values("pop", ascending=False).drop_duplicates("title").head(30)

        liked = st.multiselect("2. Pick headlines you'd click (optional, makes it more personal)",
                               pool["title"].tolist())
        if liked:
            history = pool[pool["title"].isin(liked)]["news_id"].tolist()
        else:
            history = pool["news_id"].head(10).tolist()

        if st.button("Get my recommendations", type="primary"):
            recs = rec.recommend(history=history, n=10, weights=weights)
            st.subheader("🎯 Your recommendations")
            for i, r in recs.iterrows():
                news_card(r, rank=i + 1)
    else:
        st.info("Choose at least one topic.")

# ==================================================================
# PAGE 4: ANALYZE HEADLINE
# ==================================================================
elif page == "🔍 Analyze Headline":
    st.title("🔍 Analyze Any News Headline")
    text = st.text_area("Paste a news headline or short article",
                        "Stock markets rally as tech giants report record profits")

    if st.button("Analyze", type="primary") and text.strip():
        cleaned = clean_text(text)
        score, label = sentiment_of(text)

        c1, c2, c3 = st.columns(3)
        if clf is not None:
            vec = clf_tfidf.transform([cleaned])
            pred = clf.predict(vec)[0]
            c1.metric("Predicted category", pred)
            if hasattr(clf, "predict_proba"):
                probs = pd.Series(clf.predict_proba(vec)[0], index=clf.classes_)
            elif hasattr(clf, "decision_function"):
                d = clf.decision_function(vec)[0]
                e = np.exp(d - d.max())
                probs = pd.Series(e / e.sum(), index=clf.classes_)
            else:
                probs = None
        else:
            c1.warning("Run 3_classification.py to enable this")
            probs = None
        c2.metric("Sentiment", f"{SENT_ICON[label]} {label}")
        c3.metric("Sentiment score", f"{score:+.3f}")

        if probs is not None:
            st.caption("Category confidence (top 5)")
            st.bar_chart(probs.sort_values(ascending=False).head(5))

        st.caption(f"Cleaned text used by the model: `{cleaned}`")

        st.subheader("📰 Similar articles in the dataset")
        q = rec.tfidf.transform([cleaned])
        sims = (rec.X @ q.T).toarray().ravel()
        order = np.argsort(-sims)
        shown, seen = 0, set()
        for i in order:
            r = news.iloc[i]
            if r["title"] in seen:
                continue
            seen.add(r["title"])
            row = r.to_dict()
            row["score"] = sims[i]
            news_card(row, show_reason=False)
            shown += 1
            if shown == 5:
                break

# ==================================================================
# PAGE 5: EXPLORE NEWS
# ==================================================================
elif page == "🗂️ Explore News":
    st.title("🗂️ Explore the News Dataset")
    c1, c2, c3 = st.columns([2, 1, 1])
    keyword = c1.text_input("Search headlines", "")
    cat = c2.selectbox("Category", ["All"] + categories)
    sent_opts = ["All"] + (sorted(news["sentiment"].unique()) if "sentiment" in news else [])
    sent = c3.selectbox("Sentiment", sent_opts)

    df = news
    if keyword:
        df = df[df["title"].str.contains(keyword, case=False, na=False)]
    if cat != "All":
        df = df[df["category"] == cat]
    if sent != "All":
        df = df[df["sentiment"] == sent]

    st.caption(f"{len(df):,} articles found")
    cols = [c for c in ["title", "category", "subcategory", "sentiment",
                        "sentiment_score", "cluster_name"] if c in df.columns]
    st.dataframe(df[cols].head(500), width="stretch", hide_index=True)

    if len(df) and "sentiment" in df:
        a, b = st.columns(2)
        a.caption("Category split of results")
        a.bar_chart(df["category"].value_counts().head(10))
        b.caption("Sentiment split of results")
        b.bar_chart(df["sentiment"].value_counts())

# ==================================================================
# PAGE 6: MODEL RESULTS
# ==================================================================
elif page == "📊 Model Results":
    st.title("📊 Model Results & Evaluation")
    t1, t2, t3, t4 = st.tabs(["Classification", "Sentiment", "Topics", "Recommendation"])

    with t1:
        p = "outputs/classification/model_comparison.csv"
        if os.path.exists(p):
            st.dataframe(pd.read_csv(p).round(4), hide_index=True, width="stretch")
        show_image("outputs/classification/01_model_comparison.png")
        show_image("outputs/classification/02_confusion_matrix.png")

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            show_image("outputs/sentiment_topics/01_sentiment_distribution.png")
            show_image("outputs/sentiment_topics/04_ctr_by_sentiment.png")
        with c2:
            show_image("outputs/sentiment_topics/02_sentiment_by_category.png")
            show_image("outputs/sentiment_topics/03_sentiment_score_hist.png")

    with t3:
        show_image("outputs/sentiment_topics/05_elbow_silhouette.png")
        show_image("outputs/sentiment_topics/06_cluster_sizes.png")
        show_image("outputs/sentiment_topics/07_cluster_vs_category.png")
        show_image("outputs/sentiment_topics/08_clusters_2d.png")
        show_image("outputs/sentiment_topics/09_lda_topics.png")

    with t4:
        p = "outputs/recommendation/method_comparison.csv"
        if os.path.exists(p):
            st.dataframe(pd.read_csv(p).round(4), hide_index=True, width="stretch")
        st.caption(f"Best hybrid weights: content={rec.weights[0]}, "
                   f"collaborative={rec.weights[1]}, popularity={rec.weights[2]}  ·  "
                   f"SVD explained variance: {rec.explained_variance:.1%}")
        show_image("outputs/recommendation/02_method_comparison.png")
        show_image("outputs/recommendation/01_weight_tuning_heatmap.png")
