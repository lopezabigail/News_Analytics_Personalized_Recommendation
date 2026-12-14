"""
STEP 3: NEWS CATEGORY CLASSIFICATION
News Analytics & Personalized Recommendation System (MIND-small dataset)

What this script does:
  1. Converts cleaned news text into numbers using TF-IDF
  2. Trains 3 ML models to predict an article's category:
       - Multinomial Naive Bayes
       - Logistic Regression
       - Linear Support Vector Machine (SVM)
  3. Compares them using Accuracy, Precision, Recall and F1-score
  4. Saves comparison chart, confusion matrix and classification report
  5. Saves the best model so the web app can classify new headlines
  6. Tests the best model on a few made-up headlines

Run:  python 3_classification.py
"""

import os
import time
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

sns.set_theme(style="whitegrid")
OUT = "outputs/classification"
MODEL_DIR = "models"
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
print("Loading data...")
news = pd.read_pickle("processed/news_clean.pkl")

# Remove very small categories (too few examples for a model to learn)
counts = news["category"].value_counts()
keep = counts[counts >= 200].index
news = news[news["category"].isin(keep)].reset_index(drop=True)
print(f"  Articles: {len(news):,}   Categories: {news['category'].nunique()}")
print(f"  Removed small categories: {list(counts[counts < 200].index)}")

X_text = news["clean_text"]
y = news["category"]

# ------------------------------------------------------------------
# 2. Train / test split (80% train, 20% test)
#    stratify=y keeps the same category proportions in both sets
# ------------------------------------------------------------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=42, stratify=y)
print(f"  Train: {len(X_train_text):,}   Test: {len(X_test_text):,}")

# ------------------------------------------------------------------
# 3. TF-IDF feature extraction
#    TF  = how often a word appears in this article
#    IDF = how rare the word is across all articles
#    -> words that are frequent here but rare elsewhere get high scores
# ------------------------------------------------------------------
print("\nBuilding TF-IDF features...")
tfidf = TfidfVectorizer(max_features=20000,   # keep top 20k words/phrases
                        ngram_range=(1, 2),   # single words + 2-word phrases
                        min_df=3,             # ignore words in < 3 articles
                        sublinear_tf=True)
X_train = tfidf.fit_transform(X_train_text)   # learn vocabulary from train only
X_test = tfidf.transform(X_test_text)
print(f"  Feature matrix: {X_train.shape[0]:,} articles x {X_train.shape[1]:,} features")

# ------------------------------------------------------------------
# 4. Train and evaluate models
# ------------------------------------------------------------------
models = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=5),
    "Linear SVM": LinearSVC(C=0.5),
}

results = []
predictions = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    res = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "Train time (s)": train_time,
    }
    results.append(res)
    print(f"  Accuracy: {res['Accuracy']:.4f}   F1: {res['F1-score']:.4f}   "
          f"Time: {train_time:.1f}s")

results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
results_df.to_csv(f"{OUT}/model_comparison.csv", index=False)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
print(f"\nBest model: {best_name}")

# ------------------------------------------------------------------
# 5. Chart: model comparison
# ------------------------------------------------------------------
plot_df = results_df.melt(id_vars="Model",
                          value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
                          var_name="Metric", value_name="Score")
fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("Model Comparison for News Category Classification")
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/01_model_comparison.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 6. Confusion matrix of best model (normalized: % of each true class)
# ------------------------------------------------------------------
labels = sorted(y.unique())
cm = confusion_matrix(y_test, predictions[best_name], labels=labels, normalize="true")
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
ax.set_title(f"Confusion Matrix - {best_name} (row-normalized)")
ax.set_xlabel("Predicted category")
ax.set_ylabel("True category")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(f"{OUT}/02_confusion_matrix.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 7. Detailed per-category report
# ------------------------------------------------------------------
report = classification_report(y_test, predictions[best_name], zero_division=0)
with open(f"{OUT}/classification_report.txt", "w") as f:
    f.write(f"Best model: {best_name}\n\n{report}")
print("\nPer-category performance:")
print(report)

# ------------------------------------------------------------------
# 8. Top words per category (what the model learned) - Logistic Regression
# ------------------------------------------------------------------
lr = models["Logistic Regression"]
feature_names = tfidf.get_feature_names_out()
with open(f"{OUT}/top_words_per_category.txt", "w") as f:
    for i, cat in enumerate(lr.classes_):
        top_idx = lr.coef_[i].argsort()[-10:][::-1]
        line = f"{cat:15s}: {', '.join(feature_names[top_idx])}"
        f.write(line + "\n")
print("Top words per category saved.")

# ------------------------------------------------------------------
# 9. Save best model + vectorizer (used later in the Streamlit app)
# ------------------------------------------------------------------
joblib.dump(best_model, f"{MODEL_DIR}/category_classifier.pkl")
joblib.dump(tfidf, f"{MODEL_DIR}/classifier_tfidf.pkl")
print(f"\nSaved best model to '{MODEL_DIR}/'")

# ------------------------------------------------------------------
# 10. Try it on new headlines
# ------------------------------------------------------------------
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(lemmatizer.lemmatize(w) for w in text.split()
                    if w not in stop_words and len(w) > 2)


samples = [
    "Lakers beat Celtics in overtime thriller as LeBron scores 40 points",
    "Stock market falls as inflation fears grow on Wall Street",
    "Easy 30-minute chicken pasta recipe for busy weeknights",
    "New Marvel movie breaks box office records this weekend",
    "Hurricane expected to hit Florida coast by Thursday",
]
print("\nPredictions on new headlines:")
preds = best_model.predict(tfidf.transform([clean_text(s) for s in samples]))
for s, p in zip(samples, preds):
    print(f"  [{p:12s}] {s}")

print(f"\nClassification complete! Results saved in '{OUT}/'")
