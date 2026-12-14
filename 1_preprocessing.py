"""
STEP 1: DATA PREPROCESSING
News Analytics & Personalized Recommendation System (MIND-small dataset)

What this script does:
  1. Loads news.tsv and behaviors.tsv from both train and dev folders
  2. Cleans the news text (lowercase, remove punctuation, stopwords, lemmatize)
  3. Converts user behaviour logs into a simple user-article interaction table
  4. Builds each user's reading history
  5. Saves everything into a 'processed' folder for the next steps

Run:  python 1_preprocessing.py
"""

import os
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ------------------------------------------------------------------
# 0. Setup
# ------------------------------------------------------------------
# Download NLTK resources (only downloads the first time)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

DATA_DIR = "data"
OUT_DIR = "processed"
os.makedirs(OUT_DIR, exist_ok=True)

NEWS_COLS = ["news_id", "category", "subcategory", "title", "abstract",
             "url", "title_entities", "abstract_entities"]
BEHAVIOR_COLS = ["impression_id", "user_id", "time", "history", "impressions"]

# ------------------------------------------------------------------
# 1. Load the data
# ------------------------------------------------------------------
print("Loading data...")

news_train = pd.read_csv(f"{DATA_DIR}/train/news.tsv", sep="\t", header=None, names=NEWS_COLS)
news_dev = pd.read_csv(f"{DATA_DIR}/dev/news.tsv", sep="\t", header=None, names=NEWS_COLS)

beh_train = pd.read_csv(f"{DATA_DIR}/train/behaviors.tsv", sep="\t", header=None, names=BEHAVIOR_COLS)
beh_dev = pd.read_csv(f"{DATA_DIR}/dev/behaviors.tsv", sep="\t", header=None, names=BEHAVIOR_COLS)

# Mark which split each session came from (train = learn from, dev = test on)
beh_train["split"] = "train"
beh_dev["split"] = "dev"

# Combine news from both splits and remove duplicate articles
news = pd.concat([news_train, news_dev], ignore_index=True)
news = news.drop_duplicates(subset="news_id").reset_index(drop=True)

behaviors = pd.concat([beh_train, beh_dev], ignore_index=True)

print(f"  Unique news articles : {len(news):,}")
print(f"  User sessions        : {len(behaviors):,}")

# ------------------------------------------------------------------
# 2. Clean the news text
# ------------------------------------------------------------------
print("\nCleaning news text (takes ~1 minute)...")

# Drop columns we won't use
news = news.drop(columns=["url", "title_entities", "abstract_entities"])

# Some articles have no abstract -> replace missing values with empty text
news["title"] = news["title"].fillna("")
news["abstract"] = news["abstract"].fillna("")

# Combine title + abstract into one text field (more words = better features)
news["text"] = news["title"] + " " + news["abstract"]

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()                          # 1. lowercase
    text = re.sub(r"[^a-z\s]", " ", text)        # 2. keep only letters
    words = text.split()                         # 3. split into words
    words = [lemmatizer.lemmatize(w) for w in words
             if w not in stop_words and len(w) > 2]   # 4. remove stopwords, lemmatize
    return " ".join(words)


news["clean_text"] = news["text"].apply(clean_text)

# Remove articles that became empty after cleaning
news = news[news["clean_text"].str.strip() != ""].reset_index(drop=True)

print(f"  Articles after cleaning: {len(news):,}")
print("\n  Example:")
print("  BEFORE:", news.loc[0, "text"][:100])
print("  AFTER :", news.loc[0, "clean_text"][:100])

# ------------------------------------------------------------------
# 3. Clean the behaviour data
# ------------------------------------------------------------------
print("\nProcessing user behaviour...")

behaviors["history"] = behaviors["history"].fillna("")
behaviors["time"] = pd.to_datetime(behaviors["time"], format="%m/%d/%Y %I:%M:%S %p")

# ------------------------------------------------------------------
# 4. Build interaction table: one row = (user, article, clicked 1/0)
#    "N55689-1 N35729-0"  ->  (N55689, 1), (N35729, 0)
# ------------------------------------------------------------------
imp = behaviors[["impression_id", "user_id", "time", "split", "impressions"]].copy()
imp["impressions"] = imp["impressions"].str.split()
imp = imp.explode("impressions")
imp[["news_id", "clicked"]] = imp["impressions"].str.split("-", expand=True)
imp["clicked"] = imp["clicked"].astype(int)
interactions = imp.drop(columns="impressions").reset_index(drop=True)

print(f"  Total interactions (shown articles): {len(interactions):,}")
print(f"  Clicks: {interactions['clicked'].sum():,}  "
      f"(click rate {interactions['clicked'].mean():.2%})")

# ------------------------------------------------------------------
# 5. Build each user's reading history (from TRAIN only, to avoid leakage)
#    = articles in their past history + articles they clicked in train sessions
# ------------------------------------------------------------------
train_beh = behaviors[behaviors["split"] == "train"]

hist = train_beh[["user_id", "history"]].copy()
hist["news_id"] = hist["history"].str.split()
hist = hist.explode("news_id").dropna(subset=["news_id"])[["user_id", "news_id"]]

train_clicks = interactions[(interactions["split"] == "train") &
                            (interactions["clicked"] == 1)][["user_id", "news_id"]]

user_history = (pd.concat([hist, train_clicks])
                .drop_duplicates()
                .reset_index(drop=True))

print(f"  Users with history: {user_history['user_id'].nunique():,}")
print(f"  Avg articles read per user: "
      f"{user_history.groupby('user_id').size().mean():.1f}")

# ------------------------------------------------------------------
# 6. Save processed files
#    .pkl (pickle) files load much faster than CSV for big tables
# ------------------------------------------------------------------
print("\nSaving files...")
news.to_pickle(f"{OUT_DIR}/news_clean.pkl")
interactions.to_pickle(f"{OUT_DIR}/interactions.pkl")
user_history.to_pickle(f"{OUT_DIR}/user_history.pkl")
news.head(1000).to_csv(f"{OUT_DIR}/news_clean_sample.csv", index=False)  # small CSV to view in Excel

print(f"  Saved to '{OUT_DIR}/':")
for f in os.listdir(OUT_DIR):
    size_mb = os.path.getsize(os.path.join(OUT_DIR, f)) / 1e6
    print(f"    {f:28s} {size_mb:6.1f} MB")

print("\nPreprocessing complete!")
