"""
STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
News Analytics & Personalized Recommendation System (MIND-small dataset)

What this script does:
  Creates charts and statistics that explain the dataset, saved into
  'outputs/eda/' so you can put them straight into your report / PPT.

  1. News articles per category
  2. Top 15 subcategories
  3. Article length distribution
  4. Word cloud of all news
  5. Word clouds for the top 4 categories
  6. Click-through rate (CTR) by category
  7. Top 10 most clicked articles
  8. Clicks by hour of day and by day of week
  9. User reading-history length distribution
  + a summary text file with key numbers

Run:  python 2_eda.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # save charts to files without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

sns.set_theme(style="whitegrid")
OUT = "outputs/eda"
os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=150)
    plt.close(fig)
    print(f"  saved {name}")


# ------------------------------------------------------------------
# Load processed data
# ------------------------------------------------------------------
print("Loading processed data...")
news = pd.read_pickle("processed/news_clean.pkl")
interactions = pd.read_pickle("processed/interactions.pkl")
user_history = pd.read_pickle("processed/user_history.pkl")

# Attach category to every interaction (map is faster than merge on 8.5M rows)
cat_map = news.set_index("news_id")["category"]
interactions["category"] = interactions["news_id"].map(cat_map)
clicks = interactions[interactions["clicked"] == 1]

print("Creating charts...")

# ------------------------------------------------------------------
# 1. Articles per category
# ------------------------------------------------------------------
cat_counts = news["category"].value_counts()
fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(x=cat_counts.values, y=cat_counts.index, ax=ax, color="steelblue")
ax.set_title("Number of News Articles per Category")
ax.set_xlabel("Number of articles")
ax.set_ylabel("Category")
save(fig, "01_articles_per_category.png")

# ------------------------------------------------------------------
# 2. Top 15 subcategories
# ------------------------------------------------------------------
sub_counts = news["subcategory"].value_counts().head(15)
fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(x=sub_counts.values, y=sub_counts.index, ax=ax, color="darkorange")
ax.set_title("Top 15 News Subcategories")
ax.set_xlabel("Number of articles")
ax.set_ylabel("Subcategory")
save(fig, "02_top_subcategories.png")

# ------------------------------------------------------------------
# 3. Article length distribution (words in title + abstract)
# ------------------------------------------------------------------
news["word_count"] = news["text"].str.split().str.len()
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(news["word_count"].clip(upper=150), bins=50, ax=ax, color="seagreen")
ax.set_title("Distribution of Article Length (Title + Abstract)")
ax.set_xlabel("Number of words (capped at 150)")
ax.set_ylabel("Number of articles")
save(fig, "03_article_length.png")

# ------------------------------------------------------------------
# 4. Word cloud of all news
# ------------------------------------------------------------------
all_text = " ".join(news["clean_text"].sample(20000, random_state=42))
wc = WordCloud(width=1400, height=700, background_color="white",
               max_words=150, colormap="viridis").generate(all_text)
fig, ax = plt.subplots(figsize=(14, 7))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
ax.set_title("Most Frequent Words in All News", fontsize=16)
save(fig, "04_wordcloud_all.png")

# ------------------------------------------------------------------
# 5. Word clouds for top 4 categories
# ------------------------------------------------------------------
top4 = cat_counts.index[:4]
fig, axes = plt.subplots(2, 2, figsize=(16, 9))
for ax, cat in zip(axes.flat, top4):
    text = " ".join(news.loc[news["category"] == cat, "clean_text"])
    wc = WordCloud(width=800, height=450, background_color="white",
                   max_words=80, colormap="plasma").generate(text)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(cat.upper(), fontsize=14)
fig.suptitle("Word Clouds for Top 4 Categories", fontsize=16)
save(fig, "05_wordcloud_by_category.png")

# ------------------------------------------------------------------
# 6. Click-through rate (CTR) by category
#    CTR = clicks / times shown  -> which topics do users actually click?
# ------------------------------------------------------------------
ctr = (interactions.groupby("category")["clicked"]
       .agg(["mean", "count"])
       .query("count > 5000")              # ignore tiny categories
       .sort_values("mean", ascending=False))
fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(x=ctr["mean"] * 100, y=ctr.index, ax=ax, color="crimson")
ax.set_title("Click-Through Rate (CTR) by Category")
ax.set_xlabel("CTR (%)")
ax.set_ylabel("Category")
save(fig, "06_ctr_by_category.png")

# ------------------------------------------------------------------
# 7. Top 10 most clicked articles
# ------------------------------------------------------------------
top_clicked = clicks["news_id"].value_counts().head(10)
titles = news.set_index("news_id").loc[top_clicked.index, "title"]
labels = [t[:60] + "..." if len(t) > 60 else t for t in titles]
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x=top_clicked.values, y=labels, ax=ax, color="purple")
ax.set_title("Top 10 Most Clicked News Articles")
ax.set_xlabel("Number of clicks")
ax.set_ylabel("")
save(fig, "07_top_clicked_articles.png")

# ------------------------------------------------------------------
# 8. Clicks by hour of day and day of week
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
hourly = clicks["time"].dt.hour.value_counts().sort_index()
sns.lineplot(x=hourly.index, y=hourly.values, marker="o", ax=axes[0], color="teal")
axes[0].set_title("Clicks by Hour of Day")
axes[0].set_xlabel("Hour (0-23)")
axes[0].set_ylabel("Number of clicks")
axes[0].set_xticks(range(0, 24, 2))

day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
daily = clicks["time"].dt.day_name().value_counts().reindex(day_order)
sns.barplot(x=daily.index, y=daily.values, ax=axes[1], color="slateblue")
axes[1].set_title("Clicks by Day of Week")
axes[1].set_xlabel("")
axes[1].set_ylabel("Number of clicks")
axes[1].tick_params(axis="x", rotation=30)
save(fig, "08_clicks_by_time.png")

# ------------------------------------------------------------------
# 9. User reading-history length
# ------------------------------------------------------------------
hist_len = user_history.groupby("user_id").size()
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(hist_len.clip(upper=150), bins=50, ax=ax, color="goldenrod")
ax.set_title("Number of Articles Read per User")
ax.set_xlabel("Articles read (capped at 150)")
ax.set_ylabel("Number of users")
save(fig, "09_user_history_length.png")

# ------------------------------------------------------------------
# Summary statistics (for the report)
# ------------------------------------------------------------------
summary = f"""
DATASET SUMMARY - MIND-small
=============================
Total unique news articles : {len(news):,}
Number of categories       : {news['category'].nunique()}
Number of subcategories    : {news['subcategory'].nunique()}
Largest category           : {cat_counts.index[0]} ({cat_counts.iloc[0]:,} articles)
Average article length     : {news['word_count'].mean():.1f} words

Total users                : {interactions['user_id'].nunique():,}
Total impressions shown    : {len(interactions):,}
Total clicks               : {len(clicks):,}
Overall click-through rate : {interactions['clicked'].mean():.2%}
Highest-CTR category       : {ctr.index[0]} ({ctr['mean'].iloc[0]:.2%})
Lowest-CTR category        : {ctr.index[-1]} ({ctr['mean'].iloc[-1]:.2%})

Avg articles read per user : {hist_len.mean():.1f}
Median articles per user   : {hist_len.median():.0f}
Peak click hour            : {hourly.idxmax()}:00
Busiest day                : {daily.idxmax()}
Date range                 : {interactions['time'].min().date()} to {interactions['time'].max().date()}
"""
with open(f"{OUT}/summary.txt", "w") as f:
    f.write(summary)
print(summary)
print(f"EDA complete! All charts saved in '{OUT}/'")
