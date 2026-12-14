import pandas as pd
news = pd.read_csv("data/train/news.tsv", sep="\t", header=None,
    names=["news_id","category","subcategory","title","abstract","url","title_entities","abstract_entities"])
behaviors = pd.read_csv("data/train/behaviors.tsv", sep="\t", header=None,
    names=["impression_id","user_id","time","history","impressions"])
print("News articles:", news.shape)
print("User sessions:", behaviors.shape)
print(news[["category","title"]].head())
print(news[["category","title"]].head())
