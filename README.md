# News Analytics & Personalized Recommendation System

A machine-learning system that analyzes news articles (category, sentiment, topics) and
recommends personalized news to each user, built on the **Microsoft MIND-small** dataset.

## Dataset

**MIND-small (Microsoft News Dataset)**: 65,238 news articles, 50,000 users, 230,117 user
sessions and 8.58 million impressions (4.05% click rate).

- Download: https://huggingface.co/datasets/Recommenders/MIND/tree/main
  (`MINDsmall_train.zip` and `MINDsmall_dev.zip`)
- Unzip into `data/train/` and `data/dev/`.
- Files used: `news.tsv` (article info) and `behaviors.tsv` (user click logs).

## Project structure

```
News_Analytics_Personalized_Recommendation/
├── data/                    # raw MIND-small files (train/, dev/)
├── processed/               # cleaned data (created by step 1)
├── models/                  # trained models (created by steps 3 and 5)
├── outputs/                 # all charts and result tables
├── 1_preprocessing.py       # text cleaning + interaction tables
├── 2_eda.py                 # exploratory data analysis (9 charts)
├── 3_classification.py      # news category classification
├── 4_sentiment_topics.py    # sentiment analysis + topic modelling
├── 5_recommendation.py      # train + evaluate hybrid recommender
├── recommender.py           # hybrid recommender class (shared)
├── app.py                   # Streamlit web app
└── requirements.txt
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## How to run (in order)

```
python 1_preprocessing.py
python 2_eda.py
python 3_classification.py
python 4_sentiment_topics.py
python 5_recommendation.py
streamlit run app.py
```

## Methodology

| Stage | Technique |
|---|---|
| Preprocessing | Lowercasing, punctuation removal, stopword removal, lemmatization (NLTK) |
| Feature extraction | TF-IDF (unigrams + bigrams, 20,000 features) |
| Classification | Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| Sentiment analysis | VADER (compound score → Positive / Neutral / Negative) |
| Topic discovery | K-Means (Elbow + Silhouette to choose K), LDA |
| Recommendation | Hybrid = Content-based (TF-IDF + cosine similarity) + Collaborative filtering (Truncated SVD) + Popularity |
| Evaluation | Accuracy/Precision/Recall/F1 (classification); AUC, MRR, nDCG@5/10, HitRate@5 (recommendation) |

## Recommendation results (5,000 unseen dev sessions)

| Method | AUC | MRR | nDCG@5 | nDCG@10 | HitRate@5 |
|---|---|---|---|---|---|
| Random | 0.5020 | 0.2176 | 0.2191 | 0.2818 | 0.3760 |
| Popularity | 0.5268 | 0.2332 | 0.2408 | 0.3012 | 0.4126 |
| Collaborative (SVD) | 0.5179 | 0.2310 | 0.2387 | 0.2985 | 0.4114 |
| Content-based (TF-IDF) | 0.5800 | 0.2758 | 0.2950 | 0.3560 | 0.4900 |
| **Hybrid** | **0.5848** | 0.2751 | **0.2956** | 0.3541 | **0.4904** |

The best hybrid weights, found by grid search on a separate tuning set, are content 0.6,
collaborative 0.1 and popularity 0.3.

On personalization quality, 70.5% of recommendations come from each user's top-3 categories,
and the personalization score (1 − overlap between users' recommendation lists) is 0.978.

**Key insight:** content-based filtering carries most of the weight because news articles
are short-lived. Most articles in the test period are new and have no click history, which
is the *cold-start problem* that limits collaborative filtering in news recommendation.

## Web app features

- **Overview:** dataset statistics and key charts
- **For You:** personalized recommendations for any user, with "Because you read…" explanations
- **New User:** pick topics and headlines to get instant recommendations (cold start)
- **Analyze Headline:** predict category and sentiment, and find similar articles
- **Explore News:** search and filter all articles
- **Model Results:** all evaluation charts
- **Live weight sliders:** adjust the hybrid weights and see the recommendations change

## Reference

Wu, F. et al. (2020). *MIND: A Large-scale Dataset for News Recommendation.* ACL 2020.
