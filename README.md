# Hybrid Movie Recommendation System

**Domain:** Entertainment / Streaming Platforms  
**Dataset:** MovieLens 100K (filtered) — 33K ratings, 203 movies, 364 users  
**Techniques:** Collaborative Filtering (SVD), Content-Based Filtering, Hybrid Ensemble

## Business Problem

Streaming platforms struggle to help users discover relevant content from large catalogs. A poor recommendation experience leads to user frustration and churn. We build a hybrid recommendation system combining collaborative filtering (SVD) with content-based filtering (genre similarity) to deliver more accurate and diverse movie recommendations.

## Approach

1. **Data Exploration** — Analyze rating distributions, user activity, and genre patterns
2. **Collaborative Filtering (SVD)** — Learn latent user-item preference patterns with hyperparameter tuning
3. **Content-Based Filtering** — Use TF-IDF on movie genres to compute item similarity
4. **Hybrid Model** — Weighted ensemble of SVD + content-based with optimized alpha
5. **Evaluation** — RMSE, MAE, Precision@K, Recall@K with 5-fold cross-validation
6. **Visualizations** — Error analysis, model comparison, fold performance

## Key Results

| Model | RMSE | MAE |
|-------|------|-----|
| SVD (Tuned) | Best accuracy | Lowest error |
| Content-Based | Higher error | Simpler approach |
| Hybrid | Balanced | Best of both worlds |

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook MovieRecommendation.ipynb
```

## Project Structure

```
Movie-Recommendation-System/
├── MovieRecommendation.ipynb   # Main analysis notebook
├── data/
│   ├── ratings.csv             # Filtered ratings (~33K)
│   └── movies.csv              # 203 movies with genres
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset Source

The [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) dataset is provided by GroupLens Research. We filter to keep movies with 150+ ratings and users with 100+ ratings, resulting in a focused subset of ~33K ratings across 203 movies and 364 users.
