# Data

The pipeline runs on **synthetic data** out of the box (no download needed) via
`src.data_loader.make_synthetic`.

To use a real dataset, drop a CSV here named `ratings.csv` with columns:
`user_id, product_id, rating`, then in the notebook use
`load_ratings("data/ratings.csv")` instead of `make_synthetic()`.

Good options:
- **MovieLens 100k** — https://grouplens.org/datasets/movielens/ (rename columns)
- **Amazon product reviews** samples on Kaggle
