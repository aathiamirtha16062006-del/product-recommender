# Product Recommendation System

A recommender that suggests products a user hasn't seen but is likely to rate
highly — learned purely from rating patterns across users (collaborative
filtering). It's evaluated properly with a train/test split and **precision@k**,
reaching **precision@5 ≈ 0.41** on the demo data (far above a random baseline).

Built with **pandas**, **scikit-learn**, and a Jupyter notebook walkthrough.

---

## What it does

The model uses **item-item collaborative filtering**: two products are
considered similar if the same users tend to rate them alike. To recommend for a
user, it looks at the products they rated highly and surfaces the most similar
products they haven't seen yet.

Crucially, it doesn't just produce recommendations — it **measures** them. Part
of the ratings are held out as a test set, and precision@k answers "of the items
I recommended, how many did the user actually like?" That turns "the results
look nice" into a number you can defend and improve.

It runs on built-in **synthetic data** (no download needed), and you can drop in
a real dataset (MovieLens, Amazon reviews) to go further.

---

## Tech stack

| Piece | Choice | Why |
|---|---|---|
| Data handling | pandas | Build the user × item ratings matrix |
| Similarity | scikit-learn (cosine) | Compute item-item similarity |
| Evaluation | custom precision@k | The metric that actually matters for top-k recs |
| Walkthrough | Jupyter notebook | Tells the analysis story end to end |

---

## Project structure

```
product-recommender/
├── src/
│   ├── data_loader.py     # load a ratings CSV, or generate synthetic data
│   ├── collaborative.py   # item-item CF model (fit / recommend)  ← the core
│   └── evaluate.py        # train/test split + precision@k
├── notebooks/
│   └── 01_recommender.ipynb   # full analysis (with results baked in)
├── data/README.md         # how to plug in a real dataset
├── run_demo.py            # one-command end-to-end demo
└── requirements.txt
```

---

## Quick start

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# one-command demo: generate data, train, recommend, evaluate
$env:PYTHONPATH="."; python run_demo.py
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=. python run_demo.py
```

Expected output:
```
Ratings: 3149 rows, 200 users, 60 items

Top-5 recommendations for u0:
  p20: predicted 4.41
  ...

precision@5 = 0.413
```

### Explore the full analysis
```bash
jupyter notebook notebooks/01_recommender.ipynb
```
Then run all cells (Cell → Run All). The notebook is already executed, so it
also renders with results directly on GitHub.

---

## Using a real dataset

Drop a CSV into `data/` named `ratings.csv` with columns
`user_id, product_id, rating`, then in the notebook swap `make_synthetic()` for
`load_ratings("data/ratings.csv")`. Good sources are listed in `data/README.md`
(MovieLens 100k, Amazon reviews samples).

---

## Why item-item collaborative filtering

Item similarities are more stable over time than user tastes, and there are
usually fewer items than users — so the similarity matrix is smaller and can be
precomputed and cached. This is why large-scale systems often prefer it. The
natural extensions are a **popularity baseline** (to beat) and **matrix
factorization / SVD** (to compare against).

---

## Roadmap

- [ ] Plug in a real dataset (MovieLens / Amazon) and re-measure
- [ ] Add a popularity baseline and show CF beats it
- [ ] Add matrix factorization (SVD) and compare precision@k
- [ ] Handle the cold-start problem (new users/items)
- [ ] Add charts: rating distribution, precision@k vs k

---

Built as a portfolio project for the Flipkart GRiD 8.0 Data Science track.
