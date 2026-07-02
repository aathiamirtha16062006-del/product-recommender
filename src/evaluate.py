"""Offline evaluation with a leave-out test split.

precision@k: of the k items we recommended, how many did the user actually
rate highly in the held-out set? This turns "the recommendations look nice"
into a number you can report — which is exactly what a data-science reviewer
wants to see.
"""
import numpy as np
import pandas as pd

from src.collaborative import ItemItemCF


def train_test_split_ratings(ratings: pd.DataFrame, test_frac: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < test_frac
    return ratings[~mask].copy(), ratings[mask].copy()


def precision_at_k(ratings: pd.DataFrame, k: int = 5, like_threshold: float = 4.0) -> float:
    train, test = train_test_split_ratings(ratings)
    model = ItemItemCF().fit(train)

    liked = (
        test[test["rating"] >= like_threshold]
        .groupby("user_id")["product_id"].apply(set).to_dict()
    )

    hits, total = 0, 0
    for user, liked_items in liked.items():
        recs = [item for item, _ in model.recommend(user, n=k)]
        if not recs:
            continue
        hits += len(set(recs) & liked_items)
        total += len(recs)

    return hits / total if total else 0.0
