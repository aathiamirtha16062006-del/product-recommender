"""Item-item collaborative filtering.

The idea: two products are "similar" if the same users tend to rate them
similarly. To recommend for a user, look at products they rated highly and
suggest other products most similar to those.

We build a user x item matrix, compute item-item cosine similarity, and
score candidate items by a similarity-weighted average of the user's ratings.

Why item-item (not user-user): item similarities are more stable over time
and there are usually fewer items than users, so it scales better. That's a
clean thing to explain in an interview.
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ItemItemCF:
    def __init__(self):
        self.matrix: pd.DataFrame | None = None      # users x items
        self.sim: pd.DataFrame | None = None         # items x items

    def fit(self, ratings: pd.DataFrame) -> "ItemItemCF":
        self.matrix = ratings.pivot_table(
            index="user_id", columns="product_id", values="rating"
        )
        filled = self.matrix.fillna(0.0)
        sim = cosine_similarity(filled.T)              # transpose -> item vectors
        self.sim = pd.DataFrame(
            sim, index=self.matrix.columns, columns=self.matrix.columns
        )
        return self

    def recommend(self, user_id: str, n: int = 5) -> list[tuple[str, float]]:
        if self.matrix is None or user_id not in self.matrix.index:
            return []

        user_ratings = self.matrix.loc[user_id].dropna()
        scores: dict[str, float] = {}
        weight_sums: dict[str, float] = {}

        for item, rating in user_ratings.items():
            similar = self.sim[item]
            for cand, s in similar.items():
                if cand in user_ratings.index or s <= 0:
                    continue  # skip already-rated items and non-positive sim
                scores[cand] = scores.get(cand, 0.0) + s * rating
                weight_sums[cand] = weight_sums.get(cand, 0.0) + s

        ranked = [
            (item, scores[item] / weight_sums[item])
            for item in scores
            if weight_sums[item] > 0
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:n]
