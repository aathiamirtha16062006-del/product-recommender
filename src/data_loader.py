"""Load and prep the ratings data.

Expects a CSV with columns: user_id, product_id, rating.
Works with any such dataset — MovieLens, an Amazon reviews sample, or the
synthetic generator below for a zero-download demo.
"""
import numpy as np
import pandas as pd


def load_ratings(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"user_id", "product_id", "rating"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    return df


def make_synthetic(n_users: int = 200, n_items: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate ratings with latent taste clusters so recommendations are
    actually meaningful (users in a cluster like similar items). Lets the
    whole pipeline run without downloading anything."""
    rng = np.random.default_rng(seed)
    n_clusters = 4
    user_cluster = rng.integers(0, n_clusters, n_users)
    item_cluster = rng.integers(0, n_clusters, n_items)

    rows = []
    for u in range(n_users):
        # Users mostly explore items in their own taste cluster (with some
        # exploration outside it), which is what makes CF learnable.
        own = np.where(item_cluster == user_cluster[u])[0]
        other = np.where(item_cluster != user_cluster[u])[0]
        n_own = min(len(own), 12)
        n_other = min(len(other), 4)
        chosen = np.concatenate([
            rng.choice(own, size=n_own, replace=False),
            rng.choice(other, size=n_other, replace=False),
        ])
        for i in chosen:
            base = 4.6 if user_cluster[u] == item_cluster[i] else 2.2
            rating = float(np.clip(rng.normal(base, 0.5), 1, 5).round())
            rows.append((f"u{u}", f"p{i}", rating))
    return pd.DataFrame(rows, columns=["user_id", "product_id", "rating"])
