"""Quick end-to-end demo: generate data, train, recommend, evaluate.
Run: PYTHONPATH=. python run_demo.py
"""
from src.data_loader import make_synthetic
from src.collaborative import ItemItemCF
from src.evaluate import precision_at_k

ratings = make_synthetic()
print(f"Ratings: {len(ratings)} rows, "
      f"{ratings.user_id.nunique()} users, {ratings.product_id.nunique()} items")

model = ItemItemCF().fit(ratings)
recs = model.recommend("u0", n=5)
print("\nTop-5 recommendations for u0:")
for item, score in recs:
    print(f"  {item}: predicted {score:.2f}")

p_at_5 = precision_at_k(ratings, k=5)
print(f"\nprecision@5 = {p_at_5:.3f}")
