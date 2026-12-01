"""Find extreme values in the numeric features

    python data_explore.py
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
NUTRITION = ["calories", "total_fat", "sugar", "sodium", "protein", "saturated_fat", "carbs"]
SANITY = {
    "minutes": 60 * 24 * 7,
    "calories": 20000,
    "total_fat": 1000,
    "sugar": 1000,
    "sodium": 1000,
    "protein": 1000,
    "saturated_fat": 1000,
    "carbs": 1000,
    "n_steps": 100,
    "n_ingredients": 50,
    "recipe_wc": 5000,
    "review_wc": 2000,
}


def parse_nutrition(value):
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else []
    except (ValueError, SyntaxError):
        parsed = []
    parsed = list(parsed)[:7] if isinstance(parsed, list) else []
    return parsed + [0] * (7 - len(parsed))


def report(name, values, ids, labels):
    values = np.asarray(values, dtype=np.float64)
    ids = np.asarray(ids)
    labels = np.asarray(labels)
    median, p99, p995, maximum = np.quantile(values, [0.5, 0.99, 0.995, 1])
    cap = SANITY.get(name)
    print(f"\n{name}")
    print(f"  min {values.min():.4g}   median {median:.4g}   p99 {p99:.4g}   p99.5 {p995:.4g}   max {maximum:.4g}")
    print(f"  {(values == 0).sum():,} zeros")
    print(f"  {(values > p995).sum():,} above the 99.5th percentile")
    if cap is not None:
        print(f"  {(values > cap).sum():,} above {cap:g}")
    order = np.argsort(values)[-5:][::-1]
    for i in order:
        label = str(labels[i]).replace("\n", " ")[:70]
        print(f"    {ids[i]}  {values[i]:.4g}  {label}")


def main():
    recipes = pd.read_csv(
        DATA / "RAW_recipes.csv",
        usecols=["id", "name", "minutes", "nutrition", "n_steps", "n_ingredients", "description", "steps"],
    )
    nutrition = np.vstack(recipes["nutrition"].map(parse_nutrition))
    recipe_wc = (
        recipes["name"].fillna("").str.split().str.len().fillna(0)
        + recipes["description"].fillna("").str.split().str.len().fillna(0)
        + recipes["steps"].fillna("").str.split().str.len().fillna(0)
    )
    names = recipes["name"].fillna("")
    ids = recipes["id"]

    print(f"recipes: {len(recipes):,}")
    report("minutes", recipes["minutes"], ids, names)
    for i, name in enumerate(NUTRITION):
        report(name, nutrition[:, i], ids, names)
    report("n_steps", recipes["n_steps"], ids, names)
    report("n_ingredients", recipes["n_ingredients"], ids, names)
    report("recipe_wc", recipe_wc, ids, names)

    reviews = pd.read_csv(DATA / "RAW_interactions.csv", usecols=["user_id", "recipe_id", "review"])
    review_wc = reviews["review"].fillna("").str.split().str.len().fillna(0)
    review_label = reviews["user_id"].astype(str) + " / recipe " + reviews["recipe_id"].astype(str)
    print(f"\nreviews: {len(reviews):,}")
    report("review_wc", review_wc, reviews["recipe_id"], review_label)


if __name__ == "__main__":
    main()
