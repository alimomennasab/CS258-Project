# Latent factor model — user id, recipe id
# python feats.py --model latent --preset baseline
# python feats.py --model latent --preset numerical
# python feats.py --model latent --preset categorical
# python feats.py --model latent --preset tfidf
#
# SVD++ — user id, recipe id. Full train history is history.npz
# python feats.py --model svdpp --preset baseline
# python feats.py --model svdpp --preset numerical
# python feats.py --model svdpp --preset categorical
# python feats.py --model svdpp --preset tfidf
#
# Latent factor model with timestamp — user id, recipe id, rating timestamp
# python feats.py --model time --preset baseline
# python feats.py --model time --preset numerical
# python feats.py --model time --preset categorical
# python feats.py --model time --preset tfidf

"""Build one feature matrix.

    python feats.py --model svdpp --preset tfidf

--model    latent | svdpp | time
--preset   baseline | numerical | categorical | tfidf

Rating 0 is dropped. Numeric columns are log1p'd then z-scored.
Recipe 261647 minutes is set to 97 (overflow in the raw file).
SVD++ history is history.npz, not a column in X.
"""

import argparse
import ast
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "features"
SPLITS = ["train", "validation", "test"]
NUTRITION = ["calories", "total_fat", "sugar", "sodium", "protein", "saturated_fat", "carbs"]
NUM = ["minutes"] + NUTRITION + ["n_steps", "n_ingredients", "recipe_wc", "review_wc"]
PRESETS = {
    "baseline": [],
    "numerical": ["minutes", "nutrition", "n_steps", "n_ingredients", "recipe_wc", "review_wc"],
    "categorical": ["minutes", "nutrition", "n_steps", "n_ingredients", "recipe_wc", "review_wc", "tags", "year"],
    "tfidf": ["minutes", "nutrition", "n_steps", "n_ingredients", "recipe_wc", "review_wc", "tags", "year", "ingredients"],
}
MODELS = {"latent": ["user", "item"], "svdpp": ["user", "item"], "time": ["user", "item", "time"]}
GRANOLA_ID, GRANOLA_MINUTES = 261647, 97


def parse_list(value):
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else []
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def one_hot(ids, n):
    ids = np.asarray(ids, np.int32)
    return sparse.csr_matrix((np.ones(len(ids), np.float32), (np.arange(len(ids)), ids)), shape=(len(ids), n))


def log_scale(mats):
    scaler = StandardScaler().fit(np.log1p(np.maximum(mats[0], 0)))
    return [scaler.transform(np.log1p(np.maximum(m, 0))).astype(np.float32) for m in mats]


def zscore(vals):
    mean, std = float(vals[0].mean()), float(vals[0].std()) or 1.0
    return [((v - mean) / std).astype(np.float32).reshape(-1, 1) for v in vals]


def lookup(recipes, frame, name):
    values = recipes.reindex(frame["recipe_id"])[name]
    if name in ("tags", "ingredients"):
        return [v if isinstance(v, list) else [] for v in values]
    return values.fillna(0).to_numpy(np.float32)


def load_ingr_map(path):
    shim = types.ModuleType("pandas.core.indexes.numeric")
    shim.Int64Index = shim.Float64Index = shim.UInt64Index = shim.NumericIndex = pd.Index
    sys.modules["pandas.core.indexes.numeric"] = shim
    frame = pickle.load(open(path, "rb"))
    return dict(zip(frame["raw_ingr"], frame["id"].astype(int)))


def load_splits(data_dir):
    out = {}
    for name in SPLITS:
        frame = pd.read_csv(data_dir / f"interactions_{name}.csv")
        frame = frame.loc[frame["rating"] > 0].reset_index(drop=True)
        frame["date"] = pd.to_datetime(frame["date"])
        out[name] = frame
    return out


def load_recipes(data_dir, recipe_ids):
    raw = pd.read_csv(
        data_dir / "RAW_recipes.csv",
        usecols=["id", "name", "minutes", "submitted", "tags", "nutrition", "n_steps", "steps", "description", "ingredients", "n_ingredients"],
    )
    raw = raw.loc[raw["id"].isin(recipe_ids)]
    ingr_map = load_ingr_map(data_dir / "ingr_map.pkl")
    rows = []
    for rec in raw.itertuples(index=False):
        nut = (parse_list(rec.nutrition) + [0] * 7)[:7]
        steps = " ".join(map(str, parse_list(rec.steps)))
        name = rec.name if isinstance(rec.name, str) else ""
        desc = rec.description if isinstance(rec.description, str) else ""
        ids, seen = [], set()
        for item in parse_list(rec.ingredients):
            key = item if isinstance(item, str) else str(item)
            ing_id = ingr_map.get(key)
            if ing_id is not None and ing_id not in seen:
                seen.add(ing_id)
                ids.append(ing_id)
        rows.append({
            "recipe_id": int(rec.id),
            "minutes": GRANOLA_MINUTES if int(rec.id) == GRANOLA_ID else rec.minutes,
            "n_steps": rec.n_steps,
            "n_ingredients": rec.n_ingredients,
            "year": int(str(rec.submitted)[:4]),
            "recipe_wc": len(f"{name} {desc} {steps}".split()),
            "tags": [str(t) for t in parse_list(rec.tags) if str(t)],
            "ingredients": ids,
            **dict(zip(NUTRITION, nut)),
        })
    return pd.DataFrame(rows).set_index("recipe_id")


def add_review_counts(data_dir, frames):
    reviews = pd.read_csv(data_dir / "RAW_interactions.csv", usecols=["user_id", "recipe_id", "date", "review"])
    reviews["date"] = pd.to_datetime(reviews["date"])
    reviews["review_wc"] = reviews["review"].fillna("").str.replace("<br/>", " ", regex=False).str.split().str.len()
    reviews = reviews.groupby(["user_id", "recipe_id", "date"], as_index=False)["review_wc"].mean()
    for name in frames:
        frames[name] = frames[name].merge(reviews, on=["user_id", "recipe_id", "date"], how="left")
        frames[name]["review_wc"] = frames[name]["review_wc"].fillna(0)


def encode_tags(splits):
    enc = MultiLabelBinarizer(sparse_output=True)
    enc.fit(splits[0])
    known = set(enc.classes_)
    return [enc.transform([[x for x in row if x in known] for row in rows]) for rows in splits]


def encode_tfidf(splits):
    docs = [[" ".join(map(str, row)) for row in rows] for rows in splits]
    vec = TfidfVectorizer(token_pattern=r"\d+").fit(docs[0])
    return [vec.transform(d).astype(np.float32) for d in docs]


def implicit_history(train, n_users, n_items):
    rows, cols = [], []
    for user, items in train.groupby("u")["i"]:
        uniq = np.unique(items.to_numpy(np.int32))
        rows.append(np.full(uniq.size, int(user), np.int32))
        cols.append(uniq)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(rows.size, np.float32), (rows, cols)), shape=(n_users, n_items))


def build(model, preset, data_dir=DATA, out_dir=OUT):
    feats = MODELS[model] + PRESETS[preset]
    print("features:", ", ".join(feats))
    frames = load_splits(data_dir)
    if "review_wc" in feats:
        add_review_counts(data_dir, frames)
    ordered = [frames[n] for n in SPLITS]
    n_users = int(max(f["u"].max() for f in ordered)) + 1
    n_items = int(max(f["i"].max() for f in ordered)) + 1
    need_recipes = set(feats) - {"user", "item", "time", "review_wc"}
    recipes = load_recipes(data_dir, pd.concat(ordered)["recipe_id"]) if need_recipes else None

    parts, names = {s: [] for s in SPLITS}, []

    def add(name, mats):
        names.append(name)
        for split, mat in zip(SPLITS, mats):
            parts[split].append(sparse.csr_matrix(mat, dtype=np.float32))

    add("user_id", [one_hot(f["u"], n_users) for f in ordered])
    add("recipe_id", [one_hot(f["i"], n_items) for f in ordered])
    if "time" in feats:
        add("rating_timestamp", zscore([(f["date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy() for f in ordered]))
    numeric_names = []
    if set(feats) & set(PRESETS["numerical"]):
        numeric_names = [c for c in NUM if c != "review_wc" or "review_wc" in feats]
        raw = [np.column_stack([lookup(recipes, f, c) if c != "review_wc" else f["review_wc"].to_numpy(np.float32) for c in numeric_names]) for f in ordered]
        add("numeric", log_scale(raw))
    if "tags" in feats:
        add("tags", encode_tags([lookup(recipes, f, "tags") for f in ordered]))
    if "year" in feats:
        add("submission_year", zscore([lookup(recipes, f, "year") for f in ordered]))
    if "ingredients" in feats:
        add("ingredients", encode_tfidf([lookup(recipes, f, "ingredients") for f in ordered]))

    dest = Path(out_dir) / model / preset
    dest.mkdir(parents=True, exist_ok=True)
    meta_blocks, start = [], 0
    for name, width in zip(names, [m.shape[1] for m in parts["train"]]):
        info = {"name": name, "start": start, "stop": start + width}
        if name == "numeric":
            info["columns"] = numeric_names
        meta_blocks.append(info)
        start += width
    for split, frame in zip(SPLITS, ordered):
        X = sparse.hstack(parts[split], format="csr", dtype=np.float32)
        sparse.save_npz(dest / f"{split}_X.npz", X)
        np.save(dest / f"{split}_y.npy", frame["rating"].to_numpy(np.float32))
        np.savez_compressed(
            dest / f"{split}_ids.npz",
            u=frame["u"].to_numpy(np.int32),
            i=frame["i"].to_numpy(np.int32),
            user_id=frame["user_id"].to_numpy(np.int64),
            recipe_id=frame["recipe_id"].to_numpy(np.int64),
            date=(frame["date"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(np.int32),
        )
        print(f"{split}: {X.shape[0]:,} x {X.shape[1]:,}")
    if model == "svdpp":
        sparse.save_npz(dest / "history.npz", implicit_history(frames["train"], n_users, n_items))
    ids = {b["name"] for b in meta_blocks if b["name"] in {"user_id", "recipe_id"}}
    (dest / "meta.json").write_text(json.dumps({
        "model": model, "preset": preset, "features": feats, "blocks": meta_blocks,
        "id_blocks": [b["name"] for b in meta_blocks if b["name"] in ids],
        "side_blocks": [b["name"] for b in meta_blocks if b["name"] not in ids],
    }, indent=2))
    print("wrote", dest)
    return dest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--preset", required=True, choices=list(PRESETS))
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--out-dir", type=Path, default=OUT)
    args = p.parse_args()
    build(args.model, args.preset, args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
