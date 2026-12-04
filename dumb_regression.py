"""Basic OLS Linear Regression baseline (content features only, no user/item IDs).

    python regression_baseline.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LinearRegression

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FEAT_DIR = ROOT / "features" / "latent" / "numerical"
OUT_DIR = ROOT / "regression_analysis"


def metrics(pred, y):
    clipped = np.clip(pred, 1.0, 5.0)
    err = clipped - y
    mse = float(np.mean(err ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(err)))}


def load_numeric_only():
    meta = json.loads((FEAT_DIR / "meta.json").read_text())
    num_block = next(b for b in meta["blocks"] if b["name"] == "numeric")
    start, stop = num_block["start"], num_block["stop"]

    data = {}
    for split in ("train", "validation", "test"):
        X = sparse.load_npz(FEAT_DIR / f"{split}_X.npz").tocsr()[:, start:stop].toarray()
        y = np.load(FEAT_DIR / f"{split}_y.npy").astype(np.float64)
        data[split] = (X, y)
    return data, num_block["columns"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data, cols = load_numeric_only()
    X_tr, y_tr = data["train"]
    X_va, y_va = data["validation"]
    X_te, y_te = data["test"]

    # 1. Global Mean
    mu = float(y_tr.mean())
    rows = [{
        "model": "global_mean",
        "train_mse": metrics(np.full_like(y_tr, mu), y_tr)["mse"],
        "val_mse": metrics(np.full_like(y_va, mu), y_va)["mse"],
        "test_mse": metrics(np.full_like(y_te, mu), y_te)["mse"],
        "test_mae": metrics(np.full_like(y_te, mu), y_te)["mae"],
    }]

    # 2. Plain OLS Linear Regression on numeric recipe features
    ols = LinearRegression()
    ols.fit(X_tr, y_tr)
    rows.append({
        "model": "linear_regression_numeric",
        "train_mse": metrics(ols.predict(X_tr), y_tr)["mse"],
        "val_mse": metrics(ols.predict(X_va), y_va)["mse"],
        "test_mse": metrics(ols.predict(X_te), y_te)["mse"],
        "test_mae": metrics(ols.predict(X_te), y_te)["mae"],
    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "summary_table.csv", index=False)

    md = df.to_markdown(index=False, floatfmt=".4f") if hasattr(df, "to_markdown") else df.to_string(index=False)
    (OUT_DIR / "summary_table.md").write_text(md + "\n")
    (OUT_DIR / "regression_log.txt").write_text(
        f"Features ({len(cols)}): {', '.join(cols)}\n\n{df.to_string(index=False)}\n"
    )
    print(df.to_string(index=False))

    # Simple bar chart
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(rows))
    w = 0.35
    ax.bar(x - w / 2, df["val_mse"], w, label="Val MSE", color="#4C78A8")
    ax.bar(x + w / 2, df["test_mse"], w, label="Test MSE", color="#F58518")
    ax.set_ylabel("MSE (lower is better)")
    ax.set_title("Basic Regression Baseline: Val vs. Test MSE")
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mse_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()