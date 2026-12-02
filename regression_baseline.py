"""Ridge regression baseline across all 4 feature presets.

    python regression_baseline.py

Reads pre-built sparse matrices from features/latent/<preset>/ and writes
logs, tables (CSV + Markdown), and charts (PNG) to regression_analysis/.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FEAT_ROOT = ROOT / "features" / "latent"
OUT_DIR = ROOT / "regression_analysis"
PRESETS = ["baseline", "numerical", "categorical", "tfidf"]
ALPHAS = [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]


def metrics(pred, y):
    clipped = np.clip(pred, 1.0, 5.0)
    err = clipped - y
    mse = float(np.mean(err ** 2))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
    }


def load_preset(preset):
    d = FEAT_ROOT / preset
    if not (d / "train_X.npz").exists():
        raise FileNotFoundError(
            f"Missing {d / 'train_X.npz'}. Run: python feats.py --model latent --preset {preset}"
        )
    data = {}
    for split in ("train", "validation", "test"):
        X = sparse.load_npz(d / f"{split}_X.npz").tocsr()
        y = np.load(d / f"{split}_y.npy").astype(np.float64)
        data[split] = (X, y)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    return data, meta


def plot_mse_comparison(rows, out_path):
    labels = [r["model"] for r in rows]
    val_mses = [r["val_mse"] for r in rows]
    test_mses = [r["test_mse"] for r in rows]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - w / 2, val_mses, w, label="Val MSE", color="#4C78A8")
    b2 = ax.bar(x + w / 2, test_mses, w, label="Test MSE", color="#F58518")

    ax.set_ylabel("MSE (lower is better)")
    ax.set_title("Ridge Regression Baseline: Validation vs. Test MSE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_alpha_sweep(sweep_history, out_path):
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for preset, pts in sweep_history.items():
        alphas = [p["alpha"] for p in pts]
        val_mses = [p["val_mse"] for p in pts]
        ax.plot(alphas, val_mses, marker="o", label=preset)

    ax.set_xscale("log")
    ax.set_xlabel("L2 Regularization (alpha, log scale)")
    ax.set_ylabel("Validation MSE")
    ax.set_title("Ridge Regularization Sweep by Feature Preset")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_residuals(y_true, y_pred, title, out_path):
    clipped = np.clip(y_pred, 1.0, 5.0)
    residuals = clipped - y_true

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].hist(clipped, bins=30, alpha=0.75, color="#4C78A8", edgecolor="white")
    axes[0].set_title(f"Predicted Rating Distribution ({title})")
    axes[0].set_xlabel("Predicted Rating (clipped to [1, 5])")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].hist(residuals, bins=40, alpha=0.75, color="#E45756", edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title(f"Test Residual Distribution ({title})")
    axes[1].set_xlabel("Prediction Error (pred - actual)")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log("======== Ridge Regression Baseline ========")
    summary_rows = []
    sweep_history = {}
    best_overall = None

    # 1. Trivial Global Mean baseline (using baseline split targets)
    base_data, _ = load_preset("baseline")
    _, y_tr = base_data["train"]
    _, y_va = base_data["validation"]
    _, y_te = base_data["test"]
    mu = float(y_tr.mean())
    va_m = metrics(np.full_like(y_va, mu), y_va)
    te_m = metrics(np.full_like(y_te, mu), y_te)
    log(f"\n[global_mean] mu={mu:.4f} | val MSE={va_m['mse']:.4f} | test MSE={te_m['mse']:.4f}")
    summary_rows.append({
        "model": "global_mean",
        "n_features": 0,
        "best_alpha": None,
        "train_mse": metrics(np.full_like(y_tr, mu), y_tr)["mse"],
        "val_mse": va_m["mse"],
        "val_rmse": va_m["rmse"],
        "val_mae": va_m["mae"],
        "test_mse": te_m["mse"],
        "test_rmse": te_m["rmse"],
        "test_mae": te_m["mae"],
        "fit_sec": 0.0,
    })

    # 2. Ridge regression per preset
    for preset in PRESETS:
        log(f"\n-------- preset: {preset} --------")
        data, meta = load_preset(preset)
        X_tr, y_tr = data["train"]
        X_va, y_va = data["validation"]
        X_te, y_te = data["test"]
        log(f"shapes: train={X_tr.shape}, val={X_va.shape}, test={X_te.shape}")

        sweep_history[preset] = []
        best_preset = None

        for alpha in ALPHAS:
            t0 = time.time()
            reg = Ridge(alpha=alpha, solver="lsqr", max_iter=500, tol=1e-4)
            reg.fit(X_tr, y_tr)
            dt = time.time() - t0

            tr_m = metrics(reg.predict(X_tr), y_tr)
            va_m = metrics(reg.predict(X_va), y_va)
            log(
                f"  alpha={alpha:<6g}  train MSE={tr_m['mse']:.4f}  "
                f"val MSE={va_m['mse']:.4f}  ({dt:.1f}s)"
            )
            sweep_history[preset].append({
                "alpha": alpha,
                "train_mse": tr_m["mse"],
                "val_mse": va_m["mse"],
                "fit_sec": round(dt, 2),
            })

            if best_preset is None or va_m["mse"] < best_preset["va_m"]["mse"]:
                te_pred = reg.predict(X_te)
                te_m = metrics(te_pred, y_te)
                best_preset = {
                    "alpha": alpha,
                    "tr_m": tr_m,
                    "va_m": va_m,
                    "te_m": te_m,
                    "te_pred": te_pred,
                    "y_te": y_te,
                    "fit_sec": round(dt, 2),
                }

        log(
            f"  >> BEST {preset}: alpha={best_preset['alpha']} | "
            f"val MSE={best_preset['va_m']['mse']:.4f} | "
            f"test MSE={best_preset['te_m']['mse']:.4f} | "
            f"test MAE={best_preset['te_m']['mae']:.4f}"
        )

        row = {
            "model": f"ridge_{preset}",
            "n_features": int(X_tr.shape[1]),
            "best_alpha": best_preset["alpha"],
            "train_mse": best_preset["tr_m"]["mse"],
            "val_mse": best_preset["va_m"]["mse"],
            "val_rmse": best_preset["va_m"]["rmse"],
            "val_mae": best_preset["va_m"]["mae"],
            "test_mse": best_preset["te_m"]["mse"],
            "test_rmse": best_preset["te_m"]["rmse"],
            "test_mae": best_preset["te_m"]["mae"],
            "fit_sec": best_preset["fit_sec"],
        }
        summary_rows.append(row)

        if best_overall is None or row["val_mse"] < best_overall["row"]["val_mse"]:
            best_overall = {"row": row, "te_pred": best_preset["te_pred"], "y_te": best_preset["y_te"]}

    # 3. Save tables
    df = pd.DataFrame(summary_rows)
    df.to_csv(OUT_DIR / "summary_table.csv", index=False)

    md_lines = [
        "| Model | Features | Best Alpha | Train MSE | Val MSE | Test MSE | Test RMSE | Test MAE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        alpha_str = "-" if r["best_alpha"] is None else f"{r['best_alpha']:g}"
        md_lines.append(
            f"| `{r['model']}` | {r['n_features']:,} | {alpha_str} | "
            f"{r['train_mse']:.4f} | {r['val_mse']:.4f} | {r['test_mse']:.4f} | "
            f"{r['test_rmse']:.4f} | {r['test_mae']:.4f} |"
        )
    md_table = "\n".join(md_lines)
    (OUT_DIR / "summary_table.md").write_text(md_table + "\n")

    log("\n======== Summary Table ========")
    log(md_table)

    # 4. Save structured JSON + plain-text log
    (OUT_DIR / "results.json").write_text(
        json.dumps({"summary": summary_rows, "alpha_sweep": sweep_history}, indent=2)
    )
    (OUT_DIR / "regression_log.txt").write_text("\n".join(log_lines) + "\n")

    # 5. Save charts
    plot_mse_comparison(summary_rows, OUT_DIR / "mse_comparison.png")
    plot_alpha_sweep(sweep_history, OUT_DIR / "alpha_sweep.png")
    plot_residuals(
        best_overall["y_te"],
        best_overall["te_pred"],
        best_overall["row"]["model"],
        OUT_DIR / "residuals_best.png",
    )

    log(f"\nSaved all outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()