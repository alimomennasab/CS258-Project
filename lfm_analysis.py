"""Generate tables, logs, and charts for the Latent Factor Model runs.

    python lfm_analysis.py

Reads train_log.json, test_pred.npy, and test_y.npy from features/latent/<preset>/
and writes all outputs to lfm_analysis/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FEAT_ROOT = ROOT / "features" / "latent"
OUT_DIR = ROOT / "lfm_analysis"
PRESETS = ["baseline", "numerical", "categorical", "tfidf"]


def compute_metrics(pred, y):
    clipped = np.clip(pred, 1.0, 5.0)
    err = clipped - y
    mse = float(np.mean(err ** 2))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
    }


def plot_mse_comparison(rows, out_path):
    labels = [r["preset"] for r in rows]
    val_mses = [r["val_mse"] for r in rows]
    test_mses = [r["test_mse"] for r in rows]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    b1 = ax.bar(x - w / 2, val_mses, w, label="Val MSE", color="#4C78A8")
    b2 = ax.bar(x + w / 2, test_mses, w, label="Test MSE", color="#F58518")

    ax.set_ylabel("MSE (lower is better)")
    ax.set_title("Latent Factor Model: Validation vs. Test MSE by Feature Preset")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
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


def plot_learning_curves(curves, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    for preset, epochs in curves.items():
        ep = [e["epoch"] for e in epochs]
        tr = [e["train_mse"] for e in epochs]
        va = [e["val_mse"] for e in epochs]
        axes[0].plot(ep, tr, marker="o", markersize=3, label=preset)
        axes[1].plot(ep, va, marker="o", markersize=3, label=preset)

    axes[0].set_title("Training MSE per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train MSE")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("Validation MSE per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val MSE")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_residuals(y_true, y_pred, preset_name, out_path):
    clipped = np.clip(y_pred, 1.0, 5.0)
    residuals = clipped - y_true

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].hist(clipped, bins=30, alpha=0.75, color="#4C78A8", edgecolor="white")
    axes[0].set_title(f"Predicted Rating Distribution (LFM {preset_name})")
    axes[0].set_xlabel("Predicted Rating (clipped to [1, 5])")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].hist(residuals, bins=40, alpha=0.75, color="#E45756", edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title(f"Test Residual Distribution (LFM {preset_name})")
    axes[1].set_xlabel("Prediction Error (pred - actual)")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    curves = {}
    best_overall = None

    for preset in PRESETS:
        d = FEAT_ROOT / preset
        log_path = d / "train_log.json"
        if not log_path.exists():
            print(f"[skip] Missing {log_path}")
            continue

        log = json.loads(log_path.read_text())
        y_va = np.load(d / "validation_y.npy").astype(np.float64)
        y_te = np.load(d / "test_y.npy").astype(np.float64)
        va_pred = np.load(d / "val_pred.npy").astype(np.float64)
        te_pred = np.load(d / "test_pred.npy").astype(np.float64)

        va_m = compute_metrics(va_pred, y_va)
        te_m = compute_metrics(te_pred, y_te)
        curves[preset] = log.get("epochs", [])

        row = {
            "preset": preset,
            "n_extra": int(log.get("n_extra", 0)),
            "n_factors": int(log.get("n_factors", 10)),
            "best_epoch": int(log["best_epoch"]),
            "lr": log.get("lr"),
            "reg": log.get("reg"),
            "lr_w": log.get("lr_w"),
            "lr_decay": log.get("lr_decay"),
            "val_mse": va_m["mse"],
            "val_rmse": va_m["rmse"],
            "val_mae": va_m["mae"],
            "test_mse": te_m["mse"],
            "test_rmse": te_m["rmse"],
            "test_mae": te_m["mae"],
        }
        rows.append(row)

        if best_overall is None or row["val_mse"] < best_overall["row"]["val_mse"]:
            best_overall = {"row": row, "te_pred": te_pred, "y_te": y_te}

    if not rows:
        raise RuntimeError(f"No train_log.json files found under {FEAT_ROOT}")

    # 1. Save CSV + Markdown tables
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "summary_table.csv", index=False)

    md_lines = [
        "| Preset | Extra Feats | k | Best Epoch | Val MSE | Test MSE | Test RMSE | Test MAE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['preset']}` | {r['n_extra']:,} | {r['n_factors']} | {r['best_epoch']} | "
            f"{r['val_mse']:.4f} | {r['test_mse']:.4f} | {r['test_rmse']:.4f} | {r['test_mae']:.4f} |"
        )
    md_table = "\n".join(md_lines)
    (OUT_DIR / "summary_table.md").write_text(md_table + "\n")
    (OUT_DIR / "lfm_summary.json").write_text(json.dumps(rows, indent=2))

    print("\n======== LFM Summary Table ========")
    print(md_table)

    # 2. Save charts
    plot_mse_comparison(rows, OUT_DIR / "mse_comparison.png")
    plot_learning_curves(curves, OUT_DIR / "learning_curves.png")
    plot_residuals(
        best_overall["y_te"],
        best_overall["te_pred"],
        best_overall["row"]["preset"],
        OUT_DIR / "residuals_best.png",
    )
    print(f"\nSaved all LFM tables and charts to {OUT_DIR}/")


if __name__ == "__main__":
    main()