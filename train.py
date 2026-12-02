# Latent factor model
# python feats.py --model latent --preset baseline
# python train.py --model latent --feat-dir features/latent/baseline
# python feats.py --model latent --preset numerical
# python train.py --model latent --feat-dir features/latent/numerical
# python feats.py --model latent --preset categorical
# python train.py --model latent --feat-dir features/latent/categorical
# python feats.py --model latent --preset tfidf
# python train.py --model latent --feat-dir features/latent/tfidf
#
# SVD++
# python feats.py --model svdpp --preset baseline
# python train.py --model svdpp --feat-dir features/svdpp/baseline
# python feats.py --model svdpp --preset numerical
# python train.py --model svdpp --feat-dir features/svdpp/numerical
# python feats.py --model svdpp --preset categorical
# python train.py --model svdpp --feat-dir features/svdpp/categorical
# python feats.py --model svdpp --preset tfidf
# python train.py --model svdpp --feat-dir features/svdpp/tfidf
#
# Latent factor model with timestamp
# python feats.py --model time --preset baseline
# python train.py --model time --feat-dir features/time/baseline
# python feats.py --model time --preset numerical
# python train.py --model time --feat-dir features/time/numerical
# python feats.py --model time --preset categorical
# python train.py --model time --feat-dir features/time/categorical
# python feats.py --model time --preset tfidf
# python train.py --model time --feat-dir features/time/tfidf

"""Train SVD, SVD++, or time SVD. Extra recipe features are w·x in the same SGD."""

"""Latent factor model with timestamp: biased MF + per-user linear time drift.
Extra recipe features are w·x in the same SGD.

    python train.py --feat-dir features/time/baseline
"""
"""Latent factor model with timestamp: biased MF + per-user linear time drift.
Extra recipe features are w·x in the same SGD. LR decays each epoch.

    python train.py --feat-dir features/time/baseline
"""

"""Latent factor model with timestamp: biased MF + per-user linear time drift.
Extra recipe features are w·x in the same SGD. LR decays each epoch.

    python train.py --feat-dir features/time/baseline
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
SKIP = {"user_id", "recipe_id", "rating_timestamp"}
PARAMS = ("bu", "bi", "p", "q", "alpha", "w")


def mse(pred, y):
    return float(np.mean((np.clip(pred, 1, 5) - y) ** 2))


def load_split(feat_dir, split):
    ids = np.load(feat_dir / f"{split}_ids.npz")
    y = np.load(feat_dir / f"{split}_y.npy").astype(np.float64)
    return ids["u"].astype(np.int32), ids["i"].astype(np.int32), y, ids["date"].astype(np.float64)


def extra_features(feat_dir, split, n_rows):
    meta = json.loads((feat_dir / "meta.json").read_text())
    names = set(meta.get("side_blocks", [])) - SKIP
    blocks = [b for b in meta["blocks"] if b["name"] in names]
    if not blocks:
        return sparse.csr_matrix((n_rows, 0))
    X = sparse.load_npz(feat_dir / f"{split}_X.npz").tocsr()
    return sparse.hstack([X[:, b["start"]:b["stop"]] for b in blocks], format="csr")


def row_dot(extra, idx, w):
    a, b = extra.indptr[idx], extra.indptr[idx + 1]
    return 0.0 if a == b else float(w[extra.indices[a:b]].dot(extra.data[a:b]))


class TimeLatentFactor:
    def __init__(self, lr=0.005, reg=0.02, decay=0.9, seed=0):
        self.lr, self.reg, self.decay = lr, reg, decay
        self.rng = np.random.default_rng(seed)

    def pred(self, u, i, t, linear):
        return self.mu + self.bu[u] + self.bi[i] + self.q[i].dot(self.p[u]) + self.alpha[u] * t + linear

    def predict(self, users, items, times, extra):
        out = np.array([self.pred(int(u), int(i), float(times[n]), row_dot(extra, n, self.w))
                        for n, (u, i) in enumerate(zip(users, items))])
        return np.clip(out, 1, 5)

    def snapshot(self):
        return {k: getattr(self, k).copy() for k in PARAMS}

    def restore(self, state):
        for k, v in state.items():
            setattr(self, k, v)

    def fit(self, u, i, r, t, extra, val, n_users, n_items, n_factors=10, n_epochs=40, patience=5):
        self.mu = float(r.mean())
        self.bu, self.bi = np.zeros(n_users), np.zeros(n_items)
        self.p = self.rng.normal(0, 0.1, (n_users, n_factors))
        self.q = self.rng.normal(0, 0.1, (n_items, n_factors))
        self.alpha = np.zeros(n_users)
        self.w = np.zeros(extra.shape[1])

        order = np.arange(len(u))
        best, best_mse, best_ep, wait, logs = self.snapshot(), np.inf, 0, 0, []
        reg = self.reg
        for epoch in range(1, n_epochs + 1):
            lr = self.lr * (self.decay ** (epoch - 1))
            t0 = time.time()
            self.rng.shuffle(order)
            sse = 0.0
            for idx in tqdm(order, desc=f"epoch {epoch}", leave=False):
                uu, ii, rr, tt = int(u[idx]), int(i[idx]), r[idx], float(t[idx])
                pu, qi = self.p[uu].copy(), self.q[ii].copy()
                a, b = extra.indptr[idx], extra.indptr[idx + 1]
                cols, vals = extra.indices[a:b], extra.data[a:b]
                linear = 0.0 if a == b else float(self.w[cols].dot(vals))
                err = rr - self.pred(uu, ii, tt, linear)
                sse += err * err
                self.bu[uu] += lr * (err - reg * self.bu[uu])
                self.bi[ii] += lr * (err - reg * self.bi[ii])
                self.p[uu] = pu + lr * (err * qi - reg * pu)
                self.q[ii] = qi + lr * (err * pu - reg * qi)
                self.alpha[uu] += lr * (err * tt - reg * self.alpha[uu])
                if a != b:
                    self.w[cols] += lr * (err * vals - reg * self.w[cols])
            train_mse = sse / len(order)
            val_mse = mse(self.predict(val[0], val[1], val[3], val[4]), val[2])
            logs.append({"epoch": epoch, "lr": lr, "train_mse": train_mse, "val_mse": val_mse})
            print(f"epoch {epoch:3d}  lr {lr:.5f}  train {train_mse:.4f}  val {val_mse:.4f}  {time.time() - t0:.1f}s")
            if val_mse < best_mse - 1e-5:
                best, best_mse, best_ep, wait = self.snapshot(), val_mse, epoch, 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"early stop at epoch {epoch}; best val {best_mse:.4f} at epoch {best_ep}")
                    break
        self.restore(best)
        return logs, best_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feat-dir", type=Path, default=ROOT / "features" / "time" / "baseline")
    p.add_argument("--n-factors", type=int, default=10)

    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--reg", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-epochs", type=int, default=1000)   # effectively no cap, early stopping decides
    p.add_argument("--decay", type=float, default=0.97)
    args = p.parse_args()

    u, i, y, date = {}, {}, {}, {}
    for s in SPLITS:
        u[s], i[s], y[s], date[s] = load_split(args.feat_dir, s)
    n_users = int(max(v.max() for v in u.values())) + 1
    n_items = int(max(v.max() for v in i.values())) + 1

    mean, std = float(date["train"].mean()), float(date["train"].std()) or 1.0
    t = {s: (date[s] - mean) / std for s in SPLITS}
    extra = {s: extra_features(args.feat_dir, s, len(y[s])) for s in SPLITS}

    model = TimeLatentFactor(args.lr, args.reg, args.decay, args.seed)
    logs, best_ep = model.fit(
        u["train"], i["train"], y["train"], t["train"], extra["train"],
        val=(u["validation"], i["validation"], y["validation"], t["validation"], extra["validation"]),
        n_users=n_users, n_items=n_items,
        n_factors=args.n_factors, n_epochs=args.n_epochs, patience=args.patience,
    )
    val_hat = model.predict(u["validation"], i["validation"], t["validation"], extra["validation"])
    test_hat = model.predict(u["test"], i["test"], t["test"], extra["test"])
    print("val MSE", mse(val_hat, y["validation"]), "at epoch", best_ep)
    print("test MSE", mse(test_hat, y["test"]))

    np.save(args.feat_dir / "val_pred.npy", val_hat)
    np.save(args.feat_dir / "test_pred.npy", test_hat)
    (args.feat_dir / "train_log.json").write_text(json.dumps({
        "model": "time", "best_val_mse": mse(val_hat, y["validation"]), "best_epoch": best_ep,
        "test_mse": mse(test_hat, y["test"]), "n_factors": args.n_factors, "lr": args.lr,
        "decay": args.decay, "reg": args.reg, "patience": args.patience,
        "n_extra": int(model.w.size), "epochs": logs,
    }, indent=2))


if __name__ == "__main__":
    main()